"""Benchmark runner (atsp.experiments.optimizer_simulator_benchmark): frozen configuration,
shared starts, budget wiring, atomic checkpoints and --resume. The quantum run itself is
replaced by a fake so these tests stay fast; the real pipeline is covered by the QAOA tests."""

import json
import shutil

import numpy as np
import pytest

from atsp.core import TOY_MATRIX_PATH, all_tours, load_matrix, tour_cost
from atsp.experiments import benchmark_charts as bench_charts
from atsp.experiments import optimizer_simulator_benchmark as bench
from atsp.qaoa.circuit import build_qaoa_circuit, join_params
from atsp.qaoa.encoding import decode_assignment, is_valid_assignment
from atsp.qaoa.gradients import FINITE_DIFFERENCE
from atsp.qaoa.optimizer import optimize
from atsp.qaoa.optimizers import AdamConfig, CobylaConfig, SpsaConfig
from atsp.qaoa.qiskit_operator import bitstring_to_bits, build_cost_hamiltonian
from atsp.qaoa.solver import run_qaoa


@pytest.fixture(scope="module")
def config():
    return bench.build_configuration()


def test_plan_is_the_full_36_run_matrix(config):
    plan = config["runs"]
    assert len(plan) == 36
    combos = {(r["optimizer"], r["simulator"], r["p"], r["seed"]) for r in plan}
    assert len(combos) == 36
    assert {r["optimizer"] for r in plan} == {"COBYLA", "SPSA", "ADAM"}
    assert {r["simulator"] for r in plan} == {"aer", "reference"}
    assert [r["run_id"] for r in plan] == [f"run_{k:03d}" for k in range(1, 37)]


def test_configuration_is_deterministic_and_frozen(config):
    again = bench.build_configuration()
    assert bench.fingerprint(again) == bench.fingerprint(config)
    assert config["problem"]["brute_force_verified"]
    assert config["problem"]["brute_force_optimal_distance_km"] == pytest.approx(44.085)
    assert config["problem"]["qubits"] == 16
    assert config["problem"]["binary_assignments"] == 65_536
    assert config["problem"]["valid_tours"] == 24
    assert config["penalty"]["penalty_weight"] == pytest.approx(36.764375)
    assert config["budget"]["max_circuit_executions_per_run"] == 100


def test_one_shared_start_per_seed_and_depth(config):
    vectors = config["initial_parameters"]["vectors"]
    assert set(vectors) == {f"seed{s}_p{p}" for s in (0, 1, 2) for p in (1, 2)}
    for start in vectors.values():
        assert len(start["betas"]) == len(start["gammas"]) == start["p"]
    assert vectors["seed0_p1"]["betas"] != vectors["seed1_p1"]["betas"]


def test_start_is_what_optimize_would_draw():
    """The shared start depends only on the seed and the parameter layout, not on lambda."""
    toy = load_matrix(TOY_MATRIX_PATH)
    op = build_cost_hamiltonian(toy, 20)
    circuit, _ = build_qaoa_circuit(op, 1)
    plain = optimize(circuit, op, restarts=1, maxiter=5, seed=0).runs[0]
    betas, gammas = bench.initial_point(toy, 20, 1, 0)
    assert join_params(circuit, betas, gammas).tolist() == plain.initial_params.tolist()
    assert bench.initial_point(toy, 35, 1, 0)[0].tolist() == betas.tolist()


def test_exact_probabilities_match_an_independent_statevector_sum():
    """exact_probabilities reads the final state through the qubit order of
    qiskit_operator; recompute it from Qiskit's own bitstring labels instead."""
    from qiskit.quantum_info import Statevector

    toy = load_matrix(TOY_MATRIX_PATH)
    run = run_qaoa(toy, 20, reps=1, restarts=1, shots=64, seed=0, maxiter=15)
    exact = bench.exact_probabilities(run, toy)
    state = Statevector(run.circuit.assign_parameters(run.optimization.best_params))
    p_valid = p_optimal = weighted = 0.0
    optimum = min(tour_cost(t, toy) for t in all_tours(4))
    for bitstring, p in state.probabilities_dict().items():
        bits = bitstring_to_bits(bitstring)
        if not is_valid_assignment(bits, 4):
            continue
        cost = tour_cost(decode_assignment(bits, 4), toy)
        p_valid += p
        weighted += p * cost
        p_optimal += p if np.isclose(cost, optimum) else 0.0
    assert 0 < exact["exact_p_valid"] < 1
    assert exact["exact_p_valid"] == pytest.approx(p_valid, abs=1e-12)
    assert exact["exact_p_optimal"] == pytest.approx(p_optimal, abs=1e-12)
    assert exact["exact_mean_valid_distance"] == pytest.approx(weighted / p_valid)


def test_optimizer_settings():
    assert isinstance(bench.optimizer_config("COBYLA", 0), CobylaConfig)
    spsa = bench.optimizer_config("SPSA", 2)
    assert isinstance(spsa, SpsaConfig) and spsa.seed == bench.optimizer_seed(2)
    adam = bench.optimizer_config("ADAM", 0)
    assert isinstance(adam, AdamConfig) and adam.gradient == FINITE_DIFFERENCE
    with pytest.raises(ValueError):
        bench.optimizer_config("LBFGS", 0)


def test_atomic_write_and_seal(tmp_path):
    path = tmp_path / "a" / "x.json"
    bench.atomic_write_json(
        path, bench.seal({"x": np.float64(1.5), "y": [np.int64(2)]})
    )
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["x"] == 1.5 and record["y"] == [2] and "record_sha256" in record
    assert not list(path.parent.glob("*.tmp"))
    with pytest.raises(FileExistsError):
        bench.write_new_json(path, {})


# ------------------------------------------------------------- execute / resume


def _fake_run_one(spec, config, matrix):
    record = {
        **spec,
        "status": "completed",
        "valid_solution_rate_percent": 1.0,
        "valid_measurements": 1,
        "best_valid_distance_km": 44.085,
        "optimality_gap_percent": 0.0,
        "final_expected_energy": 100.0,
        "termination": "converged",
        "counters": {"circuit_executions_charged": 10},
        "timing": {"execution_time_s": 0.0},
        "error": None,
    }
    return record, {"0" * 16: 4096}


@pytest.fixture
def benchmark_dir(tmp_path, monkeypatch, config):
    monkeypatch.setattr(bench, "build_configuration", lambda *a, **k: config)
    monkeypatch.setattr(
        bench, "validate_gradients", lambda *a: {"all_passed": True, "checks": []}
    )
    monkeypatch.setattr(bench, "run_one", _fake_run_one)
    return bench.create_benchmark(tmp_path)


def runs(directory):
    return bench.Layout.of(directory).runs


def test_create_writes_the_frozen_files(benchmark_dir):
    details = bench.Layout.of(benchmark_dir).details
    for name in (
        "experiment_config.json",
        "environment.json",
        "matrix_snapshot.csv",
        "initial_parameters.json",
        "penalty_analysis.json",
        "gradient_validation.json",
        "run_manifest.csv",
    ):
        assert (details / name).exists(), name
    assert benchmark_dir.name.startswith("benchmark_")
    # new benchmarks use the structured layout, and the folder name is the benchmark id
    assert details == benchmark_dir / "supporting_data" / "experiment_details"
    assert (
        runs(benchmark_dir).is_dir()
        and runs(benchmark_dir).parent.name == "supporting_data"
    )
    config = json.loads(
        (details / "experiment_config.json").read_text(encoding="utf-8")
    )
    assert bench.benchmark_id(config) == benchmark_dir.name


def test_execute_then_resume_skips_completed_runs(benchmark_dir, monkeypatch):
    tally = bench.execute(benchmark_dir)
    assert tally["completed_now"] == 36 and tally["completed_total"] == 36
    first = (runs(benchmark_dir) / "run_001.json").read_text(encoding="utf-8")

    calls = []
    monkeypatch.setattr(
        bench, "run_one", lambda *a: calls.append(a[0]["run_id"]) or _fake_run_one(*a)
    )
    tally = bench.execute(benchmark_dir)
    assert calls == [] and tally["completed_before"] == 36
    assert (runs(benchmark_dir) / "run_001.json").read_text(encoding="utf-8") == first


def test_resume_repeats_missing_and_corrupt_runs(benchmark_dir, monkeypatch):
    bench.execute(benchmark_dir)
    (runs(benchmark_dir) / "run_002.json").unlink()  # interrupted
    (runs(benchmark_dir) / "run_003.json").write_text("{trunc", encoding="utf-8")
    edited = json.loads((runs(benchmark_dir) / "run_004.json").read_text("utf-8"))
    edited["best_valid_distance_km"] = 1.0  # tampered: checksum no longer matches
    (runs(benchmark_dir) / "run_004.json").write_text(json.dumps(edited), "utf-8")
    (bench.Layout.of(benchmark_dir).raw_counts / "run_005.json").write_text(
        "{}", encoding="utf-8"
    )

    calls = []
    monkeypatch.setattr(
        bench, "run_one", lambda *a: calls.append(a[0]["run_id"]) or _fake_run_one(*a)
    )
    tally = bench.execute(benchmark_dir)
    assert calls == ["run_002", "run_003", "run_004", "run_005"]
    assert tally["completed_total"] == 36
    assert len(list((runs(benchmark_dir) / "corrupt").glob("*.json"))) == 3


def test_failed_runs_are_recorded_and_retried(benchmark_dir, monkeypatch):
    def flaky(spec, config, matrix):
        if spec["run_id"] == "run_007":
            raise RuntimeError("simulator crashed")
        return _fake_run_one(spec, config, matrix)

    monkeypatch.setattr(bench, "run_one", flaky)
    tally = bench.execute(benchmark_dir)
    assert tally["failed_now"] == 1 and tally["completed_total"] == 35
    failed = json.loads((runs(benchmark_dir) / "run_007.json").read_text("utf-8"))
    assert (
        failed["status"] == "failed"
        and "simulator crashed" in failed["error"]["message"]
    )
    assert "best_valid_distance_km" not in failed  # nothing fabricated
    manifest = (bench.Layout.of(benchmark_dir).detail("run_manifest.csv")).read_text(
        encoding="utf-8"
    )
    row = next(line for line in manifest.splitlines() if line.startswith("run_007,"))
    assert ",failed," in row and "simulator crashed" in row

    monkeypatch.setattr(bench, "run_one", _fake_run_one)
    tally = bench.execute(benchmark_dir)
    assert tally["completed_now"] == 1 and tally["completed_total"] == 36
    assert len(list((runs(benchmark_dir) / "failed").glob("run_007.*.json"))) == 1


def test_resume_refuses_a_changed_configuration(benchmark_dir, monkeypatch, config):
    changed = json.loads(json.dumps(config))
    changed["penalty"]["penalty_weight"] = 40.0
    monkeypatch.setattr(bench, "build_configuration", lambda *a, **k: changed)
    with pytest.raises(RuntimeError, match="Refusing to resume"):
        bench.execute(benchmark_dir)


def test_resume_refuses_an_edited_config_file(benchmark_dir):
    path = bench.Layout.of(benchmark_dir).detail("experiment_config.json")
    stored = json.loads(path.read_text(encoding="utf-8"))
    stored["shots"] = 1
    path.write_text(json.dumps(stored), encoding="utf-8")
    with pytest.raises(RuntimeError, match="modified"):
        bench.execute(benchmark_dir)


def test_a_second_runner_is_refused(benchmark_dir):
    with (
        bench.benchmark_lock(benchmark_dir),
        pytest.raises(RuntimeError, match="sequential"),
    ):
        bench.execute(benchmark_dir)


# ------------------------------------------------------------------- layouts


def _flatten(structured, target):
    """The pre-reorganization layout: every file of the benchmark in one directory."""
    layout = bench.Layout.of(structured)
    target.mkdir()
    for folder in (layout.runs, layout.raw_counts):
        shutil.copytree(folder, target / folder.name)
    for path in [*layout.details.iterdir(), *layout.data.glob("*.*")]:
        if path.is_file():
            shutil.copy2(path, target / path.name)
    return target


def test_flat_legacy_layout_still_loads_and_resumes(
    benchmark_dir, tmp_path, monkeypatch
):
    bench.execute(benchmark_dir)
    flat = _flatten(benchmark_dir, tmp_path / "flat_benchmark")
    layout = bench.Layout.of(flat)
    assert layout.data == layout.details == flat
    calls = []
    monkeypatch.setattr(
        bench, "run_one", lambda *a: calls.append(a[0]["run_id"]) or _fake_run_one(*a)
    )
    tally = bench.execute(flat)
    assert calls == [] and tally["completed_before"] == 36


def test_latest_benchmark_includes_the_published_one(benchmark_dir, tmp_path):
    # benchmark_dir is the only one under tmp_path; a missing published folder is ignored
    assert bench.latest_benchmark(tmp_path, tmp_path / "missing") == benchmark_dir
    published = tmp_path / "QAOA_Benchmark"
    shutil.copytree(benchmark_dir, published)
    config_file = bench.Layout.of(published).detail("experiment_config.json")
    stored = json.loads(config_file.read_text(encoding="utf-8"))
    stored["created_at"] = "2099-01-01T00:00:00+00:00"  # newer than benchmark_dir
    config_file.write_text(json.dumps(stored), encoding="utf-8")
    assert bench.latest_benchmark(tmp_path, published) == published


# --------------------------------------------------- the published benchmark


PUBLISHED = bench.CURRENT_BENCHMARK


@pytest.mark.skipif(not PUBLISHED.is_dir(), reason="published benchmark not present")
def test_published_benchmark_is_complete_and_unchanged():
    layout = bench.Layout.of(PUBLISHED)
    assert layout.data == PUBLISHED / "supporting_data"
    config = json.loads(layout.detail("experiment_config.json").read_text("utf-8"))
    assert bench.benchmark_id(config) == "benchmark_20261202_134734"
    fingerprint = config["config_fingerprint"]
    states = [
        bench.load_run(PUBLISHED, s["run_id"], fingerprint)[0] for s in config["runs"]
    ]
    assert states == ["completed"] * 36  # checksums of every record and its raw counts
    assert len(list(layout.raw_counts.glob("run_*.json"))) == 36
    selection = json.loads(
        layout.detail("selected_configuration.json").read_text("utf-8")
    )
    assert (selection["optimizer"], selection["simulator"]) == ("COBYLA", "aer")
    for name in bench_charts.CHARTS.values():
        assert (layout.charts / name).is_file(), name
    report = layout.report.read_text(encoding="utf-8")
    for name in bench_charts.CHARTS.values():
        assert f"charts/{name}" in report, f"REPORT.md does not link {name}"


@pytest.mark.skipif(not PUBLISHED.is_dir(), reason="published benchmark not present")
def test_analysis_of_the_published_benchmark_is_reproducible(tmp_path):
    """Re-running the analysis on a copy rewrites summaries, tables and manifest byte for
    byte, and draws every chart from the run records."""
    copy = tmp_path / "QAOA_Benchmark"
    shutil.copytree(PUBLISHED, copy, ignore=shutil.ignore_patterns("charts"))
    layout = bench.Layout.of(copy)
    generated = [
        layout.data / "summary.json",
        layout.data / "summary.csv",
        layout.data / "optimizer_comparison.md",
        layout.data / "simulator_comparison.md",
    ]
    before = {p: p.read_bytes() for p in generated}
    summary = bench.analyze(copy)
    assert summary["completed_runs"] == 36 and summary["failed_runs"] == 0
    for path, content in before.items():
        assert path.read_bytes() == content, path.name
    for name in bench_charts.CHARTS.values():
        assert (layout.charts / name).stat().st_size > 10_000, name
