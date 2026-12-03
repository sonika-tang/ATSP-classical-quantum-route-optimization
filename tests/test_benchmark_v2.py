"""QAOA benchmark v2: plan, frozen configuration, execution / resume, one real run, and the
analysis (selection procedure, tables, figures, report).

The analysis tests use SYNTHETIC run records built in this file (clearly fake numbers chosen to
exercise each branch of the selection procedure); they are written only to tmp_path and never
reach results/. The real benchmark results come only from running the benchmark."""

import json
import os

import pytest

from atsp.core import PHNOM_PENH_MATRIX_PATH, load_matrix
from atsp.experiments import benchmark_instances as reg
from atsp.experiments import benchmark_v2_analysis as analysis
from atsp.experiments import benchmark_v2_charts as charts
from atsp.experiments import optimizer_simulator_benchmark_v2 as bench
from atsp.qaoa.circuit import join_params
from atsp.qaoa.exact_distribution import exact_distribution
from atsp.qaoa.gradients import FINITE_DIFFERENCE, PARAMETER_SHIFT
from atsp.qaoa.optimizers import AdamConfig, CobylaConfig, SpsaConfig

IDS = ["I1", "I2", "I3", "I4", "I5"]
V1_FINGERPRINT = "996fbd55a45ba64df6a8f1f275f79b03cf5aba80cd0977a003d1f0c343df7064"
STAGE_D_BUDGETS = {
    "p1": {PARAMETER_SHIFT: 1 + 20 * (2 * 116 + 1), FINITE_DIFFERENCE: 1 + 20 * 5},
    "p2": {PARAMETER_SHIFT: 1 + 20 * (2 * 232 + 1), FINITE_DIFFERENCE: 1 + 20 * 9},
}

needs_i1 = pytest.mark.skipif(
    not PHNOM_PENH_MATRIX_PATH.exists(), reason="data/phnom_penh_matrix.csv not present"
)


# ===================================================================== plan


@pytest.fixture(scope="module")
def plan():
    return bench.benchmark_plan(IDS, STAGE_D_BUDGETS)


def test_plan_has_120_120_8_runs(plan):
    by_stage = {s: [r for r in plan if r["stage"] == s] for s in "BCD"}
    assert [len(by_stage[s]) for s in "BCD"] == [120, 120, 8]
    assert [r["stage"] for r in plan] == ["B"] * 120 + ["C"] * 120 + ["D"] * 8
    assert len({r["run_id"] for r in plan}) == 248


def test_stage_b_is_the_full_primary_matrix(plan):
    b = [r for r in plan if r["stage"] == "B"]
    combos = {(r["optimizer"], r["simulator"], r["p"], r["seed"]) for r in b}
    assert len(combos) == 120
    assert {r["instance"] for r in b} == {"I1"}
    assert {r["seed"] for r in b} == set(range(10))
    assert {r["simulator"] for r in b} == set(bench.SIMULATORS)
    assert all(r["budget"] == 1000 for r in b)
    assert all(r["checkpoints"] == [100, 250, 500, 1000] for r in b)


def test_stage_c_is_aer_on_the_other_instances(plan):
    c = [r for r in plan if r["stage"] == "C"]
    assert {r["instance"] for r in c} == {"I2", "I3", "I4", "I5"}
    assert {r["simulator"] for r in c} == {bench.AER}
    assert {r["seed"] for r in c} == set(range(5))
    assert {r["p"] for r in c} == {1, 2}


def test_adam_uses_finite_differences_in_b_and_c(plan):
    adam = [r for r in plan if r["optimizer"] == "ADAM" and r["stage"] in "BC"]
    assert adam and all(r["gradient"] == FINITE_DIFFERENCE for r in adam)
    others = [r for r in plan if r["optimizer"] != "ADAM"]
    assert all(r["gradient"] is None for r in others)


def test_stage_d_pairs_parameter_shift_with_finite_differences(plan):
    d = [r for r in plan if r["stage"] == "D"]
    assert {r["variant"] for r in d} == {"ADAM-PS", "ADAM-FD"}
    for r in d:
        assert r["adam_steps"] == 20
        assert r["budget"] == STAGE_D_BUDGETS[f"p{r['p']}"][r["gradient"]]
        expected = (
            []
            if r["gradient"] == PARAMETER_SHIFT
            else [c for c in bench.CHECKPOINTS if c <= r["budget"]]
        )
        assert r["checkpoints"] == expected
    ids = {r["run_id"] for r in d}
    for r in d:
        if r["variant"] == "ADAM-PS":
            assert r["run_id"].replace("ADAM-PS", "ADAM-FD") in ids


def test_plan_order_is_seeded_and_deterministic(plan):
    again = bench.benchmark_plan(IDS, STAGE_D_BUDGETS)
    assert [r["run_id"] for r in again] == [r["run_id"] for r in plan]
    b_ids = [r["run_id"] for r in plan if r["stage"] == "B"]
    assert b_ids != sorted(b_ids)  # shuffled, not in nested-loop order


def test_seed_streams_are_distinct_and_shared_across_runs(plan):
    assert bench.spsa_seed(0) != bench.sampler_seed(0)
    assert bench.spsa_seed(0) == bench.spsa_seed(0)
    same_seed = {
        r["sampler_seed"] for r in plan if r["seed"] == 3 and r["stage"] == "B"
    }
    assert len(same_seed) == 1  # every optimizer / simulator of seed 3 samples alike


def test_pilot_plan():
    pilot = bench.pilot_plan()
    assert len(pilot) == 8
    assert {r["seed"] for r in pilot} == {bench.PILOT_SEED}
    assert {r["simulator"] for r in pilot} == {bench.AER}
    short = [r for r in pilot if r["budget"] == bench.PILOT_SHORT_BUDGET]
    assert len(short) == 2 and {r["optimizer"] for r in short} == {"COBYLA"}


def test_optimizer_settings():
    spec = {"optimizer": "COBYLA", "seed": 0}
    assert isinstance(bench.optimizer_config(spec), CobylaConfig)
    spsa = bench.optimizer_config({"optimizer": "SPSA", "seed": 4})
    assert isinstance(spsa, SpsaConfig) and spsa.seed == bench.spsa_seed(4)
    adam = bench.optimizer_config(
        {"optimizer": "ADAM", "seed": 0, "gradient": FINITE_DIFFERENCE}
    )
    assert isinstance(adam, AdamConfig) and adam.gradient == FINITE_DIFFERENCE
    assert adam.finite_difference_step == bench.FD_STEP
    ps = bench.optimizer_config(
        {"optimizer": "ADAM", "seed": 0, "gradient": PARAMETER_SHIFT, "adam_steps": 20}
    )
    assert ps.gradient == PARAMETER_SHIFT and ps.maxiter == 20
    with pytest.raises(ValueError):
        bench.optimizer_config({"optimizer": "LBFGS", "seed": 0})


# ============================================================ configuration


@pytest.fixture(scope="module")
def test_instances(tmp_path_factory):
    """I1 is the real project matrix; I2-I5 are seeded synthetic stand-ins in tmp_path
    (the real I2/I3 locations are chosen by the user, so tests cannot rely on them)."""
    if not PHNOM_PENH_MATRIX_PATH.exists():
        pytest.skip("data/phnom_penh_matrix.csv not present")
    folder = tmp_path_factory.mktemp("instances")
    specs = [reg.instance_by_id("I1")]
    for instance_id, generator, seed in (
        ("I2", "road_like", 9002),
        ("I3", "road_like", 9003),
        ("I4", "road_like", 4001),
        ("I5", "near_tie", 5001),
    ):
        spec = reg.InstanceSpec(
            instance_id,
            reg.SYNTHETIC,
            "test stand-in",
            folder / f"{instance_id}.csv",
            folder / f"{instance_id}.meta.json",
            generator=generator,
            seed=seed,
        )
        reg.generate_instance(spec)
        specs.append(spec)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(reg, "INSTANCES", tuple(specs))
        yield tuple(specs)


@pytest.fixture(scope="module")
def config(test_instances):
    return bench.build_configuration(bench.BENCHMARK)


def test_configuration_is_deterministic(config, test_instances):
    again = bench.build_configuration(bench.BENCHMARK)
    assert bench.fingerprint(again) == bench.fingerprint(config)


def test_configuration_contents(config):
    assert config["instance_order"] == IDS
    assert config["shots"] == 8192 and config["restarts"] == 1
    assert config["budget"]["circuit_executions_per_run"] == 1000
    assert config["budget"]["checkpoints"] == [100, 250, 500, 1000]
    assert config["design"]["runs_per_stage"] == {"B": 120, "C": 120, "D": 8, "P": 0}
    assert config["selection_protocol"] == bench.SELECTION_PROTOCOL
    for info in config["instances"].values():
        assert info["uniform_p_valid"] == pytest.approx(24 / 2**16)
        assert info["depths"]["p1"]["num_parameters"] == 2
        assert info["depths"]["p2"]["num_parameters"] == 4


def test_starts_cover_every_seed_and_are_shared(config):
    seeds = set(range(10)) | {bench.PILOT_SEED} | {10_000 + k for k in range(10)}
    assert set(config["starts"]) == {f"seed{s}_p{p}" for s in seeds for p in (1, 2)}
    for start in config["starts"].values():
        assert len(start["betas"]) == len(start["gammas"]) == start["p"]


def test_stage_d_budget_formula(config):
    for p in (1, 2):
        depth = config["instances"]["I1"]["depths"][f"p{p}"]
        budgets = config["budget"]["stage_d_budgets"][f"p{p}"]
        assert budgets[PARAMETER_SHIFT] == 1 + 20 * (
            2 * depth["parameter_shift_gates"] + 1
        )
        assert budgets[FINITE_DIFFERENCE] == 1 + 20 * (2 * depth["num_parameters"] + 1)


def test_pilot_configuration_uses_only_i1(test_instances):
    pilot = bench.build_configuration(bench.PILOT)
    assert pilot["instance_order"] == ["I1"]
    assert len(pilot["runs"]) == 8


# ======================================================= execute and resume


def fake_record(spec, p_opt, p_valid=0.6, seconds=1.0, executions=None):
    """A synthetic completed record with every field the runner and analysis read."""
    executions = spec["budget"] if executions is None else executions
    uniform_opt, uniform_valid = 1 / 2**16, 24 / 2**16
    per_shot = {
        str(s): {
            "p_any_valid": 1 - (1 - p_valid) ** s,
            "p_optimum_found": 1 - (1 - p_opt) ** s,
            "expected_best_gap_percent": 0.0 if p_opt > 0 else 5.0,
        }
        for s in bench.SHOT_BUDGETS
    }
    params = {"betas": [0.1] * spec["p"], "gammas": [0.2] * spec["p"]}
    return {
        **spec,
        "schema": bench.SCHEMA,
        "status": "completed",
        "termination": {
            "label": "max_evaluations",
            "converged": False,
            "iterations": 10,
        },
        "counters": {
            "circuit_executions": executions,
            "objective_evaluations": executions,
            "gradient_evaluations": 0,
        },
        "energies": {
            "initial": 100.0,
            "returned": 60.0 - 100 * p_opt,
            "best_evaluated": 60.0 - 100 * p_opt,
        },
        "sampled": {
            "valid_rate_percent": 100 * p_valid,
            "best_distance": 44.085,
            "optimality_gap_percent": 0.0,
        },
        "final_params": {"returned": params},
        "exact": {
            "returned": {
                "p_optimal": p_opt,
                "p_valid": p_valid,
                "uniform_p_optimal": uniform_opt,
                "uniform_p_valid": uniform_valid,
                "optimal_enrichment": p_opt / uniform_opt,
                "valid_enrichment": p_valid / uniform_valid,
                "conditional_distance_ratio": 1.05,
                "per_shot_budget": per_shot,
            }
        },
        "checkpoints": [
            {
                "budget": b,
                "reached": True,
                "best_energy": -b / 1000,
                "p_optimal": p_opt * b / 1000,
                "p_valid": p_valid,
            }
            for b in spec["checkpoints"]
        ],
        "timing": {
            "qaoa_total_s": seconds,
            "optimizer_loop_s": 0.9 * seconds,
            "estimator_s": 0.8 * seconds,
            "phases_s": {
                "build_s": 0.01,
                "optimize_s": 0.9 * seconds,
                "sample_s": 0.05,
                "score_s": 0.001,
            },
        },
    }


@pytest.fixture
def pilot_dir(test_instances, tmp_path, monkeypatch):
    """A real pilot directory (configuration frozen, gradient checked); runs are faked."""
    directory = bench.create(bench.PILOT, root=tmp_path)
    monkeypatch.setattr(bench, "warm_up", lambda *a, **k: None)
    return directory


def test_create_writes_a_frozen_directory(pilot_dir):
    layout = bench.Layout(pilot_dir)
    assert pilot_dir.name.startswith("pilot_")
    for path in (
        layout.config_file,
        layout.config_dir / "environment.json",
        layout.config_dir / "gradient_check.json",
        layout.instances / "I1.csv",
        layout.manifest,
    ):
        assert path.is_file(), path
    assert json.loads((layout.config_dir / "gradient_check.json").read_text("utf-8"))[
        "all_passed"
    ]
    stored, fp = bench.verify_configuration(pilot_dir)
    assert stored["config_fingerprint"] == fp


def test_execute_then_resume_skips_completed(pilot_dir, monkeypatch):
    calls = []

    def fake_run_one(spec, config, matrices):
        calls.append(spec["run_id"])
        return fake_record(spec, 0.01), {"0000000000000001": 8192}

    monkeypatch.setattr(bench, "run_one", fake_run_one)
    tally = bench.execute(pilot_dir, stages="P")
    assert tally["completed_now"] == 8 and len(calls) == 8
    assert bench.status(pilot_dir)["runs"]["P"] == {
        "completed": 8,
        "failed": 0,
        "pending": 0,
    }

    calls.clear()
    tally = bench.execute(pilot_dir, stages="P")
    assert calls == [] and tally["completed_before"] == 8
    assert not bench.Layout(pilot_dir).lock.exists()


def test_failed_and_corrupt_runs_are_kept_aside_and_retried(pilot_dir, monkeypatch):
    plan = bench.load_config(pilot_dir)["runs"]
    victim = plan[0]["run_id"]

    def failing(spec, config, matrices):
        if spec["run_id"] == victim:
            raise RuntimeError("simulated failure")
        return fake_record(spec, 0.01), {}

    monkeypatch.setattr(bench, "run_one", failing)
    tally = bench.execute(pilot_dir, stages="P")
    assert tally["failed_now"] == 1 and tally["completed_now"] == 7
    config, records = bench.load_records(pilot_dir)
    failed = [r for r in records if r["status"] == "failed"]
    assert [r["run_id"] for r in failed] == [victim]
    assert "simulated failure" in failed[0]["error"]["message"]

    monkeypatch.setattr(
        bench, "run_one", lambda spec, c, m: (fake_record(spec, 0.02), {})
    )
    layout = bench.Layout(pilot_dir)
    other = plan[1]["run_id"]
    text = layout.run_file(other).read_text("utf-8")
    layout.run_file(other).write_text(
        text.replace('"completed"', '"COMPLETED"', 1), "utf-8"
    )
    tally = bench.execute(pilot_dir, stages="P")
    assert tally["completed_now"] == 2  # the failed one and the corrupt one
    assert list((layout.runs / "failed").glob(f"{victim}.*.json"))
    assert list((layout.runs / "corrupt").glob(f"{other}.*.json"))
    assert bench.status(pilot_dir)["runs"]["P"]["completed"] == 8


def test_a_modified_configuration_is_refused(pilot_dir):
    layout = bench.Layout(pilot_dir)
    stored = json.loads(layout.config_file.read_text("utf-8"))
    stored["shots"] = 1
    layout.config_file.write_text(json.dumps(stored), "utf-8")
    with pytest.raises(RuntimeError, match="modified"):
        bench.execute(pilot_dir, stages="P")


def test_a_second_runner_is_refused(pilot_dir):
    bench.Layout(pilot_dir).lock.write_text(str(os.getpid()), "utf-8")
    with pytest.raises(RuntimeError, match="sequential"):
        bench.execute(pilot_dir, stages="P")


# ================================================================ real run


@needs_i1
def test_one_real_short_run_records_consistent_exact_metrics():
    config = bench.build_configuration(bench.PILOT)
    spec = next(r for r in config["runs"] if r["optimizer"] == "COBYLA" and r["p"] == 1)
    spec = {**spec, "budget": 40, "checkpoints": [10, 40]}
    matrix = load_matrix(PHNOM_PENH_MATRIX_PATH)
    record, counts = bench.run_one(spec, config, {"I1": matrix})

    assert record["status"] == "completed"
    assert record["counters"]["circuit_executions"] <= 40
    assert sum(counts.values()) == config["shots"]
    exact = record["exact"]["returned"]
    assert 0 <= exact["p_optimal"] <= exact["p_valid"] <= 1
    assert exact["uniform_p_optimal"] == pytest.approx(1 / 2**16)

    weight = config["instances"]["I1"]["penalty"]["penalty_weight"]
    _, circuit, _ = bench._problem(matrix, weight, 1)
    returned = record["final_params"]["returned"]
    x = join_params(circuit, returned["betas"], returned["gammas"])
    assert exact_distribution(circuit, x, matrix).p_optimal == pytest.approx(
        exact["p_optimal"], abs=1e-12
    )

    c10, c40 = record["checkpoints"]
    assert (c10["budget"], c40["budget"]) == (10, 40)
    assert c40["best_energy"] <= c10["best_energy"]
    assert c40["p_optimal"] == pytest.approx(
        record["exact"]["best_evaluated"]["p_optimal"]
    )
    assert len(record["energy_history"]) == len(record["evaluated_points"])
    assert record["timing"]["estimator_s"] > 0
    json.dumps(bench.seal(record))


# ================================================================ analysis

BASE = {"COBYLA": 0.02, "SPSA": 0.005, "ADAM": 0.001}


def synthetic_config():
    return {
        "schema": bench.SCHEMA,
        "kind": bench.BENCHMARK,
        "instance_order": IDS,
        "design": {"secondary_seeds": list(bench.SECONDARY_SEEDS)},
        "budget": {"checkpoints": list(bench.CHECKPOINTS)},
        "selection_protocol": bench.SELECTION_PROTOCOL,
        "runs": bench.benchmark_plan(IDS, STAGE_D_BUDGETS),
        "config_fingerprint": "f" * 64,
    }


def synthetic_records(config, base=BASE, p_valid=None):
    records = []
    for spec in config["runs"]:
        optimizer = spec["variant"] if spec["variant"] in base else "ADAM"
        p_opt = (
            base[optimizer]
            * (1 + 0.1 * spec["seed"])
            * (1 + 0.05 * IDS.index(spec["instance"]))
        )
        seconds = 1.0 if spec["simulator"] == bench.AER else 10.0
        valid = (p_valid or {}).get(optimizer, 0.6)
        records.append(fake_record(spec, p_opt, p_valid=valid, seconds=seconds))
    return records


def test_holm_adjustment():
    adjusted = analysis.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adjusted["a"] == pytest.approx(0.03)
    assert adjusted["c"] == pytest.approx(0.06)
    assert adjusted["b"] == pytest.approx(
        0.06
    )  # monotone: never below the previous one


def test_wilcoxon_of_identical_values_is_one():
    assert analysis.wilcoxon_p([0.0] * 5) == 1.0
    assert analysis.wilcoxon_p([1.0, 2.0, 3.0, 4.0, 5.0]) == pytest.approx(0.0625)


def test_selection_picks_the_clearly_best_optimizer():
    config = synthetic_config()
    result = analysis.select_optimizer(config, synthetic_records(config), 2)
    assert result["status"] == "decided"
    assert result["winner"] == "COBYLA"
    assert result["decided_at"].startswith("1 ")
    primary = result["steps"][1]
    assert primary["blocks"] == 25
    assert primary["friedman"]["p"] < 0.05


def test_selection_follows_the_data_not_the_tie_break_order():
    config = synthetic_config()
    records = synthetic_records(
        config, base={"COBYLA": 0.001, "SPSA": 0.03, "ADAM": 0.004}
    )
    assert analysis.select_optimizer(config, records, 2)["winner"] == "SPSA"


def test_identical_optimizers_fall_through_to_the_tie_break():
    config = synthetic_config()
    records = synthetic_records(
        config, base={"COBYLA": 0.01, "SPSA": 0.01, "ADAM": 0.01}
    )
    result = analysis.select_optimizer(config, records, 2)
    assert result["winner"] == "COBYLA"
    assert result["decided_at"] == "7 tie-break order"


def test_an_optimizer_without_valid_tours_is_ineligible():
    config = synthetic_config()
    records = synthetic_records(
        config,
        base={"COBYLA": 0.01, "SPSA": 0.01, "ADAM": 0.05},
        p_valid={"ADAM": 0.001},
    )
    result = analysis.select_optimizer(config, records, 2)
    assert result["steps"][0]["kept"] == ["COBYLA", "SPSA"]
    assert result["winner"] != "ADAM"


def test_no_decision_on_incomplete_data():
    config = synthetic_config()
    records = synthetic_records(config)
    index = next(
        k for k, r in enumerate(records) if analysis.in_pooled_set(r, config, 2)
    )
    records[index] = {**config["runs"][index], "status": "missing"}
    result = analysis.select_optimizer(config, records, 2)
    assert result["winner"] is None and result["status"] == "incomplete"


def write_benchmark(directory, config, records, stage_a=None):
    """Write a synthetic benchmark directory the way the runner does (sealed records)."""
    layout = bench.Layout(directory)
    layout.config_dir.mkdir(parents=True)
    layout.runs.mkdir()
    layout.raw_counts.mkdir()
    bench.atomic_write_json(layout.config_file, config)
    for record in records:
        counts = layout.counts_file(record["run_id"])
        bench.atomic_write_json(counts, {"counts": {}})
        record = {
            **record,
            "config_fingerprint": config["config_fingerprint"],
            "raw_counts_sha256": bench.sha256_file(counts),
        }
        bench.atomic_write_json(layout.run_file(record["run_id"]), bench.seal(record))
    if stage_a is not None:
        layout.stage_a.mkdir()
        bench.atomic_write_json(layout.stage_a_file, bench.seal(stage_a))


def synthetic_stage_a(config):
    timing = {"median_s": 0.1, "all_s": [0.1]}
    return {
        "config_fingerprint": config["config_fingerprint"],
        "estimator": [{"max_rel_aer_vs_reference": 1e-13}],
        "sampler": [],
        "timing": [
            {
                "simulator": s,
                "p": p,
                "single_estimator_call": timing,
                "batched_estimator_call": timing,
                "sampler_call": timing,
            }
            for s in bench.SIMULATORS
            for p in bench.DEPTHS
        ],
        "memory": [
            {"simulator": s, "after": {"peak_rss_bytes": 300 * 2**20}}
            for s in bench.SIMULATORS
        ],
        "passed": {
            "estimator": True,
            "sampler": True,
            "sampler_tests": 4,
            "sampler_tests_failed": 0,
        },
    }


def test_analyze_writes_tables_figures_and_report(tmp_path):
    config = synthetic_config()
    directory = tmp_path / "benchmark_test"
    write_benchmark(
        directory, config, synthetic_records(config), synthetic_stage_a(config)
    )

    summary = analysis.analyze(directory)
    assert summary["decision"]["optimizer"] == "COBYLA"
    assert (
        summary["decision"]["simulator"] == bench.AER
    )  # Reference 10x slower in every pair
    assert summary["counts"] == {
        "planned": 248,
        "completed": 248,
        "failed": 0,
        "pending": 0,
    }

    out = bench.Layout(directory).analysis
    for name in (
        "runs.csv",
        "checkpoints.csv",
        "optimizer_summary.csv",
        "optimizer_summary.md",
        "simulator_summary.csv",
        "simulator_summary.md",
        "selection.json",
        "summary.json",
        "REPORT.md",
    ):
        assert (out / name).is_file(), name
    figures = sorted(p.name for p in (out / "figures").glob("*.png"))
    assert figures == [
        "1_optimizer_performance.png",
        "2_optimization_convergence.png",
        "3_simulator_runtime.png",
    ]
    for png in (out / "figures").glob("*.png"):
        assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert png.with_suffix(".csv").is_file()
    report = (out / "REPORT.md").read_text("utf-8")
    assert "**Optimizer: COBYLA**" in report
    assert "© OpenStreetMap contributors" in report
    assert "figures/1_optimizer_performance.png" in report
    assert len(summary["stage_d"]) == 4


def test_analyze_without_stage_a_makes_no_simulator_decision(tmp_path):
    config = synthetic_config()
    directory = tmp_path / "benchmark_test"
    write_benchmark(directory, config, synthetic_records(config))
    summary = analysis.analyze(directory)
    assert summary["decision"]["simulator"] is None
    assert "Stage A" in summary["decision"]["simulator_status"]


def test_analyze_on_partial_results_decides_nothing_and_says_so(tmp_path):
    config = synthetic_config()
    records = [r for r in synthetic_records(config) if r["stage"] != "C"]
    directory = tmp_path / "benchmark_test"
    write_benchmark(directory, config, records)
    summary = analysis.analyze(directory)
    assert summary["decision"]["optimizer"] is None
    assert summary["counts"]["pending"] == 120
    report = (bench.Layout(directory).analysis / "REPORT.md").read_text("utf-8")
    assert "no decision" in report


def test_zero_probabilities_are_drawn_not_dropped(tmp_path):
    config = synthetic_config()
    records = synthetic_records(
        config, base={"COBYLA": 0.01, "SPSA": 0.0, "ADAM": 0.002}
    )
    rows = charts.figure_1_rows(config, records)
    assert (
        sum(r["exact_p_optimal_percent"] == 0 for r in rows if r["optimizer"] == "SPSA")
        == 50
    )
    directory = tmp_path / "benchmark_test"
    write_benchmark(directory, config, records)
    summary = analysis.analyze(directory)
    spsa = next(
        r
        for r in summary["optimizer_table"]
        if r["optimizer"] == "SPSA" and r["p"] == 2
    )
    assert spsa["runs_with_p_optimal_zero"] == 25


# ======================================================================== v1


@needs_i1
def test_v1_configuration_is_unchanged():
    """Benchmark v2 must not alter the frozen v1 configuration (results/archive/old_benchmark_v1)."""
    from atsp.experiments import optimizer_simulator_benchmark as v1

    assert v1.fingerprint(v1.build_configuration()) == V1_FINGERPRINT
    assert v1.CURRENT_BENCHMARK.parts[-2:] == ("archive", "old_benchmark_v1")
