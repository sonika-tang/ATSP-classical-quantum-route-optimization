"""QAOA benchmark v2 (final single-instance design): plan, frozen configuration, candidate
rules and role tags, checkpoint path independence, execution / resume, one real run, and the
analysis (selection procedure, tables, figures, report).

The analysis tests use SYNTHETIC run records built in this file (clearly fake numbers chosen to
exercise each branch of the selection procedure); they are written only to tmp_path and never
reach results/. Real benchmark results come only from running the benchmark."""

import json
import os

import numpy as np
import pytest

from atsp.core import PHNOM_PENH_MATRIX_PATH, TOY_MATRIX_PATH, load_matrix
from atsp.experiments import benchmark_v2_analysis as analysis
from atsp.experiments import benchmark_v2_charts as charts
from atsp.experiments import optimizer_simulator_benchmark_v2 as bench
from atsp.qaoa.circuit import build_qaoa_circuit, join_params
from atsp.qaoa.exact_distribution import exact_distribution
from atsp.qaoa.gradients import FINITE_DIFFERENCE, PARAMETER_SHIFT
from atsp.qaoa.optimizers import (
    CALIBRATION,
    CANDIDATE,
    PROBE,
    AdamConfig,
    CobylaConfig,
    ObjectiveEvaluator,
    SpsaConfig,
    run_optimizer,
)
from atsp.qaoa.primitives import REFERENCE, make_estimator
from atsp.qaoa.qiskit_operator import build_cost_hamiltonian

# config_fingerprint stored in results/archive/old_benchmark_v1 (experiment_config.json).
V1_FINGERPRINT = "996fbd55a45ba64df6a8f1f275f79b03cf5aba80cd0977a003d1f0c343df7064"
STAGE_D_BUDGETS = {
    "p1": {PARAMETER_SHIFT: 1 + 20 * (2 * 116 + 1), FINITE_DIFFERENCE: 1 + 20 * 5},
    "p2": {PARAMETER_SHIFT: 1 + 20 * (2 * 232 + 1), FINITE_DIFFERENCE: 1 + 20 * 9},
}

needs_i1 = pytest.mark.skipif(
    not PHNOM_PENH_MATRIX_PATH.exists(), reason="data/phnom_penh_matrix.csv not present"
)


@pytest.fixture(scope="module")
def plan():
    return bench.benchmark_plan(STAGE_D_BUDGETS)


def test_plan_has_120_main_runs_and_8_stage_d_checks(plan):
    assert [r["stage"] for r in plan] == ["B"] * 120 + ["D"] * 8
    assert len({r["run_id"] for r in plan}) == 128
    assert {r["instance"] for r in plan} == {"I1"}
    assert not [r for r in plan if r["stage"] == "C"]


def test_stage_b_is_the_full_matrix(plan):
    b = [r for r in plan if r["stage"] == "B"]
    combos = {(r["optimizer"], r["simulator"], r["p"], r["seed"]) for r in b}
    assert len(combos) == 120  # 3 optimizers x 2 simulators x 2 depths x 10 seeds
    assert {r["seed"] for r in b} == set(range(10))
    assert sum(r["simulator"] == bench.AER for r in b) == 60
    assert sum(r["simulator"] == bench.REFERENCE for r in b) == 60
    assert all(r["budget"] == 1000 for r in b)
    assert all(r["checkpoints"] == [100, 250, 500, 1000] for r in b)


def test_adam_uses_finite_differences_in_stage_b(plan):
    adam = [r for r in plan if r["optimizer"] == "ADAM" and r["stage"] == "B"]
    assert len(adam) == 40 and all(r["gradient"] == FINITE_DIFFERENCE for r in adam)
    assert all(r["gradient"] is None for r in plan if r["optimizer"] != "ADAM")


def test_stage_d_pairs_parameter_shift_with_finite_differences(plan):
    d = [r for r in plan if r["stage"] == "D"]
    assert {r["variant"] for r in d} == {"ADAM-PS", "ADAM-FD"}
    assert {r["seed"] for r in d} == {0, 1} and {r["simulator"] for r in d} == {
        bench.AER
    }
    for r in d:
        assert r["adam_steps"] == 20
        assert r["budget"] == STAGE_D_BUDGETS[f"p{r['p']}"][r["gradient"]]
    ids = {r["run_id"] for r in d}
    for r in d:
        if r["variant"] == "ADAM-PS":
            assert r["run_id"].replace("ADAM-PS", "ADAM-FD") in ids


def test_plan_order_is_seeded_and_deterministic(plan):
    again = bench.benchmark_plan(STAGE_D_BUDGETS)
    assert [r["run_id"] for r in again] == [r["run_id"] for r in plan]


def test_seed_streams_are_distinct_and_shared_across_runs(plan):
    assert bench.spsa_seed(0) != bench.sampler_seed(0)
    same_seed = {
        r["sampler_seed"] for r in plan if r["seed"] == 3 and r["stage"] == "B"
    }
    assert len(same_seed) == 1  # every optimizer / simulator of seed 3 samples alike


def test_optimizer_settings():
    assert isinstance(
        bench.optimizer_config({"optimizer": "COBYLA", "seed": 0}), CobylaConfig
    )
    spsa = bench.optimizer_config({"optimizer": "SPSA", "seed": 4})
    assert isinstance(spsa, SpsaConfig) and spsa.seed == bench.spsa_seed(4)
    adam = bench.optimizer_config(
        {"optimizer": "ADAM", "seed": 0, "gradient": FINITE_DIFFERENCE}
    )
    assert isinstance(adam, AdamConfig) and adam.gradient == FINITE_DIFFERENCE
    assert adam.finite_difference_step == bench.FD_STEP
    with pytest.raises(ValueError):
        bench.optimizer_config({"optimizer": "LBFGS", "seed": 0})


@pytest.fixture(scope="module")
def config():
    if not PHNOM_PENH_MATRIX_PATH.exists():
        pytest.skip("data/phnom_penh_matrix.csv not present")
    return bench.build_configuration(bench.BENCHMARK)


def test_configuration_is_deterministic(config):
    assert bench.fingerprint(
        bench.build_configuration(bench.BENCHMARK)
    ) == bench.fingerprint(config)


def test_configuration_contents(config):
    assert config["instance_order"] == ["I1"]
    assert config["shots"] == 8192 and config["restarts"] == 1
    assert config["budget"]["circuit_executions_per_run"] == 1000
    assert config["budget"]["checkpoints"] == [100, 250, 500, 1000]
    assert config["design"]["runs_per_stage"] == {"B": 120, "D": 8, "P": 0}
    assert config["design"]["seeds"] == list(range(10))
    assert config["selection_protocol"] == bench.SELECTION_PROTOCOL
    assert set(config["budget"]["candidate_rule"]) >= {"COBYLA", "SPSA", "ADAM"}
    info = config["instances"]["I1"]
    assert info["attribution"] == "© OpenStreetMap contributors"
    assert info["depths"]["p1"]["num_parameters"] == 2
    assert info["depths"]["p2"]["num_parameters"] == 4


def test_only_i1_is_accepted():
    from atsp.experiments import benchmark_instances as reg

    extra = reg.InstanceSpec(
        "I9",
        reg.SYNTHETIC,
        "x",
        reg.INSTANCE_DIR / "x.csv",
        reg.INSTANCE_DIR / "x.json",
    )
    with pytest.raises(ValueError, match="I1 only"):
        bench.build_configuration(bench.BENCHMARK, instances=(*reg.INSTANCES, extra))


def test_starts_cover_every_seed_and_are_shared(config):
    seeds = set(range(10)) | {bench.PILOT_SEED} | {10_000 + k for k in range(10)}
    assert set(config["starts"]) == {f"seed{s}_p{p}" for s in seeds for p in (1, 2)}


def test_stage_d_budget_formula(config):
    for p in (1, 2):
        depth = config["instances"]["I1"]["depths"][f"p{p}"]
        budgets = config["budget"]["stage_d_budgets"][f"p{p}"]
        assert budgets[PARAMETER_SHIFT] == 1 + 20 * (
            2 * depth["parameter_shift_gates"] + 1
        )
        assert budgets[FINITE_DIFFERENCE] == 1 + 20 * (2 * depth["num_parameters"] + 1)


def test_cobyla_candidates_are_every_point():
    points = np.arange(8.0).reshape(4, 2)
    values = np.array([5.0, 3.0, 4.0, 2.5])
    cands = bench.candidate_points(points, values, [CANDIDATE] * 4)
    assert [c["paid_by"] for c in cands] == [1, 2, 3, 4]
    assert bench.best_candidate(cands) == 3
    assert bench.best_candidate(cands, upto=3) == 1


def test_adam_candidates_exclude_finite_difference_probes():
    # start, 4 probes (p = 1: 2P = 4), iterate, 4 probes, iterate
    roles = [CANDIDATE] + [PROBE] * 4 + [CANDIDATE] + [PROBE] * 4 + [CANDIDATE]
    values = np.array([5.0, 1.0, 1.0, 1.0, 1.0, 4.0, 0.5, 0.5, 0.5, 0.5, 3.0])
    points = np.arange(22.0).reshape(11, 2)
    cands = bench.candidate_points(points, values, roles)
    assert [c["sources"] for c in cands] == [[0], [5], [10]]
    best = bench.best_candidate(cands)
    assert cands[best]["judged_energy"] == 3.0  # never a probe's lower energy
    assert bench.best_candidate(cands, upto=5) == 0  # iterate 5 is paid only at 6


def test_spsa_candidates_are_measured_iterates_only():
    # baseline, 10 calibration, then (probe, probe, iterate) per step
    roles = [CANDIDATE] + [CALIBRATION] * 10 + [PROBE, PROBE, CANDIDATE] * 2
    values = np.array([10.0] + [0.1] * 10 + [0.2, 0.3, 7.0, 0.1, 0.2, 6.0])
    points = np.arange(34.0).reshape(17, 2)
    cands = bench.candidate_points(points, values, roles)
    assert [c["sources"] for c in cands] == [[0], [13], [16]]
    assert all(c["kind"] == bench.MEASURED for c in cands)
    best = bench.best_candidate(cands)
    # calibration / probe energies never count
    assert cands[best]["judged_energy"] == 6.0
    # the same actual point
    np.testing.assert_array_equal(cands[best]["point"], points[16])
    assert bench.best_candidate(cands, upto=15) == 1


def test_candidate_inputs_must_align():
    with pytest.raises(ValueError, match="same length"):
        bench.candidate_points(np.zeros((2, 2)), np.zeros(2), [CANDIDATE])


@pytest.fixture(scope="module")
def toy_problem():
    toy = load_matrix(TOY_MATRIX_PATH)
    op = build_cost_hamiltonian(toy, 20)
    circuit, _ = build_qaoa_circuit(op, 1)
    return circuit, op, make_estimator(REFERENCE)


def _run(toy_problem, config, budget, seed=7):
    circuit, op, estimator = toy_problem
    evaluator = ObjectiveEvaluator(circuit, op, estimator, budget)
    x0 = np.array([0.3, 1.1])
    outcome = run_optimizer(config, evaluator, x0, np.random.default_rng(seed))
    return evaluator, outcome


BENCH_SPSA = SpsaConfig(maxiter=bench.LARGE, seed=11, evaluate_iterates=True)
BENCH_ADAM = AdamConfig(
    maxiter=bench.LARGE,
    gradient=FINITE_DIFFERENCE,
    finite_difference_step=bench.FD_STEP,
)


def test_benchmark_spsa_measures_every_iterate():
    assert bench.optimizer_config({"optimizer": "SPSA", "seed": 0}).evaluate_iterates


def test_evaluate_iterates_is_omitted_from_default_settings():
    """The default SpsaConfig serializes as before (v1 fingerprint, app settings)."""
    assert "evaluate_iterates" not in SpsaConfig().to_dict()
    assert SpsaConfig(evaluate_iterates=True).to_dict()["evaluate_iterates"] is True


def test_spsa_iterate_evaluation_is_charged_and_never_half_paid(toy_problem):
    ev, _ = _run(toy_problem, BENCH_SPSA, 40)
    assert ev.roles[0] == CANDIDATE
    assert ev.roles[1:11] == [CALIBRATION] * 10
    steps = (40 - 11) // 3  # 9 full steps; a 10th (3 executions) would not fit
    assert ev.roles[11:] == [PROBE, PROBE, CANDIDATE] * steps
    assert ev.circuit_executions == 11 + 3 * steps <= 40
    assert ev.budget_exhausted


def test_spsa_iterate_is_measured_at_its_actual_parameters(toy_problem):
    """Each measured iterate theta_k is the centre of the next step's probes
    (theta_k +- c_k delta), and the last one is the returned point."""
    ev, outcome = _run(toy_problem, BENCH_SPSA, 60)
    points = np.array(ev.points)
    for k in range(11, len(ev.roles) - 3, 3):
        assert ev.roles[k + 2] == CANDIDATE
        np.testing.assert_allclose(
            points[k + 2], (points[k + 3] + points[k + 4]) / 2, atol=1e-12
        )
    np.testing.assert_array_equal(points[-1], outcome.params)
    assert ev.recorded_energy(outcome.params) == ev.history[-1]


def test_spsa_update_rule_is_unchanged_by_iterate_evaluation(toy_problem):
    """Measuring the iterates consumes no randomness and never enters the update: the probe
    points (hence every iterate) are the same with and without it."""
    plain, _ = _run(toy_problem, SpsaConfig(maxiter=bench.LARGE, seed=11), 200)
    measured, _ = _run(toy_problem, BENCH_SPSA, 200)
    probes_plain = [
        p for p, r in zip(plain.points, plain.roles, strict=True) if r != CANDIDATE
    ]
    probes_measured = [
        p
        for p, r in zip(measured.points, measured.roles, strict=True)
        if r != CANDIDATE
    ]
    n = len(probes_measured)
    assert n > 20
    np.testing.assert_array_equal(np.array(probes_measured), np.array(probes_plain[:n]))


def test_adam_roles(toy_problem):
    adam, _ = _run(toy_problem, BENCH_ADAM, 21)
    assert adam.roles[:6] == [CANDIDATE] + [PROBE] * 4 + [CANDIDATE]
    assert len(adam.roles) == len(adam.points) == len(adam.history)


@pytest.mark.parametrize("config", [BENCH_SPSA, BENCH_ADAM], ids=["SPSA", "ADAM-FD"])
def test_checkpoint_path_does_not_depend_on_the_budget_toy(toy_problem, config):
    """Toy-problem support only (the I1 evidence is the checkpoint-check command): the first
    evaluations of a 40-execution run equal those of a 120-execution run, and so does the
    best candidate at b = 40."""
    short, _ = _run(toy_problem, config, 40)
    long, _ = _run(toy_problem, config, 120)
    n = len(short.history)
    assert n >= 36
    np.testing.assert_array_equal(np.array(short.points), np.array(long.points[:n]))
    assert short.history == long.history[:n]
    assert short.roles == long.roles[:n]
    picks = [
        bench.best_candidate(bench.candidate_points(e.points, e.history, e.roles), 40)
        for e in (short, long)
    ]
    assert picks[0] is not None and picks[0] == picks[1]


def _toy_distribution():
    rng = np.random.default_rng(0)
    probs = rng.random(16) ** 3
    probs[[3, 9]] = 0.0  # impossible outcomes
    return probs / probs.sum()


def _counts(vector):
    return {format(i, "04b"): int(c) for i, c in enumerate(vector) if c}


def test_monte_carlo_p_value():
    simulated = np.array([1.0, 2.0, 3.0])
    assert bench.monte_carlo_p(5.0, simulated) == pytest.approx(1 / 4)
    assert bench.monte_carlo_p(0.0, simulated) == 1.0
    assert bench.monte_carlo_p(2.0, simulated) == pytest.approx(3 / 4)


def test_sampler_consistency_accepts_a_sample_of_the_exact_distribution():
    probs = _toy_distribution()
    counts = _counts(np.random.default_rng(1).multinomial(8192, probs))
    result = bench.sampler_consistency(
        counts,
        probs,
        probs[[0, 5]].sum(),
        {0, 5},
        np.random.default_rng(2),
        replicates=1999,
    )
    assert result["shots_with_zero_exact_probability"] == 0
    assert result["total_variation_mc_p"] > 0.01
    assert result["hamming_weight_chi2_mc_p"] > 0.01
    assert result["minimum_attainable_mc_p"] == pytest.approx(1 / 2000)
    assert result["passed"]


def test_sampler_consistency_rejects_a_wrong_distribution():
    probs = _toy_distribution()
    wrong = np.roll(probs, 1)
    wrong[[3, 9]] = 0.0
    wrong /= wrong.sum()
    counts = _counts(np.random.default_rng(1).multinomial(8192, wrong))
    result = bench.sampler_consistency(
        counts,
        probs,
        probs[[0, 5]].sum(),
        {0, 5},
        np.random.default_rng(2),
        replicates=1999,
    )
    assert result["total_variation_mc_p"] == pytest.approx(1 / 2000)
    assert not result["passed"]


def test_sampler_consistency_fails_on_an_impossible_outcome():
    probs = _toy_distribution()
    vector = np.random.default_rng(1).multinomial(8191, probs)
    vector[3] += 1  # one shot on an outcome of exact probability 0
    result = bench.sampler_consistency(
        _counts(vector),
        probs,
        probs[[0, 5]].sum(),
        {0, 5},
        np.random.default_rng(2),
        replicates=199,
    )
    assert result["shots_with_zero_exact_probability"] == 1
    assert result["total_variation_mc_p"] == 0.0
    assert not result["passed"]


def test_sampler_monte_carlo_is_seeded():
    probs = _toy_distribution()
    counts = _counts(np.random.default_rng(1).multinomial(8192, probs))
    a = bench.sampler_consistency(
        counts, probs, 0.5, {0}, np.random.default_rng(3), replicates=99
    )
    b = bench.sampler_consistency(
        counts, probs, 0.5, {0}, np.random.default_rng(3), replicates=99
    )
    assert a == b


def fake_record(
    spec, p_opt, p_valid=0.6, seconds=1.0, executions=None, returned_factor=1.0
):
    """A synthetic completed record with every field the runner and analysis read."""
    executions = spec["budget"] if executions is None else executions
    uniform_opt, uniform_valid = 1 / 2**16, 24 / 2**16

    def summary(popt):
        return {
            "p_optimal": popt,
            "p_valid": p_valid,
            "uniform_p_optimal": uniform_opt,
            "uniform_p_valid": uniform_valid,
            "optimal_enrichment": popt / uniform_opt,
            "valid_enrichment": p_valid / uniform_valid,
            "conditional_distance_ratio": 1.05,
            "per_shot_budget": {
                str(s): {
                    "p_any_valid": 1 - (1 - p_valid) ** s,
                    "p_optimum_found": 1 - (1 - popt) ** s,
                    "expected_best_gap_percent": 0.0 if popt > 0 else 5.0,
                }
                for s in bench.SHOT_BUDGETS
            },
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
            "candidate_evaluations": executions,
            "gradient_probe_evaluations": 0,
            "calibration_evaluations": 0,
            "gradient_evaluations": 0,
            "gradient_circuit_executions": 0,
        },
        "energies": {
            "initial": 100.0,
            "best_candidate_judged": 60.0 - 100 * p_opt,
            "best_candidate_exact": 60.0 - 100 * p_opt,
            "returned": 60.0 - 100 * p_opt * returned_factor,
            "best_evaluated": 60.0 - 100 * p_opt,
        },
        "sampled_returned": {"at": "returned", "valid_rate_percent": 100 * p_valid},
        "sampled": {
            "at": "best_candidate",
            "valid_rate_percent": 100 * p_valid,
            "best_distance": 44.085,
            "optimality_gap_percent": 0.0,
            "found_optimum": True,
        },
        "final_params": {"returned": params, "best_candidate": params},
        "candidate_selection": {"kind": bench.MEASURED},
        "exact": {
            "primary": "best_candidate",
            "best_candidate": summary(p_opt),
            "returned": summary(p_opt * returned_factor),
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


NO_COUNTS = {"best_candidate": {}, "returned": {}}


@pytest.fixture
def pilot_dir(tmp_path, monkeypatch):
    """A pilot-kind directory in tmp_path (configuration frozen, gradient checked); runs are
    faked. Used only to exercise execute / resume; the real pilot is never re-run."""
    if not PHNOM_PENH_MATRIX_PATH.exists():
        pytest.skip("data/phnom_penh_matrix.csv not present")
    directory = bench.create(bench.PILOT, root=tmp_path)
    monkeypatch.setattr(bench, "warm_up", lambda *a, **k: None)
    return directory


def test_create_writes_a_frozen_directory(pilot_dir):
    layout = bench.Layout(pilot_dir)
    for path in (
        layout.config_file,
        layout.config_dir / "gradient_check.json",
        layout.instances / "I1.csv",
        layout.manifest,
    ):
        assert path.is_file(), path
    stored, fp = bench.verify_configuration(pilot_dir)
    assert stored["config_fingerprint"] == fp


def test_execute_then_resume_skips_completed(pilot_dir, monkeypatch):
    calls = []

    def fake_run_one(spec, config, matrices):
        calls.append(spec["run_id"])
        counts = {"0000000000000001": 8192}
        return fake_record(spec, 0.01), {"best_candidate": counts, "returned": counts}

    monkeypatch.setattr(bench, "run_one", fake_run_one)
    tally = bench.execute(pilot_dir, stages="P")
    assert tally["completed_now"] == 8 and len(calls) == 8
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
        return fake_record(spec, 0.01), NO_COUNTS

    monkeypatch.setattr(bench, "run_one", failing)
    tally = bench.execute(pilot_dir, stages="P")
    assert tally["failed_now"] == 1 and tally["completed_now"] == 7

    monkeypatch.setattr(
        bench, "run_one", lambda spec, c, m: (fake_record(spec, 0.02), NO_COUNTS)
    )
    layout = bench.Layout(pilot_dir)
    other = plan[1]["run_id"]
    text = layout.run_file(other).read_text("utf-8")
    layout.run_file(other).write_text(
        text.replace('"completed"', '"COMPLETED"', 1), "utf-8"
    )
    tally = bench.execute(pilot_dir, stages="P")
    assert tally["completed_now"] == 2
    assert list((layout.runs / "failed").glob(f"{victim}.*.json"))
    assert list((layout.runs / "corrupt").glob(f"{other}.*.json"))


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


@needs_i1
@pytest.mark.parametrize("optimizer", ["COBYLA", "SPSA", "ADAM"])
def test_one_real_short_run_records_consistent_exact_metrics(optimizer):
    config = bench.build_configuration(bench.BENCHMARK)
    spec = next(
        r
        for r in config["runs"]
        if r["stage"] == "B"
        and r["optimizer"] == optimizer
        and r["p"] == 1
        and r["simulator"] == bench.AER
        and r["seed"] == 0
    )
    spec = {**spec, "budget": 40, "checkpoints": [20, 40]}
    matrix = load_matrix(PHNOM_PENH_MATRIX_PATH)
    record, counts = bench.run_one(spec, config, {"I1": matrix})

    assert record["status"] == "completed"
    counters = record["counters"]
    assert counters["circuit_executions"] <= 40
    assert (
        counters["candidate_evaluations"]
        + counters["gradient_probe_evaluations"]
        + counters["calibration_evaluations"]
        == counters["objective_evaluations"]
    )
    assert set(counts) == {"best_candidate", "returned"}
    assert all(sum(c.values()) == config["shots"] for c in counts.values())
    assert record["sampled"]["at"] == "best_candidate"
    assert record["sampled_returned"]["at"] == "returned"
    cand = record["exact"]["best_candidate"]
    assert 0 <= cand["p_optimal"] <= cand["p_valid"] <= 1

    # The best candidate is an actually evaluated CANDIDATE point, and its judged (measured)
    # energy, its exact energy and its parameters all describe that same point.
    chosen = record["candidate_selection"]["sources"][0]
    assert record["evaluation_roles"][chosen] == CANDIDATE
    assert (
        record["energies"]["best_candidate_judged"] == record["energy_history"][chosen]
    )
    assert record["energies"]["best_candidate_judged"] == pytest.approx(
        record["energies"]["best_candidate_exact"], rel=1e-8, abs=1e-8
    )
    if optimizer == "SPSA":
        roles = record["evaluation_roles"]
        assert roles[11:] == [PROBE, PROBE, CANDIDATE] * ((40 - 11) // 3)

    weight = config["instances"]["I1"]["penalty"]["penalty_weight"]
    _, circuit, _ = bench._problem(matrix, weight, 1)
    for point in ("best_candidate", "returned"):
        params = record["final_params"][point]
        x = join_params(circuit, params["betas"], params["gammas"])
        assert exact_distribution(circuit, x, matrix).p_optimal == pytest.approx(
            record["exact"][point]["p_optimal"], abs=1e-12
        )
    best_x = np.array(record["evaluated_points"][chosen])
    split = record["final_params"]["best_candidate"]
    np.testing.assert_allclose(
        join_params(circuit, split["betas"], split["gammas"]), best_x
    )
    if record["final_params"]["best_candidate"] == record["final_params"]["returned"]:
        assert counts["best_candidate"] == counts["returned"]  # same point, same seed

    c20, c40 = record["checkpoints"]
    assert (c20["budget"], c40["budget"]) == (20, 40)
    assert c40["best_energy"] <= c20["best_energy"]
    assert c40["p_optimal"] == pytest.approx(cand["p_optimal"])
    assert (
        len(record["energy_history"])
        == len(record["evaluated_points"])
        == len(record["evaluation_roles"])
    )
    if optimizer == "COBYLA":
        assert counters["gradient_probe_evaluations"] == 0
    else:
        assert counters["gradient_probe_evaluations"] > 0
    json.dumps(bench.seal(record))


BASE = {"COBYLA": 0.02, "SPSA": 0.005, "ADAM": 0.001}


def synthetic_config():
    return {
        "schema": bench.SCHEMA,
        "kind": bench.BENCHMARK,
        "instance_order": ["I1"],
        "design": {"seeds": list(bench.PRIMARY_SEEDS)},
        "budget": {"checkpoints": list(bench.CHECKPOINTS)},
        "selection_protocol": bench.SELECTION_PROTOCOL,
        "runs": bench.benchmark_plan(STAGE_D_BUDGETS),
        "config_fingerprint": "f" * 64,
    }


def synthetic_records(
    config, base=BASE, p_valid=None, jitter=True, returned_factor=1.0
):
    records = []
    for spec in config["runs"]:
        optimizer = spec["variant"] if spec["variant"] in base else "ADAM"
        k = list(base).index(optimizer) if jitter else 0
        p_opt = (
            base[optimizer]
            * (1 + 0.1 * spec["seed"])
            * (1 + 0.01 * ((7 * spec["seed"] + k) % 5))
        )
        seconds = 1.0 if spec["simulator"] == bench.AER else 10.0
        valid = (p_valid or {}).get(optimizer, 0.6)
        records.append(
            fake_record(
                spec,
                p_opt,
                p_valid=valid,
                seconds=seconds,
                returned_factor=returned_factor,
            )
        )
    return records


def test_holm_adjustment():
    adjusted = analysis.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adjusted["a"] == pytest.approx(0.03)
    assert adjusted["c"] == pytest.approx(0.06)
    assert adjusted["b"] == pytest.approx(0.06)  # monotone


def test_wilcoxon_of_identical_values_is_one():
    assert analysis.wilcoxon_p([0.0] * 5) == 1.0
    assert analysis.wilcoxon_p(range(1, 11)) == pytest.approx(2 / 1024)


def test_selection_picks_the_clearly_best_optimizer():
    config = synthetic_config()
    result = analysis.select_optimizer(config, synthetic_records(config), 2)
    assert result["status"] == "selected"
    assert result["winner"] == "COBYLA"
    assert result["decided_at"].startswith("1 ")
    primary = result["steps"][1]
    assert primary["blocks"] == 10
    assert len(primary["pairs"]) == 3  # every pair is tested
    assert primary["friedman"]["p"] < 0.05
    for pair in primary["pairs"].values():
        assert pair["p_holm"] >= pair["p"]
        lo, hi = pair["difference_ci95"]
        assert lo <= pair["median_difference_a_better"] <= hi


def test_selection_follows_the_data():
    config = synthetic_config()
    records = synthetic_records(
        config, base={"COBYLA": 0.001, "SPSA": 0.03, "ADAM": 0.004}
    )
    assert analysis.select_optimizer(config, records, 2)["winner"] == "SPSA"


def test_identical_optimizers_give_no_winner():
    config = synthetic_config()
    records = synthetic_records(
        config, base={"COBYLA": 0.01, "SPSA": 0.01, "ADAM": 0.01}, jitter=False
    )
    result = analysis.select_optimizer(config, records, 2)
    assert result["winner"] is None
    assert result["status"] == "no statistically supported winner"
    assert result["indistinguishable"] == ["COBYLA", "SPSA", "ADAM"]


def test_differences_within_the_margin_give_no_winner():
    config = synthetic_config()
    records = synthetic_records(
        config, base={"COBYLA": 0.0100, "SPSA": 0.0102, "ADAM": 0.001}
    )
    result = analysis.select_optimizer(config, records, 2)
    assert result["winner"] is None
    assert result["indistinguishable"] == ["COBYLA", "SPSA"]  # ADAM is clearly worse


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
        k
        for k, r in enumerate(records)
        if r["stage"] == "B" and r["p"] == 2 and r["simulator"] == bench.AER
    )
    records[index] = {**config["runs"][index], "status": "missing"}
    result = analysis.select_optimizer(config, records, 2)
    assert result["winner"] is None and result["status"] == "incomplete"


def test_primary_uses_the_best_candidate_not_the_returned_point():
    config = synthetic_config()
    records = synthetic_records(config, returned_factor=0.5)
    cobyla = next(r for r in records if r["variant"] == "COBYLA" and r["stage"] == "B")
    assert analysis.p_optimal(cobyla) == cobyla["exact"]["best_candidate"]["p_optimal"]
    assert analysis.p_optimal(cobyla, analysis.NATIVE_POINT) == pytest.approx(
        0.5 * analysis.p_optimal(cobyla)
    )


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
    # Reference 10x slower in every pair
    assert summary["decision"]["simulator"] == bench.AER
    assert summary["counts"]["planned"] == 128
    assert summary["counts"]["stage_b_completed"] == 120
    assert summary["counts"]["stage_d_completed"] == 8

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
    assert "**COBYLA**" in report
    assert "do not establish generalization" in report
    assert "© OpenStreetMap contributors" in report
    assert "best candidate" in report
    assert "figures/1_optimizer_performance.png" in report
    assert len(summary["stage_d"]) == 4
    # 2 depths x 2 simulators x 3 optimizers
    assert len(summary["optimizer_table"]) == 12


def test_analyze_without_stage_a_makes_no_simulator_decision(tmp_path):
    config = synthetic_config()
    directory = tmp_path / "benchmark_test"
    write_benchmark(directory, config, synthetic_records(config))
    summary = analysis.analyze(directory)
    assert summary["decision"]["simulator"] is None
    assert "Stage A" in summary["decision"]["simulator_status"]


def test_analyze_on_partial_results_decides_nothing_and_says_so(tmp_path):
    config = synthetic_config()
    records = [
        r
        for r in synthetic_records(config)
        if not (r["stage"] == "B" and r["p"] == 2 and r["simulator"] == bench.AER)
    ]
    directory = tmp_path / "benchmark_test"
    write_benchmark(directory, config, records)
    summary = analysis.analyze(directory)
    assert summary["decision"]["optimizer"] is None
    assert summary["counts"]["pending"] == 30
    report = (bench.Layout(directory).analysis / "REPORT.md").read_text("utf-8")
    assert "no decision" in report


def test_analyze_reports_no_winner_honestly(tmp_path):
    config = synthetic_config()
    records = synthetic_records(
        config, base={"COBYLA": 0.01, "SPSA": 0.01, "ADAM": 0.01}, jitter=False
    )
    directory = tmp_path / "benchmark_test"
    write_benchmark(directory, config, records)
    summary = analysis.analyze(directory)
    assert summary["decision"]["optimizer"] is None
    assert (
        summary["decision"]["optimizer_status"] == "no statistically supported winner"
    )
    report = (bench.Layout(directory).analysis / "REPORT.md").read_text("utf-8")
    assert "no statistically supported winner" in report


def test_zero_probabilities_are_drawn_not_dropped(tmp_path):
    config = synthetic_config()
    records = synthetic_records(
        config, base={"COBYLA": 0.01, "SPSA": 0.0, "ADAM": 0.002}
    )
    rows = charts.figure_1_rows(config, records)
    assert (
        sum(r["exact_p_optimal_percent"] == 0 for r in rows if r["optimizer"] == "SPSA")
        == 20
    )
    directory = tmp_path / "benchmark_test"
    write_benchmark(directory, config, records)
    summary = analysis.analyze(directory)
    spsa = next(
        r
        for r in summary["optimizer_table"]
        if r["optimizer"] == "SPSA" and r["p"] == 2 and r["simulator"] == "Aer"
    )
    assert spsa["runs_with_p_optimal_zero"] == 10
    assert any("P(optimal) = 0" in note for note in summary["notes"])


@needs_i1
def test_v1_configuration_is_unchanged():
    """Benchmark v2 must not alter the frozen v1 configuration (results/archive/old_benchmark_v1).

    The fingerprint also covers the installed library versions, which describe the computer,
    not the experiment, so every other part is compared with the archive; the full fingerprint
    is compared only when the library versions are the archived ones."""
    from atsp.experiments import optimizer_simulator_benchmark as v1

    assert v1.CURRENT_BENCHMARK.parts[-2:] == ("archive", "old_benchmark_v1")
    config_file = (
        v1.CURRENT_BENCHMARK
        / "supporting_data/experiment_details/experiment_config.json"
    )
    archived = json.loads(config_file.read_text(encoding="utf-8"))
    frozen = {
        k: v
        for k, v in archived.items()
        if k not in ("config_fingerprint", "created_at")
    }
    assert archived["config_fingerprint"] == V1_FINGERPRINT
    assert v1.fingerprint(frozen) == V1_FINGERPRINT

    current = v1.build_configuration()
    assert set(current) == set(frozen)
    changed = [
        key
        for key in current
        if key != "dependency_versions"
        and v1.canonical(v1._jsonable(current[key])) != v1.canonical(frozen[key])
    ]
    assert changed == []
    if current["dependency_versions"] == frozen["dependency_versions"]:
        assert v1.fingerprint(current) == V1_FINGERPRINT


def test_v1_and_v2_hash_and_write_records_with_the_same_helpers():
    """Both benchmark versions use benchmark_io, so a sealed record means the same thing in
    each; v1 still offers the old names for archived tooling."""
    from atsp.experiments import benchmark_io
    from atsp.experiments import optimizer_simulator_benchmark as v1

    for name in (
        "seal",
        "canonical",
        "_jsonable",
        "fingerprint",
        "_move_aside",
        "_now",
    ):
        assert getattr(v1, name) is getattr(benchmark_io, name)
    for name in ("seal", "is_sealed", "fingerprint", "_move_aside", "_now"):
        assert getattr(bench, name) is getattr(benchmark_io, name)
    record = benchmark_io.seal({"a": np.float64(1.5), "b": [np.int64(2)], "c": np.nan})
    assert record["c"] is None and benchmark_io.is_sealed(record)
    assert not benchmark_io.is_sealed({**record, "a": 2.5})


@pytest.mark.parametrize(
    "module",
    [
        "atsp.experiments.optimizer_simulator_benchmark_v2",
        "atsp.experiments.benchmark_v2_analysis",
        "atsp.experiments.benchmark_v2_charts",
        "atsp.experiments.deployment_selection",
    ],
)
def test_each_benchmark_module_imports_on_its_own(module):
    """The runner -> analysis and analysis -> charts links are imported inside the functions
    that use them; moving either to the top of its module would create an import cycle that
    only shows up in a fresh interpreter."""
    import subprocess
    import sys

    subprocess.run([sys.executable, "-c", f"import {module}"], check=True)


def test_pilot_check_reproduces_the_stored_pilot_file(tmp_path):
    """pilot_check is kept for provenance: from the stored pilot runs it must still write
    exactly the published pilot_check.json."""
    import shutil

    published = bench.OUTPUT_ROOT / "pilot_20261203_210501"
    if not published.exists():
        pytest.skip("pilot directory not present")
    copy = tmp_path / published.name
    shutil.copytree(published, copy)
    (copy / "pilot_check.json").unlink()
    bench.pilot_check(copy)
    assert (copy / "pilot_check.json").read_bytes() == (
        published / "pilot_check.json"
    ).read_bytes()


STAGE_A_PASSED = {"passed": {"estimator": True, "sampler": True}}
MEMORY = {bench.AER: 100, bench.REFERENCE: 100}


@pytest.mark.parametrize(
    ("stage_a", "pairs", "ci", "memory", "winner", "status_or_reason"),
    [
        (None, 60, (2.0, 3.0), MEMORY, None, "undecided: Stage A has not been run"),
        (
            {"passed": {"estimator": True, "sampler": False}},
            60,
            (2.0, 3.0),
            MEMORY,
            None,
            "undecided: Stage A equivalence failed; investigate first",
        ),
        (
            STAGE_A_PASSED,
            59,
            (2.0, 3.0),
            MEMORY,
            None,
            "incomplete: 59 of 60 Stage B pairs completed",
        ),
        (STAGE_A_PASSED, 60, (2.0, 3.0), MEMORY, "aer", "Aer faster (ratio CI > 1)"),
        (
            STAGE_A_PASSED,
            60,
            (0.2, 0.5),
            MEMORY,
            "reference",
            "Reference faster (ratio CI < 1)",
        ),
        (
            STAGE_A_PASSED,
            60,
            (0.9, 1.1),
            {bench.AER: 100, bench.REFERENCE: 111},
            "aer",
            "runtime tie; Aer uses less peak memory",
        ),
        (
            STAGE_A_PASSED,
            60,
            (0.9, 1.1),
            {bench.AER: 111, bench.REFERENCE: 100},
            "reference",
            "runtime tie; Reference uses less peak memory",
        ),
        (
            STAGE_A_PASSED,
            60,
            (None, None),
            {bench.AER: 105, bench.REFERENCE: 100},
            "reference",
            "runtime and memory tie; fewer dependencies",
        ),
    ],
)
def test_simulator_decision_follows_the_pre_registered_ladder(
    stage_a, pairs, ci, memory, winner, status_or_reason
):
    decision = analysis.simulator_decision(stage_a, pairs, 60, ci, memory)
    assert decision["winner"] == winner
    if winner is None:
        assert decision == {"winner": None, "status": status_or_reason}
    else:
        assert decision == {
            "winner": winner,
            "status": "decided",
            "reason": status_or_reason,
        }
