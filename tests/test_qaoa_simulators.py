"""Simulator selection and reproducibility (primitives.py, run_qaoa, real_experiment).

Different simulators give the same exact energies but NOT the same optimizer paths or sampled
counts, so cross-simulator tests compare energies only. Bit-for-bit comparisons are made only
between runs that use the same primitives.
"""

import csv
import json

import numpy as np
import pytest
import qiskit
import qiskit_aer
from qiskit.primitives import (
    BaseEstimatorV2,
    StatevectorEstimator,
    StatevectorSampler,
)
from qiskit_aer.primitives import EstimatorV2 as AerEstimator
from qiskit_aer.primitives import SamplerV2 as AerSampler

from atsp.core import PHNOM_PENH_MATRIX_PATH, RESULTS_DIR, TOY_MATRIX_PATH, load_matrix
from atsp.qaoa import real_experiment as experiment
from atsp.qaoa.circuit import build_qaoa_circuit, join_params
from atsp.qaoa.optimizer import expected_energy, optimize
from atsp.qaoa.penalty import analyze_penalty
from atsp.qaoa.primitives import (
    AER,
    CUSTOM,
    REFERENCE,
    class_path,
    make_estimator,
    make_sampler,
    resolve_simulator,
)
from atsp.qaoa.qiskit_operator import build_cost_hamiltonian
from atsp.qaoa.solver import compute_metrics, decode_counts, run_qaoa, sample_counts

HISTORICAL_DIR = RESULTS_DIR / "qaoa_real"


@pytest.fixture(scope="module")
def toy():
    return load_matrix(TOY_MATRIX_PATH)


@pytest.fixture(scope="module")
def real():
    return load_matrix(PHNOM_PENH_MATRIX_PATH)


class CountingEstimator(BaseEstimatorV2):
    """Delegates to StatevectorEstimator and counts calls (no computation is faked)."""

    def __init__(self):
        self.inner = StatevectorEstimator()
        self.calls = 0

    def run(self, pubs, *, precision=None):
        self.calls += 1
        return self.inner.run(pubs, precision=precision)


# ------------------------------------------------------------------ selection


def test_named_simulators_build_the_expected_primitives():
    assert isinstance(make_estimator(AER), AerEstimator)
    assert isinstance(make_sampler(AER, seed=1), AerSampler)
    assert isinstance(make_estimator(REFERENCE), StatevectorEstimator)
    assert isinstance(make_sampler(REFERENCE, seed=1), StatevectorSampler)
    assert isinstance(make_estimator(), AerEstimator)  # Aer is the default
    with pytest.raises(ValueError, match="simulator"):
        make_estimator("gpu")
    with pytest.raises(ValueError, match="simulator"):
        make_sampler("gpu")


def test_resolve_simulator_rejects_contradictions():
    assert resolve_simulator(None) == AER
    assert resolve_simulator(REFERENCE) == REFERENCE
    assert resolve_simulator(None, StatevectorEstimator()) == AER
    with pytest.raises(ValueError, match="not both"):
        resolve_simulator(REFERENCE, StatevectorEstimator())
    with pytest.raises(ValueError, match="not both"):
        resolve_simulator(AER, sampler=StatevectorSampler())
    with pytest.raises(ValueError, match="simulator"):
        resolve_simulator("gpu")


def test_contradictory_configurations_are_rejected_everywhere(toy):
    op = build_cost_hamiltonian(toy, 20)
    circuit, _ = build_qaoa_circuit(op, 1)
    with pytest.raises(ValueError, match="not both"):
        optimize(
            circuit, op, restarts=1, simulator=AER, estimator=StatevectorEstimator()
        )
    with pytest.raises(ValueError, match="not both"):
        run_qaoa(toy, 20, 1, 1, 8, simulator=REFERENCE, sampler=StatevectorSampler())
    with pytest.raises(ValueError, match="simulator"):
        run_qaoa(toy, 20, 1, 1, 8, simulator="gpu")
    with pytest.raises(ValueError, match="seed"):
        sample_counts(circuit, np.zeros(2), 8, seed=1, sampler=StatevectorSampler())
    with pytest.raises(ValueError, match="not both"):
        sample_counts(
            circuit, np.zeros(2), 8, sampler=StatevectorSampler(), simulator=AER
        )


@pytest.mark.parametrize("name", ["toy", "real"])
@pytest.mark.parametrize("reps", [1, 2])
def test_simulators_agree_on_exact_energies(name, reps, request):
    """Both estimators are exact (precision 0): the same state gives the same <H_C>."""
    matrix = request.getfixturevalue(name)
    op = build_cost_hamiltonian(matrix, 20 if name == "toy" else 36.764375)
    circuit, _ = build_qaoa_circuit(op, reps)
    params = np.random.default_rng(7).uniform(0, np.pi, circuit.num_parameters)
    aer = expected_energy(circuit, params, op, make_estimator(AER))
    ref = expected_energy(circuit, params, op, make_estimator(REFERENCE))
    assert aer == pytest.approx(ref, rel=1e-10, abs=1e-9)


@pytest.mark.parametrize("simulator", [AER, REFERENCE])
def test_same_simulator_and_seed_give_the_same_counts(toy, simulator):
    op = build_cost_hamiltonian(toy, 20)
    circuit, _ = build_qaoa_circuit(op, 1)
    params = np.array([0.3, 0.8])
    first = sample_counts(circuit, params, 300, seed=5, simulator=simulator)
    assert first == sample_counts(circuit, params, 300, seed=5, simulator=simulator)
    assert sum(first.values()) == 300


# -------------------------------------------------------------------- run_qaoa


def test_aer_is_the_default_and_is_recorded(toy):
    run = run_qaoa(toy, 20, reps=1, restarts=1, shots=128, seed=2, maxiter=8)
    meta = run.simulator
    assert meta["simulator"] == AER == run.report()["simulator"]
    assert meta["estimator"] == "qiskit_aer.primitives.EstimatorV2"
    assert meta["sampler"] == "qiskit_aer.primitives.SamplerV2"
    assert meta["aer_method"] == "statevector"
    assert meta["sampler_seed"] == 2 == run.report()["seed"]
    assert meta["versions"]["qiskit"] == qiskit.__version__
    assert meta["versions"]["qiskit_aer"] == qiskit_aer.__version__
    json.dumps(meta)
    named = run_qaoa(
        toy, 20, reps=1, restarts=1, shots=128, seed=2, maxiter=8, simulator=AER
    )
    assert named.counts == run.counts  # explicit "aer" is the default


def test_reference_simulator_matches_the_historical_pipeline(toy):
    """simulator="reference" is exactly what run_qaoa did before the switch to Aer:
    COBYLA on StatevectorEstimator, then StatevectorSampler(seed=seed)."""
    op = build_cost_hamiltonian(toy, 20)
    circuit, _ = build_qaoa_circuit(op, 1)
    old = optimize(
        circuit, op, restarts=2, maxiter=15, seed=4, estimator=StatevectorEstimator()
    )
    measured = circuit.measure_all(inplace=False)
    old_counts = dict(
        StatevectorSampler(seed=4)
        .run([(measured, old.best_params)], shots=256)
        .result()[0]
        .data.meas.get_counts()
    )
    run = run_qaoa(
        toy, 20, reps=1, restarts=2, shots=256, seed=4, maxiter=15, simulator=REFERENCE
    )
    assert run.optimization.energy_history == old.energy_history
    assert np.array_equal(run.optimization.best_params, old.best_params)
    assert run.counts == old_counts
    assert run.simulator["simulator"] == REFERENCE
    assert run.simulator["estimator"] == "qiskit.primitives.StatevectorEstimator"
    assert run.simulator["sampler"] == "qiskit.primitives.StatevectorSampler"


def test_injected_primitives_are_used_and_recorded(toy):
    estimator = CountingEstimator()
    run = run_qaoa(
        toy,
        20,
        reps=1,
        restarts=2,
        shots=128,
        seed=3,
        maxiter=10,
        estimator=estimator,
        sampler=StatevectorSampler(seed=3),
    )
    assert estimator.calls == run.optimization.num_evaluations > 0
    assert run.simulator["simulator"] == CUSTOM
    assert run.simulator["estimator"].endswith("CountingEstimator")
    assert run.simulator["sampler"] == "qiskit.primitives.StatevectorSampler"
    assert (
        run.simulator["sampler_seed"] is None
    )  # the injected sampler keeps its own seed
    # Same primitives and seeds as the named reference configuration -> identical run.
    reference = run_qaoa(
        toy, 20, reps=1, restarts=2, shots=128, seed=3, maxiter=10, simulator=REFERENCE
    )
    assert run.counts == reference.counts
    assert np.array_equal(
        run.optimization.best_params, reference.optimization.best_params
    )


def test_injecting_one_primitive_builds_the_other_from_the_default(toy):
    run = run_qaoa(
        toy,
        20,
        reps=1,
        restarts=1,
        shots=64,
        seed=0,
        maxiter=6,
        sampler=StatevectorSampler(seed=0),
    )
    assert run.simulator["simulator"] == CUSTOM
    assert run.simulator["estimator"] == "qiskit_aer.primitives.EstimatorV2"
    assert run.simulator["sampler"] == "qiskit.primitives.StatevectorSampler"


def test_layerwise_uses_the_selected_estimator(toy):
    estimator = CountingEstimator()
    run = run_qaoa(
        toy,
        20,
        reps=2,
        restarts=1,
        shots=64,
        seed=0,
        maxiter=8,
        initialization="layerwise",
        estimator=estimator,
    )
    assert estimator.calls == run.chain_evaluations


# ------------------------------------------------------- historical experiment


def historical_rows():
    with (HISTORICAL_DIR / "qaoa_runs.csv").open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def test_historical_files_are_readable(real):
    record = experiment.load_experiment_record(HISTORICAL_DIR / "penalty_analysis.json")
    assert record.schema_version == 1
    assert record.analysis == analyze_penalty(real)
    assert record.analysis.suggested_penalty_weight == pytest.approx(36.764375)
    assert record.stages == (experiment.SCREENING, experiment.FOLLOW_UP)
    assert record.simulator["simulator"] == REFERENCE and record.simulator["inferred"]
    assert record.simulator["estimator"] == class_path(make_estimator(REFERENCE))
    assert record.simulator["sampler"] == class_path(make_sampler(REFERENCE))
    assert len(record.feasibility) == 6

    rows = historical_rows()
    assert len(rows) == 16
    for row in rows:  # provenance needed to repeat each run is all present
        for key in (
            "stage",
            "p",
            "lambda",
            "seed",
            "shots",
            "restarts",
            "max_evaluations",
            "evaluations",
            "success",
            "status",
            "message",
            "termination",
        ):
            assert row[key] != ""
        assert row["optimizer"] == "COBYLA"


@pytest.mark.parametrize(
    "stage, lam, seed",
    [
        ("screening", "20.0", "0"),
        ("screening", "36.764375", "1"),
        ("follow_up", "28.0", "1"),
    ],
)
def test_historical_samples_reproduce_from_recorded_angles(real, stage, lam, seed):
    """With the recorded angles, the reference primitives reproduce the stored energy and the
    stored sample statistics exactly. (Aer reproduces the energy, not the counts.)"""
    row = next(
        r
        for r in historical_rows()
        if (r["stage"], r["lambda"], r["seed"]) == (stage, lam, seed)
    )
    op = build_cost_hamiltonian(real, float(lam))
    circuit, scale = build_qaoa_circuit(op, int(row["p"]))
    params = join_params(circuit, json.loads(row["betas"]), json.loads(row["gammas"]))
    assert scale == pytest.approx(float(row["scale"]))

    final = float(row["final_energy"])
    assert expected_energy(circuit, params, op, make_estimator(REFERENCE)) == final
    assert expected_energy(circuit, params, op, make_estimator(AER)) == pytest.approx(
        final, rel=1e-10
    )

    counts = sample_counts(
        circuit, params, int(row["shots"]), int(seed), simulator=REFERENCE
    )
    m = compute_metrics(decode_counts(counts, real), real)
    assert m["valid_shots"] == int(row["valid_samples"])
    assert round(m["optimal_frequency"] * m["shots"]) == int(row["optimal_samples"])
    assert m["best_cost"] == pytest.approx(float(row["best_distance"]))
    expected_rank = int(row["optimum_rank"]) if row["optimum_rank"] else None
    assert m["optimum_rank"] == expected_rank


def test_experiment_records_simulator_and_reruns_from_the_record(toy, tmp_path):
    screening = experiment.Stage("screening", 1, (0,), 1, 6, 64)
    follow_up = experiment.Stage("follow_up", 2, (0,), 1, 6, 64)
    rows = experiment.run_experiment(
        toy, tmp_path, (12.0,), screening, follow_up, simulator=REFERENCE
    )
    data = json.loads((tmp_path / "penalty_analysis.json").read_text(encoding="utf-8"))
    assert data["schema_version"] == experiment.RESULT_SCHEMA_VERSION == 2
    meta = data["simulator"]
    assert meta["simulator"] == REFERENCE
    assert meta["estimator"] == "qiskit.primitives.StatevectorEstimator"
    assert meta["sampler"] == "qiskit.primitives.StatevectorSampler"
    assert meta["versions"]["qiskit"] == qiskit.__version__
    assert meta["versions"]["qiskit_aer"] == qiskit_aer.__version__
    assert all(row["simulator"] == REFERENCE for row in rows)
    with (tmp_path / "qaoa_runs.csv").open(encoding="utf-8", newline="") as file:
        assert {row["simulator"] for row in csv.DictReader(file)} == {REFERENCE}
    summary = (tmp_path / "experiment_summary.md").read_text(encoding="utf-8")
    assert "Simulator: `reference`" in summary
    assert "suggested penalty weight" in summary and "candidate" not in summary

    record = experiment.load_experiment_record(tmp_path / "penalty_analysis.json")
    assert record.schema_version == 2
    assert record.stages == (screening, follow_up)
    assert record.analysis == analyze_penalty(toy)
    first = rows[0]
    again = experiment.rerun_from_record(
        toy, record, first["stage"], first["lambda"], first["seed"]
    )
    for key in first.keys() - {"seconds"}:
        assert again[key] == first[key], key


def test_experiment_defaults_to_aer(toy, tmp_path):
    screening = experiment.Stage("screening", 1, (0,), 1, 6, 32)
    follow_up = experiment.Stage("follow_up", 1, (0,), 1, 6, 32)
    rows = experiment.run_experiment(toy, tmp_path, (), screening, follow_up)
    data = json.loads((tmp_path / "penalty_analysis.json").read_text(encoding="utf-8"))
    assert data["simulator"]["simulator"] == AER
    assert data["simulator"]["aer_method"] == "statevector"
    assert {row["simulator"] for row in rows} == {AER}


def test_rerun_refuses_injected_primitives(toy):
    record = experiment.parse_experiment_record(
        {
            "schema_version": 2,
            "simulator": {"simulator": CUSTOM},
            "analysis": analyze_penalty(toy).to_dict(),
            "feasibility": [],
            "stages": [
                {
                    "name": "s",
                    "reps": 1,
                    "seeds": [0],
                    "restarts": 1,
                    "maxiter": 4,
                    "shots": 8,
                }
            ],
        }
    )
    with pytest.raises(ValueError, match="named"):
        experiment.rerun_from_record(toy, record, "s", 20.0, 0)
    with pytest.raises(KeyError):
        record.stage("missing")


def test_unknown_schema_version_is_rejected():
    with pytest.raises(ValueError, match="schema_version"):
        experiment.parse_experiment_record({"schema_version": 99})
