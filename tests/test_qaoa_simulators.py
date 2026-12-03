"""Simulator selection and reproducibility (primitives.py, optimize, run_qaoa).

Different simulators give the same exact energies but NOT the same optimizer paths or sampled
counts, so cross-simulator tests compare energies only. Bit-for-bit comparisons are made only
between runs that use the same primitives.
"""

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

from atsp.core import PHNOM_PENH_MATRIX_PATH, TOY_MATRIX_PATH, load_matrix
from atsp.qaoa.circuit import build_qaoa_circuit
from atsp.qaoa.optimizer import expected_energy, optimize
from atsp.qaoa.primitives import (
    AER,
    CUSTOM,
    REFERENCE,
    make_estimator,
    make_sampler,
    resolve_simulator,
)
from atsp.qaoa.qiskit_operator import build_cost_hamiltonian
from atsp.qaoa.solver import run_qaoa, sample_counts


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
