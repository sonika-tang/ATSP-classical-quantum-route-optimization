"""The complete QAOA pipeline (Phase 5.3): run_qaoa for every optimizer x simulator pair at
both experimental depths, the result structure, objective consistency and error handling.

    matrix -> validation -> CostHamiltonian -> circuit -> primitives -> optimizer
           -> best angles -> measured circuit -> sampler -> decode -> metrics -> result

Existing files already cover the parts: optimizers (test_qaoa_optimizers.py), the shared
interface (test_qaoa_optimizer_interface.py), simulators (test_qaoa_simulator_interface.py) and
the circuit (test_qaoa_circuit_construction.py). This file checks that they work TOGETHER through
run_qaoa, for all six combinations at p = 1 (comparison) and p = 2 (primary). Exact checks use
the 9-qubit toy instance; a 16-qubit smoke test checks the real instance end to end.
"""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from qiskit.primitives import BaseEstimatorV2, StatevectorEstimator
from qiskit.quantum_info import Statevector

from atsp.core import (
    PHNOM_PENH_MATRIX_PATH,
    TOY_MATRIX_PATH,
    format_route,
    load_matrix,
    tour_cost,
)
from atsp.qaoa.circuit import join_params
from atsp.qaoa.gradients import gate_parameter_map
from atsp.qaoa.optimizer import NonFiniteEnergyError
from atsp.qaoa.optimizers import (
    CONVERGED,
    MAX_EVALUATIONS,
    MAX_ITERATIONS,
    OTHER_TERMINATION,
    AdamConfig,
    CobylaConfig,
    SpsaConfig,
)
from atsp.qaoa.primitives import AER, REFERENCE, SIMULATORS
from atsp.qaoa.solver import run_qaoa
from atsp.qaoa.validation import DistanceMatrixError

DEPTHS = (1, 2)  # comparison, primary
BUDGET = 250  # >= one exact Adam gradient on the toy at p = 2 (2 x 96 + 2 executions)
SHOTS = 128
SEED = 3
LAMBDA_TOY, LAMBDA_REAL = 20, 36.764375
TERMINATIONS = {CONVERGED, MAX_EVALUATIONS, MAX_ITERATIONS, OTHER_TERMINATION}
OPTIMIZERS = {
    "COBYLA": CobylaConfig(),
    "SPSA": SpsaConfig(maxiter=5, learning_rate=0.05),
    "ADAM": AdamConfig(maxiter=1),
}
COMBINATIONS = [
    (name, simulator, p)
    for name in OPTIMIZERS
    for simulator in SIMULATORS
    for p in DEPTHS
]
# Everything a QAOA run is compared on (Phase 5.3 result contract).
REPORT_KEYS = {
    "optimizer",
    "simulator",
    "p",
    "initial_betas",
    "initial_gammas",
    "betas",
    "gammas",
    "route_found",
    "best_route",
    "best_route_distance_km",
    "final_energy",
    "optimality_gap_percent",
    "valid_rate_percent",
    "optimal_route_hit_rate",
    "qubits",
    "circuit_depth",
    "gate_count",
    "objective_evaluations",
    "gradient_evaluations",
    "circuit_executions",
    "execution_time_s",
    "optimizer_time_s",
    "termination",
}


@pytest.fixture(scope="module")
def toy():
    return load_matrix(TOY_MATRIX_PATH)


@pytest.fixture(scope="module")
def real():
    return load_matrix(PHNOM_PENH_MATRIX_PATH)


@pytest.fixture(scope="module")
def toy_runs(toy):
    """One run_qaoa per (optimizer, simulator, p), same seed and budget for all."""
    return {
        (name, simulator, p): run_qaoa(
            toy,
            LAMBDA_TOY,
            reps=p,
            restarts=1,
            shots=SHOTS,
            seed=SEED,
            maxiter=BUDGET,
            simulator=simulator,
            optimizer=OPTIMIZERS[name],
        )
        for name, simulator, p in COMBINATIONS
    }


def exact_energy(run, params) -> float:
    """<psi|H_C|psi> from an independent statevector, unscaled operator, offset included."""
    state = Statevector(run.circuit.assign_parameters(params))
    return float(state.expectation_value(run.hamiltonian.operator).real)


# ------------------------------------------------------------------ all six combinations


@pytest.mark.parametrize("name, simulator, p", COMBINATIONS)
def test_pipeline_runs_and_reports_everything(toy_runs, toy, name, simulator, p):
    run = toy_runs[(name, simulator, p)]
    report = run.report()
    json.dumps(report)
    assert REPORT_KEYS <= set(report)
    assert report["optimizer"] == name and report["simulator"] == simulator
    assert report["p"] == p == run.reps
    assert report["qubits"] == 9 and report["gate_count"] == run.resources["gates"]
    assert report["circuit_depth"] == run.circuit.depth()
    assert report["termination"] in TERMINATIONS
    assert report["execution_time_s"] >= report["optimizer_time_s"] > 0

    # Parameter order: [betas..., gammas...], p of each, consistent with the stored vectors.
    best = run.optimization.best_run
    assert len(report["betas"]) == len(report["initial_betas"]) == p
    assert join_params(run.circuit, report["betas"], report["gammas"]).tolist() == (
        best.params.tolist()
    )
    assert (
        join_params(
            run.circuit, report["initial_betas"], report["initial_gammas"]
        ).tolist()
        == best.initial_params.tolist()
    )

    # Sampling: the configured shots, seed and simulator are what ran and what is recorded.
    assert sum(run.counts.values()) == SHOTS == report["shots"]
    assert run.simulator["simulator"] == simulator
    assert run.simulator["sampler_seed"] == SEED and run.simulator["shots"] == SHOTS

    # Route: only a valid sampled tour is ever reported, with its true distance.
    if report["route_found"]:
        tour = run.metrics["best_tour"]
        assert report["best_route"] == format_route(tour)
        assert report["best_route_distance_km"] == pytest.approx(tour_cost(tour, toy))
        optimum = run.metrics["optimal_cost"]
        assert report["optimality_gap_percent"] == pytest.approx(
            (report["best_route_distance_km"] - optimum) / optimum * 100
        )
    else:
        assert report["best_route"] is None
        assert report["best_route_distance_km"] is None
        assert report["optimality_gap_percent"] is None
    assert 0 <= report["optimal_route_hit_rate"] <= 1
    assert 0 <= report["valid_rate_percent"] <= 100


@pytest.mark.parametrize("name, simulator, p", COMBINATIONS)
def test_every_combination_optimizes_the_same_objective(toy_runs, name, simulator, p):
    """Final and initial energies equal the UNSCALED <H_C> (offset once) at the angles."""
    run = toy_runs[(name, simulator, p)]
    best = run.optimization.best_run
    assert best.energy == pytest.approx(exact_energy(run, best.params), abs=1e-8)
    assert best.initial_energy == pytest.approx(
        exact_energy(run, best.initial_params), abs=1e-8
    )
    assert run.report()["normalized_final_energy"] * run.scale == pytest.approx(
        best.energy
    )
    assert run.scale == run.hamiltonian.scale == 24.25


@pytest.mark.parametrize("p", DEPTHS)
def test_paired_runs_share_the_hamiltonian_and_the_start(toy_runs, p):
    runs = [toy_runs[(name, sim, p)] for name in OPTIMIZERS for sim in SIMULATORS]
    first = runs[0]
    for run in runs[1:]:
        assert (
            run.cost_op == first.cost_op
        )  # same CostHamiltonian operator, same offset
        assert run.scale == first.scale
        assert np.array_equal(
            run.optimization.best_run.initial_params,
            first.optimization.best_run.initial_params,
        )
        assert [q.name for q in run.circuit.parameters] == [
            q.name for q in first.circuit.parameters
        ]


@pytest.mark.parametrize("name, simulator, p", COMBINATIONS)
def test_budget_and_counters(toy_runs, name, simulator, p):
    run = toy_runs[(name, simulator, p)]
    best = run.optimization.best_run
    assert best.budget == BUDGET
    assert best.circuit_executions <= BUDGET
    assert best.circuit_executions == best.nfev + best.gradient_circuit_executions
    assert best.objective_evaluations == best.nfev == len(run.optimization.best_history)
    if name == "COBYLA":
        assert best.gradient_evaluations == best.gradient_circuit_executions == 0
    elif (
        name == "SPSA"
    ):  # 2-point estimates from paid objective values; no gradient circuits
        assert best.gradient_circuit_executions == 0
        assert best.gradient_evaluations == 5 and best.nfev == 1 + 2 * 5
    else:  # Adam: the exact gate-level parameter-shift gradient, 2 G circuits per gradient
        gates = gate_parameter_map(run.circuit).num_gates
        assert best.gradient_evaluations == 1
        assert best.gradient_circuit_executions == 2 * gates


def test_simulators_agree_on_energies_but_not_necessarily_on_counts(toy_runs):
    """Same start, same deterministic optimizer (Adam, one exact step): the energies agree;
    the sampled counts come from different random generators and are not compared."""
    for p in DEPTHS:
        aer, ref = (toy_runs[("ADAM", sim, p)] for sim in (AER, REFERENCE))
        assert aer.optimization.best_run.params == pytest.approx(
            ref.optimization.best_run.params, abs=1e-9
        )
        assert aer.optimization.best_energy == pytest.approx(
            ref.optimization.best_energy, abs=1e-8
        )


# ------------------------------------------------------------------ real 16-qubit instance


@pytest.mark.parametrize("name, simulator, p", COMBINATIONS)
def test_real_instance_smoke(real, name, simulator, p):
    """Tiny budgets: the 16-qubit pipeline completes for every combination and depth. Adam's
    first exact gradient costs more than the budget, so it stops on the budget (reported)."""
    config = {
        "COBYLA": CobylaConfig(),
        "SPSA": SpsaConfig(maxiter=2, learning_rate=0.05),
        "ADAM": AdamConfig(maxiter=1),
    }[name]
    run = run_qaoa(
        real,
        LAMBDA_REAL,
        reps=p,
        restarts=1,
        shots=64,
        seed=0,
        maxiter=6,
        simulator=simulator,
        optimizer=config,
    )
    report = run.report()
    assert report["qubits"] == 16 and report["p"] == p
    assert report["optimizer"] == name and report["simulator"] == simulator
    assert run.optimization.best_run.circuit_executions <= 6
    assert run.scale == pytest.approx(88.2045)
    assert np.isfinite(report["final_energy"])
    if name == "ADAM":
        assert (
            report["termination"] == MAX_EVALUATIONS and "budget" in report["message"]
        )


# ------------------------------------------------------------------ error handling


class CountingEstimator(BaseEstimatorV2):
    """Counts calls; used to prove that invalid input fails before any simulation."""

    def __init__(self):
        self.inner = StatevectorEstimator()
        self.calls = 0

    def run(self, pubs, *, precision=None):
        self.calls += 1
        return self.inner.run(pubs, precision=precision)


class ConstantEstimator(BaseEstimatorV2):
    """A broken simulator: every expectation value is `value`."""

    def __init__(self, value):
        self.value = value

    def run(self, pubs, *, precision=None):
        out = []
        for _, _, values in pubs:
            shape = np.asarray(values).shape[:-1] if np.ndim(values) > 1 else ()
            out.append(
                SimpleNamespace(data=SimpleNamespace(evs=np.full(shape, self.value)))
            )
        return SimpleNamespace(result=lambda: out)


class FailingEstimator(BaseEstimatorV2):
    def run(self, pubs, *, precision=None):
        raise RuntimeError("simulator crashed")


class FixedSampler:
    """A sampler that measures the same bitstring on every shot."""

    def __init__(self, bitstring):
        self.bitstring = bitstring

    def run(self, pubs, *, shots=None):
        counts = {self.bitstring: shots}
        item = SimpleNamespace(
            data=SimpleNamespace(meas=SimpleNamespace(get_counts=lambda: counts))
        )
        return SimpleNamespace(result=lambda: [item])


def tiny_run(matrix, **kwargs):
    settings = {"reps": 1, "restarts": 1, "shots": 16, "seed": 0, "maxiter": 6}
    return run_qaoa(matrix, LAMBDA_TOY, **{**settings, **kwargs})


@pytest.mark.parametrize(
    "kwargs, error, fragment",
    [
        ({"shots": 0}, ValueError, "shots"),
        ({"seed": -1}, ValueError, "seed"),
        ({"reps": 0}, ValueError, "reps"),
        ({"optimizer": {"name": "COBYLA"}}, TypeError, "optimizer"),
        ({"initialization": "warm"}, ValueError, "initialization"),
        ({"penalty_weight": -5.0}, ValueError, "enalty"),
    ],
)
def test_invalid_settings_fail_before_any_simulation(toy, kwargs, error, fragment):
    estimator = CountingEstimator()
    settings = {"reps": 1, "restarts": 1, "shots": 16, "seed": 0, "maxiter": 6}
    overrides = {k: v for k, v in kwargs.items() if k != "penalty_weight"}
    lam = kwargs.get("penalty_weight", LAMBDA_TOY)
    with pytest.raises(error, match=fragment):
        run_qaoa(toy, lam, **{**settings, **overrides}, estimator=estimator)
    assert estimator.calls == 0


def test_invalid_matrix_fails_before_any_simulation(toy):
    estimator = CountingEstimator()
    broken = toy.copy()
    broken[0, 1] = -1.0  # negative distance
    with pytest.raises(DistanceMatrixError):
        tiny_run(broken, estimator=estimator)
    assert estimator.calls == 0


def test_invalid_simulator_configuration(toy):
    with pytest.raises(ValueError, match="simulator"):
        tiny_run(toy, simulator="gpu")
    with pytest.raises(ValueError, match="not both"):
        tiny_run(toy, simulator=AER, estimator=StatevectorEstimator())


def test_invalid_optimizer_configuration_is_rejected_at_construction():
    with pytest.raises(ValueError, match="learning_rate"):
        AdamConfig(learning_rate=0)


def test_no_valid_measured_route_is_never_reported_as_a_route(toy):
    run = tiny_run(toy, sampler=FixedSampler("0" * 9))  # all-zero: no city assigned
    report = run.report()
    assert report["route_found"] is False
    assert report["best_route"] is None and report["best_route_distance_km"] is None
    assert report["optimality_gap_percent"] is None
    assert report["valid_rate_percent"] == 0 and report["optimal_route_hit_rate"] == 0


@pytest.mark.parametrize("value", [np.nan, np.inf], ids=["nan", "inf"])
def test_non_finite_optimization_produces_no_result(toy, value):
    with pytest.raises(NonFiniteEnergyError):
        tiny_run(toy, estimator=ConstantEstimator(value))


def test_budget_exhaustion_is_reported_not_hidden(toy):
    run = tiny_run(toy, optimizer=AdamConfig(maxiter=50), maxiter=10)
    report = run.report()
    assert report["termination"] == MAX_EVALUATIONS and report["success"] is False
    assert report["circuit_executions"] <= 10
    assert np.isfinite(report["final_energy"])


def test_simulator_errors_propagate(toy):
    with pytest.raises(RuntimeError, match="simulator crashed"):
        tiny_run(toy, estimator=FailingEstimator())
