"""The three QAOA optimizers (COBYLA, SPSA, Adam) (optimizers.py) through optimizer.optimize: shared objective,
budget accounting, termination reporting, reproducibility, validation and failure handling.
Small budgets on the 9-qubit toy, plus 16-qubit smoke tests."""

from types import SimpleNamespace

import numpy as np
import pytest
from qiskit.quantum_info import SparsePauliOp, Statevector

from atsp.core import PHNOM_PENH_MATRIX_PATH, TOY_MATRIX_PATH, load_matrix
from atsp.qaoa.circuit import build_qaoa_circuit
from atsp.qaoa.gradients import FINITE_DIFFERENCE, gate_parameter_map
from atsp.qaoa.optimizer import (
    CONVERGED,
    MAX_EVALUATIONS,
    MAX_ITERATIONS,
    OTHER_TERMINATION,
    NonFiniteEnergyError,
    optimize,
)
from atsp.qaoa.optimizers import (
    AdamConfig,
    CobylaConfig,
    OptimizerName,
    SpsaConfig,
    make_optimizer_config,
)
from atsp.qaoa.qiskit_operator import build_cost_hamiltonian
from atsp.qaoa.solver import run_qaoa

ALL = {
    "COBYLA": CobylaConfig(),
    "SPSA": SpsaConfig(maxiter=10, learning_rate=0.05),
    "ADAM": AdamConfig(maxiter=2),
}


@pytest.fixture(scope="module")
def toy():
    op = build_cost_hamiltonian(load_matrix(TOY_MATRIX_PATH), 20)
    circuit, _ = build_qaoa_circuit(op, 1)
    return op, circuit


def exact(circuit, op, x):
    return Statevector(circuit.assign_parameters(x)).expectation_value(op).real


@pytest.mark.parametrize("name", list(ALL))
def test_every_optimizer_runs_on_the_toy(toy, name):
    op, circuit = toy
    budget = 400
    result = optimize(
        circuit, op, restarts=1, maxiter=budget, seed=5, optimizer=ALL[name]
    )
    run = result.best_run
    history = result.energy_history[0]
    assert run.optimizer == name and run.config["name"] == name
    # counters are consistent and the budget is never exceeded
    assert run.nfev == len(history)
    assert (
        run.circuit_executions == run.nfev + run.gradient_circuit_executions <= budget
    )
    assert run.budget == budget and run.primitive_calls >= 1
    # the reported energy is the SHARED objective at the returned point (independent check)
    assert run.energy == pytest.approx(exact(circuit, op, run.params), abs=1e-8)
    assert run.initial_energy == pytest.approx(
        exact(circuit, op, run.initial_params), abs=1e-8
    )
    assert np.isfinite(run.energy) and run.energy < run.initial_energy
    assert run.termination in (
        CONVERGED,
        MAX_EVALUATIONS,
        MAX_ITERATIONS,
        OTHER_TERMINATION,
    )
    assert run.execution_time_s > 0


def test_all_optimizers_start_from_the_same_point(toy):
    op, circuit = toy
    starts = {
        name: optimize(circuit, op, restarts=2, maxiter=30, seed=9, optimizer=cfg).runs
        for name, cfg in ALL.items()
    }
    reference = [run.initial_params for run in starts["COBYLA"]]
    for runs in starts.values():
        for run, start in zip(runs, reference, strict=True):
            assert np.array_equal(run.initial_params, start)


def test_explicit_initial_point_reaches_every_optimizer(toy):
    op, circuit = toy
    for cfg in ALL.values():
        run = optimize(
            circuit,
            op,
            restarts=1,
            maxiter=30,
            seed=0,
            optimizer=cfg,
            initial_betas=[0.4],
            initial_gammas=[1.1],
        ).runs[0]
        assert run.initial_params.tolist() == [0.4, 1.1]


def test_default_is_the_original_cobyla(toy):
    op, circuit = toy
    default = optimize(circuit, op, restarts=2, maxiter=25, seed=1)
    explicit = optimize(
        circuit, op, restarts=2, maxiter=25, seed=1, optimizer=CobylaConfig()
    )
    assert default.energy_history == explicit.energy_history
    assert default.best_run.optimizer == "COBYLA"
    assert default.best_run.energy_source == "recorded"


@pytest.mark.parametrize("name", ["SPSA", "ADAM"])
def test_budget_stops_every_optimizer(toy, name):
    op, circuit = toy
    cfg = {
        "SPSA": SpsaConfig(maxiter=1000, learning_rate=0.05),
        "ADAM": AdamConfig(maxiter=1000),
    }[name]
    budget = 150 if name == "ADAM" else 25  # one Adam step costs 2 * 48 + 1 executions
    run = optimize(
        circuit, op, restarts=1, maxiter=budget, seed=2, optimizer=cfg
    ).best_run
    assert run.termination == MAX_EVALUATIONS and not run.success
    assert run.circuit_executions <= budget
    assert "budget" in run.message  # stopped by the shared evaluator's budget guard
    assert np.isfinite(run.energy)
    # a step interrupted by the budget is not counted as an iteration
    assert run.iterations == run.gradient_evaluations >= 1


def test_spsa_counts_two_evaluations_per_step(toy):
    op, circuit = toy
    run = optimize(
        circuit,
        op,
        restarts=1,
        maxiter=500,
        seed=4,
        optimizer=SpsaConfig(maxiter=7, learning_rate=0.05),
    ).best_run
    assert run.nfev == 1 + 2 * 7  # baseline + one +- pair per step
    assert run.gradient_evaluations == 7 and run.gradient_circuit_executions == 0
    assert run.termination == MAX_ITERATIONS and "no convergence test" in run.message
    assert run.energy_source == "verified"  # SPSA never evaluates its own iterate


def test_spsa_calibration_and_blocking_counts(toy):
    op, circuit = toy
    calibrated = optimize(
        circuit, op, restarts=1, maxiter=500, seed=4, optimizer=SpsaConfig(maxiter=5)
    ).best_run
    assert calibrated.nfev == 1 + 2 * SpsaConfig.CALIBRATION_STEPS + 2 * 5
    blocking = optimize(
        circuit,
        op,
        restarts=1,
        maxiter=500,
        seed=4,
        optimizer=SpsaConfig(maxiter=5, learning_rate=0.05, blocking=True),
    ).best_run
    assert blocking.nfev == 1 + 3 * 5
    # blocking never accepts an increase
    assert blocking.energy <= blocking.initial_energy


def test_spsa_is_reproducible_and_records_its_seed(toy):
    op, circuit = toy
    cfg = SpsaConfig(maxiter=8, learning_rate=0.05)
    a = optimize(circuit, op, restarts=1, maxiter=100, seed=11, optimizer=cfg)
    b = optimize(circuit, op, restarts=1, maxiter=100, seed=11, optimizer=cfg)
    assert a.energy_history == b.energy_history
    seed = a.best_run.optimizer_seed
    assert isinstance(seed, int)
    # the recorded derived seed reproduces the run when given explicitly
    c = optimize(
        circuit,
        op,
        restarts=1,
        maxiter=100,
        seed=11,
        optimizer=SpsaConfig(maxiter=8, learning_rate=0.05, seed=seed),
    )
    assert c.energy_history == a.energy_history
    d = optimize(circuit, op, restarts=1, maxiter=100, seed=12, optimizer=cfg)
    assert d.energy_history != a.energy_history


def test_adam_counts_exact_gradients(toy):
    op, circuit = toy
    gates = gate_parameter_map(circuit).num_gates  # 48 on the toy at p = 1
    run = optimize(
        circuit, op, restarts=1, maxiter=10_000, seed=6, optimizer=AdamConfig(maxiter=3)
    ).best_run
    assert run.gradient_evaluations == 3
    assert run.gradient_circuit_executions == 3 * 2 * gates
    assert run.nfev == 1 + 3  # loss at the start and after each step
    assert run.circuit_executions == 4 + 6 * gates
    assert run.termination == MAX_ITERATIONS and run.energy_source == "recorded"


def test_adam_learning_rate_controls_the_step(toy):
    op, circuit = toy
    small = optimize(
        circuit,
        op,
        restarts=1,
        maxiter=10_000,
        seed=6,
        optimizer=AdamConfig(maxiter=1, learning_rate=1e-3),
    ).best_run
    large = optimize(
        circuit,
        op,
        restarts=1,
        maxiter=10_000,
        seed=6,
        optimizer=AdamConfig(maxiter=1, learning_rate=1e-1),
    ).best_run
    # Adam's first step moves every angle by ~learning_rate (bias-corrected m / sqrt(v) = sign(g))
    assert np.abs(small.params - small.initial_params) == pytest.approx(1e-3, rel=1e-3)
    assert np.abs(large.params - large.initial_params) == pytest.approx(1e-1, rel=1e-3)


def test_adam_descends_on_the_toy(toy):
    """From this start the energy sits on a plateau near the uniform value (141.5); with
    learning rate 0.2 Adam leaves it within 40 exact-gradient steps (deterministic)."""
    op, circuit = toy
    result = optimize(
        circuit,
        op,
        restarts=1,
        maxiter=10_000,
        seed=6,
        optimizer=AdamConfig(maxiter=40, learning_rate=0.2),
    )
    run = result.best_run
    assert run.energy < run.initial_energy - 50
    # no wild divergence at the end
    assert min(result.energy_history[0]) <= run.energy + 5


def test_adam_finite_difference_variant(toy):
    op, circuit = toy
    run = optimize(
        circuit,
        op,
        restarts=1,
        maxiter=10_000,
        seed=6,
        optimizer=AdamConfig(maxiter=3, gradient=FINITE_DIFFERENCE),
    ).best_run
    assert run.gradient_circuit_executions == 0
    assert run.nfev == 1 + 3 * (1 + 2 * circuit.num_parameters)
    exact_run = optimize(
        circuit, op, restarts=1, maxiter=10_000, seed=6, optimizer=AdamConfig(maxiter=3)
    ).best_run
    # same steps, tiny FD error
    assert np.allclose(run.params, exact_run.params, atol=1e-5)


class ConstantEstimator:
    """A failing simulator: every expectation value is `value`."""

    def __init__(self, value):
        self.value = value

    def run(self, pubs, precision=None):
        out = []
        for circuit, _, values in pubs:
            shape = np.asarray(values).shape[:-1] if np.ndim(values) > 1 else ()
            out.append(
                SimpleNamespace(data=SimpleNamespace(evs=np.full(shape, self.value)))
            )
        return SimpleNamespace(result=lambda: out)


@pytest.mark.parametrize("name", list(ALL))
@pytest.mark.parametrize("value", [np.nan, np.inf], ids=["nan", "inf"])
def test_non_finite_objective_is_never_selected(toy, name, value):
    op, circuit = toy
    result = optimize(
        circuit,
        op,
        restarts=1,
        maxiter=200,
        seed=0,
        estimator=ConstantEstimator(value),
        optimizer=ALL[name],
    )
    run = result.runs[0]
    assert not np.isfinite(run.energy) or run.termination == OTHER_TERMINATION
    assert run.termination != CONVERGED
    with pytest.raises(NonFiniteEnergyError):
        _ = result.best_params


def test_adam_rejects_a_non_finite_gradient(toy):
    op, circuit = toy
    run = optimize(
        circuit,
        op,
        restarts=1,
        maxiter=10_000,
        seed=0,
        estimator=ConstantEstimator(np.nan),
        optimizer=AdamConfig(maxiter=5),
    ).runs[0]
    assert run.termination == OTHER_TERMINATION and "Non-finite gradient" in run.message
    # the rejected gradient was computed (and paid for) but never used for a step
    assert run.gradient_evaluations == 1 and run.gradient_circuit_executions == 2 * 48
    assert np.array_equal(run.params, run.initial_params)
    assert run.iterations == 0  # the rejected step was never applied


class FailingEstimator(ConstantEstimator):
    """Gives a finite first energy, then fails the way a programming error would."""

    def __init__(self):
        super().__init__(1.0)
        self.calls = 0

    def run(self, pubs, precision=None):
        self.calls += 1
        if self.calls > 1:
            raise ValueError("estimator shape mismatch")
        return super().run(pubs, precision)


def test_adam_does_not_report_other_errors_as_a_non_finite_gradient(toy):
    """Only NonFiniteGradientError is a normal Adam stop; any other ValueError propagates."""
    op, circuit = toy
    with pytest.raises(ValueError, match="estimator shape mismatch"):
        optimize(
            circuit,
            op,
            restarts=1,
            maxiter=10_000,
            seed=0,
            estimator=FailingEstimator(),
            optimizer=AdamConfig(maxiter=5),
        )


@pytest.mark.parametrize(
    "name, options, fragment",
    [
        ("GRADIENT_DESCENT", {}, "Unknown optimizer"),
        ("ADAM", {"learning_rate": 0}, "learning_rate"),
        ("ADAM", {"learning_rate": float("nan")}, "finite"),
        ("ADAM", {"beta1": 1.0}, "beta1"),
        ("ADAM", {"gradient": "backprop"}, "gradient"),
        ("SPSA", {"perturbation": -1}, "perturbation"),
        ("SPSA", {"maxiter": 0}, "maxiter"),
        ("NELDER_MEAD", {}, "Unknown optimizer"),  # retired: not a supported optimizer
        ("POWELL", {}, "Unknown optimizer"),  # retired: not a supported optimizer
        ("SPSA", {"perturbation": float("inf")}, "finite"),
        ("COBYLA", {"learning_rate": 0.1}, "Unsupported option"),
        ("COBYLA", {"rhobeg": 0}, "rhobeg"),
    ],
)
def test_invalid_configurations_are_rejected(name, options, fragment):
    with pytest.raises(ValueError, match=fragment):
        make_optimizer_config(name, **options)


def test_config_round_trip():
    assert {str(name) for name in OptimizerName} == {"COBYLA", "SPSA", "ADAM"}
    for name in OptimizerName:
        cfg = make_optimizer_config(name)
        data = cfg.to_dict()
        assert data["name"] == name
        assert make_optimizer_config(**data) == cfg


def test_run_qaoa_reports_the_optimizer_and_keeps_simulator_metadata():
    toy = load_matrix(TOY_MATRIX_PATH)
    run = run_qaoa(
        toy,
        20,
        reps=1,
        restarts=1,
        shots=128,
        seed=0,
        maxiter=60,
        simulator="reference",
        optimizer=SpsaConfig(maxiter=5, learning_rate=0.05),
    )
    report = run.report()
    assert report["optimizer"] == "SPSA" and report["optimizer_config"]["maxiter"] == 5
    assert report["gradient_evaluations"] == 5 and report["evaluation_budget"] == 60
    assert run.simulator["simulator"] == "reference"
    assert run.simulator["estimator"] == "qiskit.primitives.StatevectorEstimator"


@pytest.fixture(scope="module")
def real():
    op = build_cost_hamiltonian(load_matrix(PHNOM_PENH_MATRIX_PATH), 36.764375)
    circuit, _ = build_qaoa_circuit(op, 1)
    return op, circuit


@pytest.fixture
def no_dense_matrix(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("A dense 2^16 x 2^16 matrix was requested.")

    monkeypatch.setattr(SparsePauliOp, "to_matrix", forbidden)
    monkeypatch.setattr(SparsePauliOp, "to_operator", forbidden)


@pytest.mark.parametrize(
    "cfg, budget",
    [
        (CobylaConfig(), 8),
        (SpsaConfig(maxiter=3, learning_rate=0.05), 8),
        (
            AdamConfig(maxiter=1),
            2 * 116 + 2,
        ),  # one exact gradient on 16 qubits = 232 circuits
    ],
    ids=lambda v: v.name if hasattr(v, "name") else str(v),
)
def test_real_16_qubit_smoke(real, no_dense_matrix, cfg, budget):
    op, circuit = real
    run = optimize(
        circuit, op, restarts=1, maxiter=budget, seed=0, optimizer=cfg
    ).best_run
    assert run.optimizer == cfg.name
    assert circuit.num_qubits == 16
    assert run.circuit_executions <= budget
    assert np.isfinite(run.energy) and run.params.shape == (2,)
