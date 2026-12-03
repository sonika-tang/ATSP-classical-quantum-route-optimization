"""The shared optimizer interface (Phase 5.1): CostHamiltonian input, run_optimizer dispatch,
the stochastic-seed rule, ObjectiveEvaluator operator handling and the recorded counters.

The numerical behaviour of COBYLA, SPSA and Adam is covered by test_qaoa_optimizers.py; here
each check compares the refactored entry points with the bare-SparsePauliOp path they must
reproduce exactly. Toy instance (9 qubits) at the primary experimental depth p = 2, on the
deterministic Reference simulator.
"""

import numpy as np
import pytest

from atsp.core import TOY_MATRIX_PATH, load_matrix
from atsp.qaoa.circuit import build_qaoa_circuit, join_params
from atsp.qaoa.optimizer import (
    expected_energy,
    optimize,
    optimize_layerwise,
    stochastic_seed,
)
from atsp.qaoa.optimizers import (
    RUNNERS,
    AdamConfig,
    CobylaConfig,
    ObjectiveEvaluator,
    OptimizerName,
    Outcome,
    SpsaConfig,
    run_optimizer,
)
from atsp.qaoa.primitives import REFERENCE, make_estimator
from atsp.qaoa.qiskit_operator import build_cost_hamiltonian_model
from atsp.qaoa.solver import run_qaoa

P = 2  # primary experimental depth
CONFIGS = {
    "COBYLA": CobylaConfig(),
    "SPSA": SpsaConfig(maxiter=6, learning_rate=0.05),
    "ADAM": AdamConfig(maxiter=2),
}


@pytest.fixture(scope="module")
def toy():
    model = build_cost_hamiltonian_model(load_matrix(TOY_MATRIX_PATH), 20)
    circuit, _ = build_qaoa_circuit(model, P)
    return model, circuit


def run_fields(run) -> tuple:
    """Everything an OptimizerRun records except the wall-clock time."""
    return (
        run.initial_params.tolist(),
        run.params.tolist(),
        run.initial_energy,
        run.energy,
        run.nfev,
        run.iterations,
        run.gradient_evaluations,
        run.gradient_circuit_executions,
        run.circuit_executions,
        run.primitive_calls,
        run.termination,
        run.status,
        run.success,
        run.energy_source,
        run.optimizer_seed,
        run.config,
    )


# ------------------------------------------------------------ CostHamiltonian input


@pytest.mark.parametrize("name", list(CONFIGS))
def test_cost_hamiltonian_and_operator_give_identical_runs(toy, name):
    model, circuit = toy
    kwargs = {
        "restarts": 2,
        "maxiter": 600,
        "seed": 3,
        "simulator": REFERENCE,
        "optimizer": CONFIGS[name],
    }
    with_model = optimize(circuit, model, **kwargs)
    with_operator = optimize(circuit, model.operator, **kwargs)
    assert with_model.energy_history == with_operator.energy_history
    for a, b in zip(with_model.runs, with_operator.runs, strict=True):
        assert run_fields(a) == run_fields(b)


def test_layerwise_accepts_a_cost_hamiltonian(toy):
    model, _ = toy
    kwargs = {"restarts": 1, "maxiter": 12, "seed": 4, "simulator": REFERENCE}
    a = optimize_layerwise(model, P, **kwargs)
    b = optimize_layerwise(model.operator, P, **kwargs)
    for step_a, step_b in zip(a, b, strict=True):
        assert step_a.scale == step_b.scale == model.scale
        assert step_a.optimization.energy_history == step_b.optimization.energy_history


def test_expected_energy_uses_the_unscaled_operator_once(toy):
    model, circuit = toy
    estimator = make_estimator(REFERENCE)
    zeros = np.zeros(2 * P)
    # |+>^n: every Z term averages to 0, so <H_C> is exactly the offset E0 (not 2 E0, not E0/s).
    assert expected_energy(circuit, zeros, model, estimator) == pytest.approx(
        model.offset
    )
    x = join_params(circuit, [0.3, 0.7], [0.9, 0.2])
    assert expected_energy(circuit, x, model, estimator) == pytest.approx(
        expected_energy(circuit, x, model.operator, estimator), abs=1e-12
    )


def test_evaluator_stores_the_bare_unscaled_operator(toy):
    model, circuit = toy
    evaluator = ObjectiveEvaluator(circuit, model, make_estimator(REFERENCE), 10)
    assert evaluator.cost_op is model.operator
    assert evaluator.energy(np.zeros(2 * P)) == pytest.approx(model.offset)
    assert evaluator.circuit_executions == evaluator.objective_evaluations == 1
    with pytest.raises(TypeError):
        ObjectiveEvaluator(circuit, "H_C", make_estimator(REFERENCE), 10)


def test_run_qaoa_keeps_the_cost_hamiltonian():
    toy_matrix = load_matrix(TOY_MATRIX_PATH)
    run = run_qaoa(
        toy_matrix,
        20,
        reps=1,
        restarts=1,
        shots=64,
        seed=0,
        maxiter=8,
        simulator=REFERENCE,
    )
    assert run.hamiltonian is not None
    assert run.cost_op is run.hamiltonian.operator
    assert run.scale == run.hamiltonian.scale
    assert run.cost_op == build_cost_hamiltonian_model(toy_matrix, 20).operator


# ------------------------------------------------------------ one interface


def test_every_optimizer_is_registered_once():
    assert set(RUNNERS) == set(OptimizerName)
    assert {cfg.name for cfg in CONFIGS.values()} == set(OptimizerName)


@pytest.mark.parametrize("name", list(CONFIGS))
def test_run_optimizer_dispatches_through_the_evaluator(toy, name):
    model, circuit = toy
    evaluator = ObjectiveEvaluator(circuit, model, make_estimator(REFERENCE), 400)
    x0 = join_params(circuit, [0.4, 0.2], [1.1, 0.5])
    outcome = run_optimizer(CONFIGS[name], evaluator, x0, np.random.default_rng(0))
    assert isinstance(outcome, Outcome)
    assert np.asarray(outcome.params).shape == (2 * P,)
    assert evaluator.circuit_executions <= 400
    assert evaluator.objective_evaluations == len(evaluator.history) >= 1


def test_run_optimizer_rejects_an_unsupported_config(toy):
    model, circuit = toy
    evaluator = ObjectiveEvaluator(circuit, model, make_estimator(REFERENCE), 10)
    with pytest.raises(TypeError, match="CobylaConfig"):
        run_optimizer({"name": "COBYLA"}, evaluator, np.zeros(2 * P), None)


def test_outcome_records_only_how_the_run_ended():
    assert set(Outcome.__dataclass_fields__) == {
        "params",
        "success",
        "status",
        "message",
        "termination",
        "iterations",
    }


def test_gradient_estimate_counter_costs_no_execution(toy):
    model, circuit = toy
    evaluator = ObjectiveEvaluator(circuit, model, make_estimator(REFERENCE), 10)
    evaluator.record_gradient_estimate()
    assert evaluator.gradient_evaluations == 1
    assert evaluator.circuit_executions == 0 and evaluator.primitive_calls == 0


# ------------------------------------------------------------ seeds and starts


def test_only_spsa_is_stochastic():
    assert [name for name, cfg in CONFIGS.items() if cfg.stochastic] == ["SPSA"]


def test_stochastic_seed_rule():
    root = np.random.SeedSequence(11)
    assert stochastic_seed(CobylaConfig(), root) is None
    assert stochastic_seed(AdamConfig(), root) is None
    assert stochastic_seed(SpsaConfig(seed=42), root) == 42
    # Unchanged derivation: successive children of the run's root sequence.
    reference = np.random.SeedSequence(11)
    first = int(reference.spawn(1)[0].generate_state(1)[0])
    second = int(reference.spawn(1)[0].generate_state(1)[0])
    fresh = np.random.SeedSequence(11)
    assert stochastic_seed(SpsaConfig(), fresh) == first
    assert stochastic_seed(SpsaConfig(), fresh) == second
    assert first != second


def test_matched_starts_and_shared_budget_at_the_primary_depth(toy):
    model, circuit = toy
    budget = 300
    runs = {
        name: optimize(
            circuit,
            model,
            restarts=2,
            maxiter=budget,
            seed=7,
            simulator=REFERENCE,
            optimizer=cfg,
        )
        for name, cfg in CONFIGS.items()
    }
    starts = [run.initial_params.tolist() for run in runs["COBYLA"].runs]
    for result in runs.values():
        assert [run.initial_params.tolist() for run in result.runs] == starts
        for run, history in zip(result.runs, result.energy_history, strict=True):
            assert run.circuit_executions <= budget == run.budget
            assert run.objective_evaluations == run.nfev == len(history)
            assert run.circuit_executions == run.nfev + run.gradient_circuit_executions
            assert run.execution_time_s is not None and run.execution_time_s >= 0
        assert result.best_history == result.energy_history[result.best_index]
