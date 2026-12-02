"""QAOAOptimizationResult: best-run selection with non-finite energies, and the deprecated
restart_* fields. Results are built from OptimizerRun objects directly, plus one real
optimize() call whose objective returns NaN."""

from types import SimpleNamespace

import numpy as np
import pytest

from atsp.core import TOY_MATRIX_PATH, load_matrix
from atsp.qaoa.circuit import build_qaoa_circuit
from atsp.qaoa.optimizer import (
    CONVERGED,
    OTHER_TERMINATION,
    NonFiniteEnergyError,
    OptimizerRun,
    QAOAOptimizationResult,
    optimize,
)
from atsp.qaoa.qiskit_operator import build_cost_hamiltonian


def make_run(energy: float, tag: float) -> OptimizerRun:
    """A run whose params ([tag, tag]) identify it."""
    return OptimizerRun(
        initial_params=np.zeros(2),
        params=np.array([tag, tag]),
        initial_energy=100.0,
        energy=energy,
        nfev=3,
        success=bool(np.isfinite(energy)),
        status=0,
        message="test",
        termination=OTHER_TERMINATION,
    )


def make_result(energies):
    runs = [make_run(e, float(k)) for k, e in enumerate(energies)]
    return QAOAOptimizationResult(
        runs=runs, energy_history=[[100.0, e] for e in energies]
    )


@pytest.mark.parametrize(
    "energies, best",
    [
        ([np.nan, 5.0, 7.0], 1),
        ([5.0, np.nan], 0),
        ([np.inf, 5.0], 1),
        ([-np.inf, 5.0, 4.0], 2),  # -inf is not a valid "lowest" energy
        ([np.nan, np.inf, -np.inf, 3.0, 2.0, np.nan], 4),
        ([3.0, 2.0, 2.0], 1),  # ties keep the first
    ],
    ids=["nan", "nan-last", "pos-inf", "neg-inf", "mixed", "tie"],
)
def test_best_run_ignores_non_finite_energies(energies, best):
    result = make_result(energies)
    assert result.best_index == best
    assert result.best_run is result.runs[best]
    assert result.best_energy == energies[best]
    assert np.array_equal(
        result.best_params, [best, best]
    )  # run and energy stay paired
    assert np.isfinite(result.best_energy)


@pytest.mark.parametrize(
    "energies",
    [[np.nan], [np.inf, -np.inf], [np.nan, np.nan, np.inf]],
    ids=["nan", "infs", "mixed"],
)
def test_all_non_finite_raises(energies):
    result = make_result(energies)
    for attribute in ("best_index", "best_run", "best_params", "best_energy"):
        with pytest.raises(NonFiniteEnergyError, match="finite"):
            getattr(result, attribute)
    assert issubclass(NonFiniteEnergyError, ValueError)
    assert result.num_evaluations == 2 * len(energies)  # bookkeeping still works


def test_optimizer_runs_are_immutable():
    run = make_run(1.0, 0.0)
    with pytest.raises(AttributeError):
        run.energy = 0.0


class ConstantEstimator:
    """Stands in for a failing simulator: every expectation value is `value`."""

    def __init__(self, value: float):
        self.value = value

    def run(self, pubs, precision=None):
        result = [SimpleNamespace(data=SimpleNamespace(evs=self.value)) for _ in pubs]
        return SimpleNamespace(result=lambda: result)


@pytest.fixture(scope="module")
def toy_problem():
    op = build_cost_hamiltonian(load_matrix(TOY_MATRIX_PATH), 20)
    return build_qaoa_circuit(op, 1)[0], op


@pytest.mark.parametrize(
    "value", [np.nan, np.inf, -np.inf], ids=["nan", "pos-inf", "neg-inf"]
)
def test_non_finite_objective_is_recorded_but_never_selected(toy_problem, value):
    """scipy's COBYLA reports these as fun = 1e30 / -1.8e308; the run must keep the real value."""
    circuit, op = toy_problem
    estimator = ConstantEstimator(value)
    result = optimize(circuit, op, restarts=2, maxiter=5, seed=0, estimator=estimator)
    assert len(result.runs) == 2
    for run, history in zip(result.runs, result.energy_history, strict=True):
        np.testing.assert_equal(run.energy, value)  # not COBYLA's finite stand-in
        np.testing.assert_equal(run.initial_energy, value)
        assert run.termination != CONVERGED
        assert not np.isfinite(history).any()
    with pytest.raises(NonFiniteEnergyError):
        _ = result.best_params


def test_finite_run_energy_is_the_value_evaluated_at_the_returned_angles(toy_problem):
    circuit, op = toy_problem
    result = optimize(circuit, op, restarts=2, maxiter=20, seed=1)
    for run, history in zip(result.runs, result.energy_history, strict=True):
        assert run.energy in history  # taken from this run's own evaluations
        assert run.energy == min(history)  # COBYLA returns its best evaluated point
        assert run.nfev == len(history)  # no extra, unrecorded evaluation


def test_deprecated_restart_fields():
    result = make_result([3.0, np.nan, 1.0])
    with pytest.deprecated_call():
        energies = result.restart_energies
    assert energies[0] == 3.0 and np.isnan(energies[1]) and energies[2] == 1.0
    with pytest.deprecated_call():
        assert result.restart_evaluations == [2, 2, 2]
