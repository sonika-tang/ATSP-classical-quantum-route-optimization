"""Deprecated names from feature/qaoa-real-hamiltonian still work, warn, and resolve to the one
current implementation (no second copy of any logic). See docs/qaoa_api_migration.md."""

import importlib
import sys

import numpy as np
import pytest

from atsp.core import PHNOM_PENH_MATRIX_PATH, TOY_MATRIX_PATH, load_matrix
from atsp.qaoa import circuit, optimizer, qubo_builder, solver

TOY_231 = "010001100"  # tour (2, 3, 1) as Qiskit displays it


@pytest.fixture(scope="module")
def toy():
    return load_matrix(TOY_MATRIX_PATH)


def test_hamiltonian_module_is_a_deprecated_alias_of_qubo_builder():
    sys.modules.pop("atsp.qaoa.hamiltonian", None)
    with pytest.deprecated_call(match="qubo_builder"):
        hamiltonian = importlib.import_module("atsp.qaoa.hamiltonian")
    assert hamiltonian.build_qubo is qubo_builder.build_qubo
    assert hamiltonian.calculate_qubo_energy is qubo_builder.calculate_qubo_energy
    assert hamiltonian.TOY_PENALTY_WEIGHT == qubo_builder.TOY_PENALTY_WEIGHT == 20


@pytest.mark.parametrize(
    "old, module, new",
    [
        ("expected_energy", optimizer, "expected_energy"),
        ("classify_termination", optimizer, "classify_termination"),
        ("OptimizerRun", optimizer, "OptimizerRun"),
        ("CONVERGED", optimizer, "CONVERGED"),
        ("MAX_EVALUATIONS", optimizer, "MAX_EVALUATIONS"),
        ("OTHER_TERMINATION", optimizer, "OTHER_TERMINATION"),
        ("BETA_RANGE", optimizer, "BETA_RANGE"),
        ("GAMMA_RANGE", optimizer, "GAMMA_RANGE"),
        ("BASIS_GATES", circuit, "BASIS_GATES"),
        ("build_qaoa_ansatz", circuit, "build_qaoa_ansatz"),
        ("join_params", circuit, "join_params"),
        ("circuit_resources", circuit, "circuit_resources_with_gate_counts"),
        ("sample", solver, "sample_counts"),
    ],
)
def test_moved_solver_names_warn_and_resolve(old, module, new):
    with pytest.deprecated_call(match=new):
        value = getattr(solver, old)
    assert value is getattr(module, new)


def test_from_import_of_a_moved_name_works():
    with pytest.deprecated_call():
        from atsp.qaoa.solver import expected_energy
    assert expected_energy is optimizer.expected_energy


def test_names_still_defined_in_solver_need_no_shim():
    assert solver.build_qaoa_circuit is circuit.build_qaoa_circuit
    assert solver.optimize is optimizer.optimize
    assert solver.split_params is circuit.split_params


def test_unknown_solver_attribute_raises():
    with pytest.raises(AttributeError, match="no_such_name"):
        _ = solver.no_such_name


def test_legacy_decode_counts_signature(toy):
    with pytest.deprecated_call(match="decode_counts"):
        [old] = solver.decode_counts({TOY_231: 3}, 4, toy)
    [new] = solver.decode_counts({TOY_231: 3}, toy)
    assert old == new
    assert (new.tour, new.cost) == ((2, 3, 1), 15)


def test_legacy_decode_counts_rejects_a_mismatched_matrix(toy):
    """The check the old n_cities argument provided is kept for old-style calls."""
    real = load_matrix(PHNOM_PENH_MATRIX_PATH)
    with pytest.deprecated_call(), pytest.raises(ValueError, match="n_cities"):
        solver.decode_counts({TOY_231: 1}, 5, toy)
    with pytest.deprecated_call(), pytest.raises(ValueError, match="n_cities"):
        solver.decode_counts({"0" * 16: 1}, 4, real)
    with pytest.raises(TypeError):
        solver.decode_counts({TOY_231: 1}, 4)
    # New-style calls still reject strings of the wrong length for the matrix.
    with pytest.raises(ValueError, match="characters"):
        solver.decode_counts({TOY_231: 1}, real)


def test_decoded_samples_are_immutable(toy):
    [s] = solver.decode_counts({TOY_231: 1}, toy)
    with pytest.raises(AttributeError):
        s.cost = 0.0
    assert np.isclose(s.cost, 15)
