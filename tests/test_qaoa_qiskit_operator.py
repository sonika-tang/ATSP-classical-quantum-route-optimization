"""Tests for atsp.qaoa.qiskit_operator: the toy Ising model as a Qiskit SparsePauliOp."""

import copy

import numpy as np
import pytest
from qiskit.quantum_info import SparsePauliOp

from atsp.core import TOY_MATRIX_PATH, all_tours, load_matrix, tour_cost
from atsp.qaoa.encoding import (
    TOY_NUM_CITIES,
    all_assignments,
    decode_assignment,
    encode_tour,
)
from atsp.qaoa.ising import IsingModel, calculate_ising_energy, qubo_to_ising
from atsp.qaoa.qiskit_operator import ising_to_sparse_pauli_op, z_label
from atsp.qaoa.qubo_builder import build_qubo, calculate_qubo_energy

TOL = 1e-9
N = 9


@pytest.fixture(scope="module")
def qubo():
    return build_qubo(load_matrix(TOY_MATRIX_PATH), penalty_weight=20)


@pytest.fixture(scope="module")
def ising(qubo) -> IsingModel:
    return qubo_to_ising(qubo)


@pytest.fixture(scope="module")
def op(ising) -> SparsePauliOp:
    return ising_to_sparse_pauli_op(ising)


@pytest.fixture(scope="module")
def diagonal(op) -> np.ndarray:
    """Diagonal of the dense 512 x 512 matrix (tests only; 9 qubits is small)."""
    return np.diag(op.to_matrix())


def basis_index(bits) -> int:
    """Qiskit computational-basis integer: qubit 0 is the least significant bit."""
    return sum(bit << qubit for qubit, bit in enumerate(bits))


def terms(op: SparsePauliOp) -> dict[str, complex]:
    return dict(zip(op.paulis.to_labels(), op.coeffs, strict=True))


# ---------------------------------------------------------------- A. basics


def test_returns_sparse_pauli_op(op):
    assert isinstance(op, SparsePauliOp)
    assert op.num_qubits == N


def test_term_counts(op):
    labels = op.paulis.to_labels()
    z_counts = [label.count("Z") for label in labels]
    assert len(labels) == 40
    assert len(set(labels)) == 40  # no duplicate terms
    assert z_counts.count(0) == 1  # identity
    assert z_counts.count(1) == 9  # single Z
    assert z_counts.count(2) == 30  # ZZ
    assert all(set(label) <= {"I", "Z"} for label in labels)  # diagonal operator


def test_identity_coefficient(op):
    assert terms(op)["I" * N] == pytest.approx(141.5, abs=TOL)


def test_coefficients_real(op):
    assert np.all(np.abs(op.coeffs.imag) == 0)


def test_coefficients_preserved(op, ising):
    t = terms(op)
    for i, h in ising.linear.items():
        assert t[z_label([i], N)].real == h
    for (i, j), coupling in ising.quadratic.items():
        assert t[z_label([i, j], N)].real == coupling


def test_does_not_mutate_ising(ising):
    before = copy.deepcopy(ising)
    ising_to_sparse_pauli_op(ising)
    assert ising == before


def test_zero_coefficients_are_omitted_but_identity_kept():
    model = IsingModel(3, offset=0.0, linear={0: 0.0, 1: 2.0, 2: 0.0}, quadratic={})
    model.quadratic = {(0, 1): 0.0, (0, 2): 1e-15}  # tiny but nonzero: kept
    t = terms(ising_to_sparse_pauli_op(model))
    assert t == {"III": 0, "IZI": 2, "ZIZ": 1e-15}


# ---------------------------------------------------------- B. Pauli labels


def test_z_label_examples():
    assert z_label([0], 3) == "IIZ"
    assert z_label([1], 3) == "IZI"
    assert z_label([2], 3) == "ZII"
    assert z_label([0, 1], 3) == "IZZ"
    assert z_label([], 3) == "III"


@pytest.mark.parametrize("qubits", [[3], [-1], [1, 1]])
def test_z_label_rejects_bad_qubits(qubits):
    with pytest.raises(ValueError):
        z_label(qubits, 3)


def test_variable_0_is_rightmost_and_8_is_leftmost(op):
    labels = op.paulis.to_labels()
    assert "IIIIIIIIZ" in labels  # variable 0 = x[B,1]
    assert "ZIIIIIIII" in labels  # variable 8 = x[D,3]
    assert terms(op)["IIIIIIIIZ"].real == pytest.approx(-23.25, abs=TOL)  # h_0
    assert terms(op)["ZIIIIIIII"].real == pytest.approx(-23.50, abs=TOL)  # h_8


def test_pair_0_4_has_z_exactly_on_qubits_0_and_4(op, ising):
    label = "IIIIZIIIZ"
    assert [q for q in range(N) if label[N - 1 - q] == "Z"] == [0, 4]
    assert terms(op)[label].real == pytest.approx(ising.quadratic[(0, 4)], abs=TOL)
    assert terms(op)[label].real == pytest.approx(0.75, abs=TOL)  # B -> C: 3 / 4


def test_pair_labels_not_reversed_or_shifted(op, ising):
    t = terms(op)
    for (i, j), coupling in ising.quadratic.items():
        label = z_label([i, j], N)
        assert [q for q in range(N) if label[N - 1 - q] == "Z"] == [i, j]
        assert t[label].real == coupling
    # (1, 3) = C->B (0.5) and its mirror (5, 7) = D->C (1.0) must not be confused.
    assert t["IIIIIZIZI"].real == pytest.approx(0.5, abs=TOL)  # qubits 1, 3
    assert t["IZIZIIIII"].real == pytest.approx(1.0, abs=TOL)  # qubits 5, 7


# ------------------------------------------------ C. full energy validation


def test_basis_index_convention():
    assert basis_index((1, 0, 0, 0, 0, 0, 0, 0, 0)) == 1  # qubit 0 = least significant
    assert basis_index((0, 0, 0, 0, 0, 0, 0, 0, 1)) == 256
    assert basis_index((1, 0, 0, 0, 1, 0, 0, 0, 1)) == 1 + 16 + 256


def test_operator_is_diagonal(op):
    matrix = op.to_matrix()
    assert np.allclose(matrix, np.diag(np.diag(matrix)), atol=TOL)


def test_all_512_diagonal_energies_match(diagonal, ising, qubo):
    assignments = all_assignments(TOY_NUM_CITIES)
    assert len(assignments) == 512 == len(diagonal)
    seen = set()
    for bits in assignments:
        k = basis_index(bits)
        seen.add(k)
        value = diagonal[k]
        assert abs(value.imag) <= TOL
        assert value.real == pytest.approx(calculate_ising_energy(bits, ising), abs=TOL)
        assert value.real == pytest.approx(calculate_qubo_energy(bits, qubo), abs=TOL)
    assert seen == set(range(512))  # every basis state checked exactly once


def test_valid_routes_have_classical_distances(diagonal):
    matrix = load_matrix(TOY_MATRIX_PATH)
    for tour in all_tours(4):
        energy = diagonal[basis_index(encode_tour(tour, TOY_NUM_CITIES))].real
        assert energy == pytest.approx(tour_cost(tour, matrix), abs=TOL)


def test_ground_state_is_optimal_route(diagonal):
    k = int(np.argmin(diagonal.real))
    bits = tuple((k >> q) & 1 for q in range(N))
    assert bits == (1, 0, 0, 0, 1, 0, 0, 0, 1)
    assert decode_assignment(bits) == (1, 2, 3)
    assert diagonal[k].real == pytest.approx(10, abs=TOL)


# ------------------------------------------------------- D. known route


def test_known_route(qubo, ising, diagonal):
    bits = (1, 0, 0, 0, 1, 0, 0, 0, 1)
    assert decode_assignment(bits) == (1, 2, 3)  # A -> B -> C -> D -> A
    assert calculate_qubo_energy(bits, qubo) == pytest.approx(10, abs=TOL)
    assert calculate_ising_energy(bits, ising) == pytest.approx(10, abs=TOL)
    assert diagonal[basis_index(bits)].real == pytest.approx(10, abs=TOL)


# ------------------------------------------------------- E. hermiticity


def test_hermitian(op):
    matrix = op.to_matrix()
    assert np.allclose(matrix, matrix.conj().T, atol=TOL)
    assert op.equiv(op.adjoint())
    assert np.allclose(np.linalg.eigvalsh(matrix).min(), 10, atol=TOL)
