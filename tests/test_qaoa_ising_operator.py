"""QUBO -> Ising -> SparsePauliOp: hand examples, the offset split, Pauli / bit order, random
QUBOs, and the 5-location ATSP Hamiltonian (all 65,536 basis states).

Independent references are used wherever possible: QUBO energies straight from the coefficients,
Qiskit's own Statevector.from_label / to_matrix for the bit order, and Brute Force for tours.
"""

import numpy as np
import pytest
from qiskit.quantum_info import SparsePauliOp, Statevector

from atsp.bruteforce import solve_brute_force
from atsp.core import PHNOM_PENH_MATRIX_PATH, all_tours, load_matrix, tour_cost
from atsp.qaoa.circuit import build_qaoa_circuit
from atsp.qaoa.encoding import encode_tour, variable_index
from atsp.qaoa.ising import IsingModel, calculate_ising_energy, qubo_to_ising
from atsp.qaoa.penalty import analyze_penalty
from atsp.qaoa.qiskit_operator import (
    CostHamiltonian,
    basis_index_to_bits,
    bits_to_basis_index,
    bits_to_bitstring,
    bitstring_to_bits,
    build_cost_hamiltonian,
    build_cost_hamiltonian_model,
    diagonal_energies,
    identity_offset,
    ising_to_sparse_pauli_op,
    operator_energy,
    without_identity,
)
from atsp.qaoa.qubo import QUBO
from atsp.qaoa.qubo_builder import calculate_qubo_energy
from atsp.qaoa.solver import decode_counts

TOL = 1e-9
N = 5  # locations
NUM_QUBITS = 16
OPTIMAL_TOUR = (2, 4, 3, 1)
OPTIMAL_KM = 44.085


def terms(op: SparsePauliOp) -> dict[str, float]:
    return {label: float(c.real) for label, c in zip(op.paulis.to_labels(), op.coeffs)}


def qubo_energies(qubo: QUBO, bits: np.ndarray) -> np.ndarray:
    """Q(x) for every row of a 0/1 array, directly from the QUBO coefficients."""
    energies = np.full(len(bits), qubo.constant)
    for i, a in qubo.linear.items():
        energies += a * bits[:, i]
    for (i, j), b in qubo.quadratic.items():
        energies += b * bits[:, i] * bits[:, j]
    return energies


def all_bit_rows(n: int) -> np.ndarray:
    """Row k = assignment of basis index k (column q = bit of qubit q)."""
    states = np.arange(2**n)
    return (states[:, None] >> np.arange(n)) & 1


@pytest.fixture(scope="module")
def real():
    return load_matrix(PHNOM_PENH_MATRIX_PATH)


@pytest.fixture(scope="module")
def model(real) -> CostHamiltonian:
    return build_cost_hamiltonian_model(
        real, analyze_penalty(real).suggested_penalty_weight
    )


# ------------------------------------------------- A. small hand-checkable QUBOs


def test_single_variable_by_hand():
    # Q = 3 - 4x  ->  x = (1 - Z)/2:  Q = 3 - 2 + 2Z = 1 + 2Z
    qubo = QUBO(1, constant=3.0, linear={0: -4.0})
    ising = qubo_to_ising(qubo)
    assert (ising.offset, ising.linear, ising.quadratic) == (1.0, {0: 2.0}, {})
    assert terms(ising_to_sparse_pauli_op(ising)) == {"I": 1.0, "Z": 2.0}
    assert calculate_ising_energy((0,), ising) == 3.0  # Z = +1
    assert calculate_ising_energy((1,), ising) == -1.0  # Z = -1


def test_negative_pair_by_hand():
    # Q = -8 x0 x1 = -8 (1 - Z0)(1 - Z1)/4 = -2 + 2 Z0 + 2 Z1 - 2 Z0 Z1
    qubo = QUBO(2)
    qubo.add_quadratic(0, 1, -8.0)
    ising = qubo_to_ising(qubo)
    assert ising.offset == -2.0
    assert ising.linear == {0: 2.0, 1: 2.0}
    assert ising.quadratic == {(0, 1): -2.0}
    assert terms(ising_to_sparse_pauli_op(ising)) == {
        "II": -2.0,
        "IZ": 2.0,  # Z on qubit 0 (rightmost)
        "ZI": 2.0,
        "ZZ": -2.0,
    }
    for bits, expected in [((0, 0), 0.0), ((1, 0), 0.0), ((0, 1), 0.0), ((1, 1), -8.0)]:
        assert calculate_ising_energy(bits, ising) == expected


def test_duplicate_and_reversed_pairs_are_combined_once():
    qubo = QUBO(3)
    qubo.add_quadratic(0, 2, 5.0)
    qubo.add_quadratic(2, 0, -2.0)  # same unordered pair: b_02 = 3
    qubo.add_quadratic(1, 1, 6.0)  # x1^2 = x1: linear
    qubo.add_linear(1, -1.0)  # a_1 = 6 - 1 = 5
    assert qubo.quadratic == {(0, 2): 3.0}
    ising = qubo_to_ising(qubo)
    assert ising.quadratic == {(0, 2): 0.75}  # b/4, stored once
    assert ising.linear == {0: -0.75, 1: -2.5, 2: -0.75}  # -a/2 - b/4 on BOTH ends
    assert ising.offset == pytest.approx(5 / 2 + 3 / 4)
    op = ising_to_sparse_pauli_op(ising)
    assert terms(op)["ZIZ"] == 0.75  # qubits 0 and 2
    assert len(op.paulis.to_labels()) == len(set(op.paulis.to_labels())) == 5


def test_coefficient_formulas_on_a_mixed_qubo():
    qubo = QUBO(4, constant=-1.5)
    for i, a in {0: 2.0, 1: -3.0, 3: 0.5}.items():
        qubo.add_linear(i, a)
    for (i, j), b in {(0, 1): 4.0, (1, 3): -6.0, (0, 3): 1.0, (2, 3): -2.0}.items():
        qubo.add_quadratic(i, j, b)
    ising = qubo_to_ising(qubo)
    a = {i: qubo.linear.get(i, 0.0) for i in range(4)}
    assert ising.offset == pytest.approx(
        qubo.constant + sum(a.values()) / 2 + sum(qubo.quadratic.values()) / 4
    )
    for i in range(4):
        pairs = sum(b for pair, b in qubo.quadratic.items() if i in pair)
        assert ising.linear[i] == pytest.approx(-a[i] / 2 - pairs / 4)
    assert ising.quadratic == {pair: b / 4 for pair, b in qubo.quadratic.items()}


def test_zero_terms_are_omitted_identity_always_kept():
    qubo = QUBO(3)
    qubo.add_quadratic(0, 1, 4.0)
    qubo.add_linear(0, 2.0)  # h_0 = -1 - 1 = -2
    qubo.add_linear(1, -2.0)  # h_1 = 1 - 1 = 0  -> no Z_1 term
    op = ising_to_sparse_pauli_op(qubo_to_ising(qubo))
    assert set(terms(op)) == {
        "III",
        "IIZ",
        "IZZ",
    }  # nothing on the unused qubit 2 either
    assert op.num_qubits == 3


def test_non_finite_qubo_is_rejected():
    for bad in (np.nan, np.inf):
        qubo = QUBO(2)
        qubo.add_quadratic(0, 1, bad)
        with pytest.raises(ValueError, match="non-finite"):
            qubo_to_ising(qubo)


# ---------------------------------------------------- B. offset split, applied once


@pytest.mark.parametrize("seed", range(5))
def test_qubo_energy_is_offset_plus_operator_part(seed):
    qubo = random_qubo(6, seed)
    ising = qubo_to_ising(qubo)
    op = ising_to_sparse_pauli_op(ising)
    bits = all_bit_rows(6)
    expected = qubo_energies(qubo, bits)
    part = diagonal_energies(without_identity(op))
    assert np.allclose(part + identity_offset(op), expected, atol=TOL)
    assert np.allclose(
        diagonal_energies(op), expected, atol=TOL
    )  # offset already inside
    for row in bits[::7]:
        x = tuple(int(v) for v in row)
        assert calculate_ising_energy(
            x, ising, include_offset=False
        ) + ising.offset == (pytest.approx(calculate_qubo_energy(x, qubo), abs=TOL))


def test_offset_is_not_applied_twice(model):
    # Uniform superposition: every Z term averages to 0, so <H_C> is exactly E0 (not 2 E0).
    plus = Statevector.from_label("+" * NUM_QUBITS)
    assert plus.expectation_value(model.operator).real == pytest.approx(model.offset)
    assert plus.expectation_value(
        model.operator_without_identity
    ).real == pytest.approx(0.0, abs=1e-9)
    # The QAOA circuit at gamma = beta = 0 prepares that state; energies stay physical.
    circuit, _ = build_qaoa_circuit(model.operator, 1)
    state = Statevector(circuit.assign_parameters(np.zeros(2)))
    assert state.expectation_value(model.operator).real == pytest.approx(model.offset)


def test_identity_term_is_only_a_global_phase_in_the_circuit(model):
    with_offset, scale = build_qaoa_circuit(model.operator, 1)
    without_offset, scale_without = build_qaoa_circuit(
        model.operator_without_identity, 1
    )
    assert scale == scale_without  # the scale ignores the identity term
    for params in ([0.4, 0.9], [1.3, -2.2]):
        a = Statevector(with_offset.assign_parameters(params))
        b = Statevector(without_offset.assign_parameters(params))
        assert abs(np.vdot(a.data, b.data)) == pytest.approx(1.0, abs=1e-9)
        assert a.expectation_value(model.operator).real == pytest.approx(
            b.expectation_value(model.operator_without_identity).real + model.offset
        )


def test_without_identity_keeps_every_other_term(model):
    rest = model.operator_without_identity
    assert len(rest) == len(model.operator) - 1
    assert identity_offset(rest) == 0.0
    full = terms(model.operator)
    assert terms(rest) == {k: v for k, v in full.items() if set(k) != {"I"}}


# ----------------------------------------------------- C. the 5-location instance


def test_real_model_shape_and_terms(model):
    assert model.num_qubits == NUM_QUBITS == model.ising.num_variables
    assert model.num_cities == N
    labels = model.operator.paulis.to_labels()
    assert len(labels) == len(set(labels)) == 101  # no duplicate terms to combine
    assert sum(label.count("Z") == 1 for label in labels) == 16
    assert sum(label.count("Z") == 2 for label in labels) == 84
    assert not model.operator.paulis.x.any()  # diagonal: I and Z only
    assert np.all(model.operator.coeffs.imag == 0)
    assert len(model.operator.simplify()) == 101


def test_real_model_matches_the_existing_pipeline(model, real):
    legacy = build_cost_hamiltonian(real, model.penalty_weight)
    assert legacy.paulis.to_labels() == model.operator.paulis.to_labels()
    assert np.array_equal(legacy.coeffs, model.operator.coeffs)  # bit for bit


def test_real_model_offset(model):
    q = model.qubo
    expected = q.constant + sum(q.linear.values()) / 2 + sum(q.quadratic.values()) / 4
    assert model.offset == model.ising.offset == pytest.approx(expected)
    assert model.offset == pytest.approx(712.2375)  # lambda = 36.764375
    # E0 is the mean of the diagonal: the Z / ZZ part is traceless.
    assert diagonal_energies(model.operator).mean() == pytest.approx(model.offset)


@pytest.mark.parametrize("tour", all_tours(N))
def test_all_24_tours_have_their_route_distance(model, real, tour):
    bits = encode_tour(tour, N)
    assert model.energy(bits) == pytest.approx(tour_cost(tour, real), abs=TOL)


def test_optimal_tour_and_brute_force(model, real):
    best_tour, best_cost, _ = solve_brute_force(real)
    assert best_tour == OPTIMAL_TOUR
    assert best_cost == pytest.approx(OPTIMAL_KM)
    energies = diagonal_energies(model.operator)
    ground = int(np.argmin(energies))
    assert ground == bits_to_basis_index(encode_tour(OPTIMAL_TOUR, N))
    assert energies[ground] == pytest.approx(OPTIMAL_KM, abs=TOL)


def test_qubit_variables_follow_the_encoding(model):
    mapping = model.qubit_variables()
    assert len(mapping) == NUM_QUBITS
    for qubit, city, position in mapping:
        assert variable_index(city, position, N) == qubit
    assert mapping[:4] == [(0, 1, 0), (1, 1, 1), (2, 1, 2), (3, 1, 3)]
    assert mapping[-1] == (15, 4, 3)


def test_scale_is_the_circuit_scale(model):
    _, scale = build_qaoa_circuit(model.operator, 1)
    assert model.scale == scale
    assert model.scale == pytest.approx(
        np.abs(model.operator_without_identity.coeffs).max()
    )


def test_model_rejects_inconsistent_parts(model):
    other = IsingModel(
        model.ising.num_variables,
        offset=model.offset + 1,
        linear=model.ising.linear,
        quadratic=model.ising.quadratic,
    )
    with pytest.raises(ValueError, match="offset"):
        CostHamiltonian(model.qubo, other, model.operator, N)


# ------------------------------------------- D. exhaustive: all 65,536 basis states


def test_all_65536_states_operator_equals_qubo(model):
    bits = all_bit_rows(NUM_QUBITS)
    qubo = qubo_energies(model.qubo, bits)
    operator = diagonal_energies(model.operator)
    spins = 1 - 2 * bits
    ising = model.ising.offset + spins @ np.array(
        [model.ising.linear[i] for i in range(NUM_QUBITS)]
    )
    for (i, j), coupling in model.ising.quadratic.items():
        ising += coupling * spins[:, i] * spins[:, j]
    assert np.abs(operator - qubo).max() < 1e-9
    assert np.abs(ising - qubo).max() < 1e-9


# ----------------------------------------------------------- E. random QUBOs


def random_qubo(n: int, seed: int) -> QUBO:
    """Dense random QUBO with negative and zero coefficients and repeated additions."""
    rng = np.random.default_rng(seed)
    qubo = QUBO(n, constant=float(rng.normal(0, 5)))
    for i in range(n):
        qubo.add_linear(i, float(rng.normal(0, 3)) if rng.random() > 0.2 else 0.0)
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() > 0.3:
                qubo.add_quadratic(i, j, float(rng.normal(0, 4)))
                qubo.add_quadratic(j, i, float(rng.normal(0, 1)))  # reversed duplicate
    return qubo


@pytest.mark.parametrize("n", [1, 2, 3, 5, 7])
@pytest.mark.parametrize("seed", range(4))
def test_random_qubos_match_on_every_state(n, seed):
    qubo = random_qubo(n, seed)
    op = ising_to_sparse_pauli_op(qubo_to_ising(qubo))
    expected = qubo_energies(qubo, all_bit_rows(n))
    assert np.allclose(diagonal_energies(op), expected, atol=TOL)
    # Qiskit's dense diagonal: an ordering check independent of diagonal_energies.
    assert np.allclose(np.diag(op.to_matrix()).real, expected, atol=TOL)


# ---------------------------------------------------------------- F. bit order


def test_known_tour_through_every_representation(model, real):
    bits = encode_tour(OPTIMAL_TOUR, N)  # S -> 2 -> 4 -> 3 -> 1 -> S
    assert [k for k, b in enumerate(bits) if b] == [3, 4, 10, 13]
    assert bits_to_basis_index(bits) == 2**3 + 2**4 + 2**10 + 2**13 == 9240
    bitstring = bits_to_bitstring(bits)
    assert bitstring == "0010010000011000"  # qubit 15 first, qubit 0 last
    assert bitstring == format(9240, "016b")
    assert bitstring_to_bits(bitstring) == bits
    assert basis_index_to_bits(9240, NUM_QUBITS) == bits
    # Qiskit reads the same label as the same state:
    qiskit_state = Statevector.from_label(bitstring)
    assert qiskit_state.expectation_value(model.operator).real == pytest.approx(
        OPTIMAL_KM
    )
    assert int(np.argmax(qiskit_state.probabilities())) == 9240
    # ... and the existing decoder turns the measured string back into the tour.
    [sample] = decode_counts({bitstring: 1}, real)
    assert sample.tour == OPTIMAL_TOUR
    assert sample.cost == pytest.approx(OPTIMAL_KM)


@pytest.mark.parametrize(
    "bitstring, expected",
    [("001", -1.0), ("010", 1.0), ("100", 1.0), ("000", 1.0)],
)
def test_single_z_on_qubit_0_reads_the_last_character(bitstring, expected):
    op = SparsePauliOp.from_list([("IIZ", 1.0)])  # Z on qubit 0
    assert operator_energy(op, bitstring_to_bits(bitstring)) == expected
    assert Statevector.from_label(bitstring).expectation_value(op).real == expected


def test_zz_sign_depends_on_both_qubits():
    op = SparsePauliOp.from_list([("ZIZ", 1.0)])  # qubits 0 and 2
    for bitstring, expected in [
        ("000", 1),
        ("001", -1),
        ("100", -1),
        ("101", 1),
        ("010", 1),
    ]:
        assert operator_energy(op, bitstring_to_bits(bitstring)) == expected
        assert Statevector.from_label(bitstring).expectation_value(op).real == expected


def test_reversed_bit_order_would_give_wrong_energies(model, real):
    # Reversing all 16 bits maps x[i, t] to x[5 - i, 3 - t]: another valid tour. It is the
    # same tour exactly when tour[3 - t] == 5 - tour[t] (8 of the 24); every other tour would
    # get the wrong energy, the optimum included.
    self_reflected = {
        tour
        for tour in all_tours(N)
        if all(tour[3 - t] == 5 - tour[t] for t in range(4))
    }
    unchanged = {
        tour
        for tour in all_tours(N)
        if model.energy(encode_tour(tour, N)[::-1])
        == pytest.approx(tour_cost(tour, real), abs=TOL)
    }
    assert len(self_reflected) == 8
    assert unchanged == self_reflected
    assert OPTIMAL_TOUR not in unchanged


def test_bit_helpers_reject_bad_input():
    with pytest.raises(ValueError):
        bitstring_to_bits("01x")
    with pytest.raises(ValueError):
        bitstring_to_bits("")
    with pytest.raises(ValueError):
        basis_index_to_bits(8, 3)
    with pytest.raises(ValueError):
        bits_to_basis_index((0, 2))
    with pytest.raises(ValueError, match="Expected 16"):
        operator_energy(SparsePauliOp("Z" * 16), (0,) * 15)
