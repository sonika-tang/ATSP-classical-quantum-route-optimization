"""Tests for the five-location (16-variable) cost Hamiltonian of data/phnom_penh_matrix.csv.

All 2^16 = 65,536 assignments are evaluated once (module fixtures below) with the production
functions. The SparsePauliOp is checked WITHOUT a dense matrix: its diagonal is recomputed
from the Pauli labels.
"""

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from qiskit.quantum_info import SparsePauliOp

from atsp.bruteforce import solve_brute_force
from atsp.core import (
    PHNOM_PENH_MATRIX_PATH,
    TOY_MATRIX_PATH,
    all_tours,
    check_matrix,
    load_matrix,
    tour_cost,
)
from atsp.qaoa.constraints import (
    calculate_city_penalty,
    calculate_position_penalty,
    city_penalty_qubo,
    position_penalty_qubo,
)
from atsp.qaoa.encoding import (
    all_assignments,
    decode_assignment,
    encode_tour,
    is_valid_assignment,
    num_variables,
    variable_city_position,
    variable_index,
)
from atsp.qaoa.ising import calculate_ising_energy, qubo_to_ising
from atsp.qaoa.objective import calculate_route_cost, route_cost_qubo
from atsp.qaoa.penalty import analyze_penalty
from atsp.qaoa.qiskit_operator import ising_to_sparse_pauli_op
from atsp.qaoa.qubo_builder import build_qubo, calculate_qubo_energy

N = 5  # locations
M = 4  # non-start cities = positions
NUM_VARS = 16
NUM_ASSIGNMENTS = 65_536
TOL = 1e-9

LOCATIONS = [
    "CADT - Innovation Center",
    "AEON Mall Sen Sok City",
    "Chip Mong 271 Mega Mall",
    "National Olympic Stadium",
    "Toul Tompong Market",
]
BEST_TOUR = (2, 4, 3, 1)  # 0 -> 2 -> 4 -> 3 -> 1 -> 0
BEST_COST = 44.085


@pytest.fixture(scope="module")
def real() -> np.ndarray:
    return load_matrix(PHNOM_PENH_MATRIX_PATH)


@pytest.fixture(scope="module")
def analysis(real):
    return analyze_penalty(real)


@pytest.fixture(scope="module")
def qubo(real, analysis):
    return build_qubo(real, penalty_weight=analysis.suggested_penalty_weight)


@pytest.fixture(scope="module")
def ising(qubo):
    return qubo_to_ising(qubo)


@pytest.fixture(scope="module")
def op(ising) -> SparsePauliOp:
    return ising_to_sparse_pauli_op(ising)


@pytest.fixture(scope="module")
def table(real, qubo, ising):
    """Every assignment with its validity, penalty, route cost, QUBO and Ising energy."""
    assignments = all_assignments(N)
    return SimpleNamespace(
        assignments=assignments,
        bits=np.array(assignments),  # shape (65536, 16); column k = variable k
        valid=np.array([is_valid_assignment(x, N) for x in assignments]),
        penalty=np.array(
            [
                calculate_position_penalty(x, N) + calculate_city_penalty(x, N)
                for x in assignments
            ]
        ),
        cost=np.array([calculate_route_cost(x, real) for x in assignments]),
        qubo=np.array([calculate_qubo_energy(x, qubo) for x in assignments]),
        ising=np.array([calculate_ising_energy(x, ising) for x in assignments]),
    )


def diagonal_energies(op: SparsePauliOp, bits: np.ndarray) -> np.ndarray:
    """Diagonal of op from its Pauli labels alone; bits[:, q] is the bit of qubit q."""
    energies = np.zeros(len(bits))
    for label, coeff in op.to_list():
        assert set(label) <= {"I", "Z"}
        term = np.full(len(bits), coeff.real)
        for qubit, pauli in enumerate(reversed(label)):  # rightmost = qubit 0
            if pauli == "Z":
                term *= 1 - 2 * bits[:, qubit]
        energies += term
    return energies


@pytest.fixture(scope="module")
def pauli_energies(op, table) -> np.ndarray:
    return diagonal_energies(op, table.bits)


# ------------------------------------------------------------------- matrix


def test_matrix_shape_labels_and_checks(real):
    frame = pd.read_csv(PHNOM_PENH_MATRIX_PATH, index_col=0)
    assert list(frame.index) == list(frame.columns) == LOCATIONS
    assert real.shape == (N, N)
    check_matrix(real)
    assert (real >= 0).all()


def test_directed_distances_preserved(real):
    # Rows are origins, columns are destinations.
    assert real[0][2] == 17.362
    assert real[2][0] == 18.17
    assert real[2][4] == 4.071
    assert real[4][2] == 3.835
    off_diagonal = ~np.eye(N, dtype=bool)
    assert (real != real.T)[off_diagonal].all()


# ------------------------------------------------------------------ encoding


def test_sixteen_variables_city_major():
    assert num_variables(N) == NUM_VARS
    expected = 0
    for city in range(1, N):
        for position in range(M):
            assert variable_index(city, position, N) == expected
            assert variable_city_position(expected, N) == (city, position)
            expected += 1
    assert expected == NUM_VARS


@pytest.mark.parametrize("city, position", [(0, 0), (5, 0), (1, -1), (1, 4)])
def test_variable_index_out_of_range(city, position):
    with pytest.raises(ValueError):
        variable_index(city, position, N)


def test_all_24_tours_round_trip():
    tours = all_tours(N)
    assignments = {encode_tour(tour, N) for tour in tours}
    assert len(tours) == len(assignments) == 24
    for tour in tours:
        bits = encode_tour(tour, N)
        assert len(bits) == NUM_VARS and sum(bits) == M
        assert is_valid_assignment(bits, N)
        assert decode_assignment(bits, N) == tour


def make_bits(*ones: tuple[int, int]) -> tuple[int, ...]:
    """Assignment with the given (city, position) variables set to 1."""
    bits = [0] * NUM_VARS
    for city, position in ones:
        bits[variable_index(city, position, N)] = 1
    return tuple(bits)


@pytest.mark.parametrize(
    "bits",
    [
        make_bits(),
        (1,) * NUM_VARS,
        make_bits((1, 0), (2, 1), (3, 2)),  # city 4 and position 4 missing
        make_bits((1, 0), (1, 1), (2, 2), (3, 3)),  # city 1 twice, city 4 missing
        make_bits((1, 0), (2, 0), (3, 1), (4, 2)),  # two cities at position 1
        make_bits((1, 0), (2, 1), (3, 2), (4, 3), (4, 0)),  # valid tour + one extra bit
    ],
    ids=["empty", "full", "missing", "duplicate-city", "shared-position", "extra"],
)
def test_invalid_assignments_rejected(bits):
    assert not is_valid_assignment(bits, N)
    assert calculate_position_penalty(bits, N) + calculate_city_penalty(bits, N) > 0
    with pytest.raises(ValueError):
        decode_assignment(bits, N)


@pytest.mark.parametrize(
    "bits, error",
    [
        ("1000010000100001", TypeError),
        ((0,) * 9, ValueError),
        ((0,) * 17, ValueError),
        ((2,) + (0,) * 15, ValueError),
        ((1.0,) + (0,) * 15, TypeError),
    ],
    ids=["string", "too-short", "too-long", "not-binary", "float"],
)
def test_malformed_assignments_rejected(bits, error):
    with pytest.raises(error):
        decode_assignment(bits, N)


# ------------------------------------------------------- objective and penalty


def test_route_cost_coefficients(real):
    """Coefficients written out from the formula, independently of route_cost_qubo."""
    linear = {}
    quadratic = {}
    for i in range(1, N):
        linear[4 * (i - 1)] = real[0][i]  # first edge
        linear[4 * (i - 1) + 3] = real[i][0]  # last edge
        for j in range(1, N):
            for t in range(M - 1):
                if i != j:
                    a, b = 4 * (i - 1) + t, 4 * (j - 1) + t + 1
                    quadratic[(min(a, b), max(a, b))] = real[i][j]
    assert len(linear) == 8 and len(quadratic) == 36

    cost = route_cost_qubo(real)
    assert cost.num_variables == NUM_VARS
    assert cost.constant == 0
    assert cost.linear == linear
    assert cost.quadratic == quadratic


def test_penalty_expansion():
    """8 one-hot groups: constant 8, linear -2 each, 24 + 24 pairs with +2."""
    position, city = position_penalty_qubo(N), city_penalty_qubo(N)
    assert position.constant == city.constant == M
    for part in (position, city):
        assert part.linear == {k: -1 for k in range(NUM_VARS)}
        assert len(part.quadratic) == 24
        assert set(part.quadratic.values()) == {2}

    for a, b in position.quadratic:
        assert a % 4 == b % 4  # same position
    for a, b in city.quadratic:
        assert a // 4 == b // 4  # same city
    assert not set(position.quadratic) & set(city.quadratic)


def test_full_qubo_coefficients(real, analysis, qubo):
    lam = analysis.suggested_penalty_weight
    cost = route_cost_qubo(real)
    assert qubo.num_variables == NUM_VARS
    assert qubo.penalty_weight == lam
    assert qubo.constant == pytest.approx(8 * lam)
    assert len(qubo.linear) == NUM_VARS
    assert len(qubo.quadratic) == 84  # 48 constraint pairs + 36 transitions
    for k, value in qubo.linear.items():
        assert value == pytest.approx(cost.linear.get(k, 0.0) - 2 * lam)
    for pair, value in qubo.quadratic.items():
        expected = cost.quadratic[pair] if pair in cost.quadratic else 2 * lam
        assert value == pytest.approx(expected)


def test_penalty_analysis(analysis, real):
    costs = [tour_cost(tour, real) for tour in all_tours(N)]
    assert analysis.num_variables == NUM_VARS
    assert (analysis.num_valid, analysis.num_invalid) == (24, 65_512)
    assert analysis.min_valid_cost == min(costs) == pytest.approx(BEST_COST)
    assert analysis.max_valid_cost == max(costs) == pytest.approx(58.823)
    assert analysis.min_invalid_penalty == 2
    assert analysis.penalty_weight_bound == pytest.approx(29.4115)
    assert analysis.suggested_penalty_weight == pytest.approx(36.764375)
    assert (
        analysis.suggested_penalty_weight * analysis.min_invalid_penalty
        > analysis.max_valid_cost
    )


def test_penalty_analysis_rejects_bad_input(real):
    negative = real.copy()
    negative[1][2] = -1
    with pytest.raises(ValueError, match="non-negative"):
        analyze_penalty(negative)
    with pytest.raises(ValueError, match="margin"):
        analyze_penalty(real, margin=1.0)
    with pytest.raises(ValueError, match="too many"):
        analyze_penalty(np.ones((6, 6)) - np.eye(6))


def test_exact_penalty_thresholds(table):
    """The sufficient bound 29.41 is conservative; the exact thresholds are lower."""
    invalid = ~table.valid
    cost, penalty = table.cost[invalid], table.penalty[invalid]
    optimum_safe = ((table.cost[table.valid].min() - cost) / penalty).max()
    all_separated = ((table.cost[table.valid].max() - cost) / penalty).max()
    assert optimum_safe == pytest.approx(12.1525)
    assert all_separated == pytest.approx(19.5215)


def test_penalty_weight_must_be_explicit(real):
    with pytest.raises(ValueError, match="explicitly"):
        build_qubo(real)
    assert build_qubo(load_matrix(TOY_MATRIX_PATH)).penalty_weight == 20  # unchanged


# ------------------------------------------------------- exhaustive QUBO checks


def test_assignment_counts(table):
    assert len(table.assignments) == len(set(table.assignments)) == NUM_ASSIGNMENTS
    assert table.valid.sum() == 24
    assert (~table.valid).sum() == 65_512


def test_valid_assignments_are_the_24_tours(table):
    valid = {x for x, ok in zip(table.assignments, table.valid) if ok}
    assert valid == {encode_tour(tour, N) for tour in all_tours(N)}


def test_penalty_zero_exactly_for_valid(table):
    assert (table.penalty[table.valid] == 0).all()
    assert (table.penalty[~table.valid] > 0).all()


def test_qubo_equals_cost_plus_penalty_for_all(table, analysis):
    expected = table.cost + analysis.suggested_penalty_weight * table.penalty
    assert np.abs(table.qubo - expected).max() < TOL


def test_route_cost_is_non_negative(table):
    assert table.cost.min() >= 0  # assumption of the penalty bound


def test_every_invalid_energy_above_every_valid_energy(table):
    assert table.qubo[~table.valid].min() > table.qubo[table.valid].max()


def test_global_minimum_is_brute_force_optimum(table, real):
    best_tour, best_cost, _ = solve_brute_force(real)
    k = int(table.qubo.argmin())
    assert table.valid[k]
    assert decode_assignment(table.assignments[k], N) == tuple(best_tour) == BEST_TOUR
    assert table.qubo[k] == pytest.approx(best_cost, abs=TOL)
    assert table.qubo[k] == pytest.approx(BEST_COST, abs=TOL)
    assert (table.qubo < table.qubo[k] + TOL).sum() == 1  # unique


# -------------------------------------------------------------------- Ising


def test_ising_coefficients(qubo, ising):
    assert ising.num_variables == len(ising.linear) == NUM_VARS
    assert set(ising.quadratic) == set(qubo.quadratic)
    assert ising.offset == pytest.approx(
        qubo.constant + sum(qubo.linear.values()) / 2 + sum(qubo.quadratic.values()) / 4
    )
    for i in range(NUM_VARS):
        touching = sum(b for pair, b in qubo.quadratic.items() if i in pair)
        assert ising.linear[i] == pytest.approx(-qubo.linear[i] / 2 - touching / 4)
    for pair, b in qubo.quadratic.items():
        assert ising.quadratic[pair] == pytest.approx(b / 4)


def test_all_ising_energies_match_qubo(table):
    assert table.ising.shape == (NUM_ASSIGNMENTS,)
    assert np.abs(table.ising - table.qubo).max() < TOL


def test_ising_offset_is_mean_energy(table, ising):
    assert table.ising.mean() == pytest.approx(ising.offset)


# ------------------------------------------------------------- SparsePauliOp


def test_operator_terms(op, ising):
    assert isinstance(op, SparsePauliOp)
    assert op.num_qubits == NUM_VARS
    weights = Counter(label.count("Z") for label in op.paulis.to_labels())
    nonzero_h = sum(h != 0 for h in ising.linear.values())
    nonzero_j = sum(j != 0 for j in ising.quadratic.values())
    assert weights == {0: 1, 1: nonzero_h, 2: nonzero_j}
    assert weights == {0: 1, 1: 16, 2: 84}  # nothing cancels for this matrix
    assert len(op) == 101


def test_operator_is_real_hermitian_and_diagonal(op):
    assert set("".join(op.paulis.to_labels())) == {"I", "Z"}
    assert (op.coeffs.imag == 0).all()
    assert op.equiv(op.adjoint())


def test_operator_coefficients_and_qubit_order(op, ising):
    coefficients = {label: coeff.real for label, coeff in op.to_list()}
    assert len(coefficients) == len(op)  # no duplicate labels
    assert coefficients["I" * NUM_VARS] == ising.offset
    for i, h in ising.linear.items():
        assert coefficients["I" * (15 - i) + "Z" + "I" * i] == h
    for (i, j), value in ising.quadratic.items():
        label = "I" * (15 - j) + "Z" + "I" * (j - i - 1) + "Z" + "I" * i
        assert coefficients[label] == value


def test_all_pauli_diagonal_energies_match_ising(pauli_energies, table):
    assert pauli_energies.shape == (NUM_ASSIGNMENTS,)
    assert np.abs(pauli_energies - table.ising).max() < TOL


def test_reversed_qubit_order_would_be_detected(op, table):
    """The exhaustive comparison is sensitive to the bit order."""
    reversed_order = diagonal_energies(op, table.bits[:, ::-1])
    assert np.abs(reversed_order - table.ising).max() > 1


def test_pipeline_never_builds_a_matrix(real, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("no 65,536 x 65,536 matrix may be built")

    monkeypatch.setattr(SparsePauliOp, "to_matrix", forbidden)
    monkeypatch.setattr(SparsePauliOp, "to_operator", forbidden)
    operator = ising_to_sparse_pauli_op(qubo_to_ising(build_qubo(real, 36.0)))
    assert diagonal_energies(operator, np.zeros((1, NUM_VARS), int)).shape == (1,)


# ------------------------------------------------------ brute-force agreement


def test_brute_force_reference(real):
    best_tour, best_cost, results = solve_brute_force(real)
    assert len({tuple(tour) for tour, _ in results}) == len(results) == 24
    assert tuple(best_tour) == BEST_TOUR
    assert best_cost == pytest.approx(BEST_COST, abs=TOL)


@pytest.mark.parametrize("tour", all_tours(N))
def test_every_energy_equals_tour_cost(tour, real, qubo, ising, pauli_energies, table):
    bits = encode_tour(tour, N)
    expected = tour_cost(tour, real)
    k = int("".join(map(str, bits)), 2)  # lexicographic position in all_assignments
    assert table.assignments[k] == bits
    assert calculate_route_cost(bits, real) == pytest.approx(expected, abs=TOL)
    assert calculate_qubo_energy(bits, qubo) == pytest.approx(expected, abs=TOL)
    assert calculate_ising_energy(bits, ising) == pytest.approx(expected, abs=TOL)
    assert pauli_energies[k] == pytest.approx(expected, abs=TOL)
