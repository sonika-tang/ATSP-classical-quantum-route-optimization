"""Tests for atsp.qaoa.ising: QUBO -> Ising conversion of the nine-variable toy QUBO."""

import numpy as np
import pytest

from atsp.core import TOY_MATRIX_PATH, all_tours, load_matrix, tour_cost
from atsp.qaoa.encoding import (
    TOY_NUM_CITIES,
    all_assignments,
    decode_assignment,
    encode_tour,
    is_valid_assignment,
)
from atsp.qaoa.ising import (
    IsingModel,
    bits_to_spins,
    calculate_ising_energy,
    qubo_to_ising,
)
from atsp.qaoa.qubo import QUBO
from atsp.qaoa.qubo_builder import build_qubo, calculate_qubo_energy

TOL = 1e-9

# Sanity values for lambda = 20 (derived by hand, see docs/qaoa_toy_ising_milestone.md).
EXPECTED_OFFSET = 141.5
EXPECTED_LINEAR = [
    -23.25,
    -24.00,
    -23.25,
    -23.50,
    -22.75,
    -23.75,
    -24.25,
    -24.25,
    -23.50,
]
SAME_POSITION = [(0, 3), (0, 6), (3, 6), (1, 4), (1, 7), (4, 7), (2, 5), (2, 8), (5, 8)]
SAME_CITY = [(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5), (6, 7), (6, 8), (7, 8)]
# Route transitions: J = d[from][to] / 4.
EXPECTED_TRANSITIONS = {
    (0, 4): 3 / 4,  # B -> C
    (1, 5): 3 / 4,
    (0, 7): 6 / 4,  # B -> D
    (1, 8): 6 / 4,
    (1, 3): 2 / 4,  # C -> B
    (2, 4): 2 / 4,
    (3, 7): 2 / 4,  # C -> D
    (4, 8): 2 / 4,
    (1, 6): 5 / 4,  # D -> B
    (2, 7): 5 / 4,
    (4, 6): 4 / 4,  # D -> C
    (5, 7): 4 / 4,
}


@pytest.fixture(scope="module")
def toy() -> np.ndarray:
    return load_matrix(TOY_MATRIX_PATH)


@pytest.fixture(scope="module")
def qubo(toy) -> QUBO:
    return build_qubo(toy, penalty_weight=20)


@pytest.fixture(scope="module")
def ising(qubo) -> IsingModel:
    return qubo_to_ising(qubo)


# ------------------------------------------------------------- coefficients


def test_offset(ising):
    assert ising.num_variables == 9
    assert ising.offset == pytest.approx(EXPECTED_OFFSET, abs=TOL)


def test_offset_formula(qubo, ising):
    expected = (
        qubo.constant + sum(qubo.linear.values()) / 2 + sum(qubo.quadratic.values()) / 4
    )
    assert ising.offset == pytest.approx(expected, abs=TOL)


def test_linear_coefficients(ising):
    assert sorted(ising.linear) == list(range(9))  # original variable order kept
    assert [ising.linear[i] for i in range(9)] == pytest.approx(
        EXPECTED_LINEAR, abs=TOL
    )


def test_linear_uses_pairs_on_both_sides(qubo, ising):
    # h_i must include b_ij whether i is the first or the second index of the stored pair.
    for i in range(9):
        touching = sum(b for (p, q), b in qubo.quadratic.items() if i in (p, q))
        expected = -qubo.linear.get(i, 0.0) / 2 - touching / 4
        assert ising.linear[i] == pytest.approx(expected, abs=TOL)


def test_quadratic_coefficients(qubo, ising):
    assert len(ising.quadratic) == 30
    assert all(i < j for i, j in ising.quadratic)
    assert all(value != 0 for value in ising.quadratic.values())
    for pair in SAME_POSITION + SAME_CITY:  # 18 constraint pairs: 2 * lambda / 4
        assert ising.quadratic[pair] == pytest.approx(10, abs=TOL)
    for pair, value in EXPECTED_TRANSITIONS.items():  # 12 route transitions
        assert ising.quadratic[pair] == pytest.approx(value, abs=TOL)
        assert ising.quadratic[pair] == pytest.approx(qubo.quadratic[pair] / 4, abs=TOL)
    assert set(ising.quadratic) == set(SAME_POSITION + SAME_CITY) | set(
        EXPECTED_TRANSITIONS
    )


def test_small_hand_example():
    # Q = 1 + 2 x0 - 3 x1 + 4 x0 x1  ->  E0 = 1 + (2 - 3)/2 + 4/4 = 1.5,
    # h0 = -2/2 - 4/4 = -2, h1 = 3/2 - 4/4 = 0.5, J01 = 1.
    q = QUBO(2, constant=1, linear={0: 2, 1: -3}, quadratic={(0, 1): 4})
    model = qubo_to_ising(q)
    assert model.offset == pytest.approx(1.5)
    assert model.linear == pytest.approx({0: -2, 1: 0.5})
    assert model.quadratic == pytest.approx({(0, 1): 1})
    for bits in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        assert calculate_ising_energy(bits, model) == pytest.approx(
            calculate_qubo_energy(bits, q), abs=TOL
        )


def test_conversion_does_not_modify_qubo(toy):
    q = build_qubo(toy)
    before = (q.constant, dict(q.linear), dict(q.quadratic))
    qubo_to_ising(q)
    assert (q.constant, q.linear, q.quadratic) == before


# --------------------------------------------------------- bits -> spins


def test_bits_to_spins():
    assert bits_to_spins((0, 1)) == (1, -1)
    assert bits_to_spins((1, 0, 0, 0, 1, 0, 0, 0, 1), 9) == (
        -1, 1, 1, 1, -1, 1, 1, 1, -1,
    )  # fmt: skip
    assert bits_to_spins(np.array([1, 0, 1])) == (-1, 1, -1)


# ------------------------------------------------------------------- energy


def test_known_bitstring_energy(qubo, ising):
    bits = (1, 0, 0, 0, 1, 0, 0, 0, 1)
    assert decode_assignment(bits) == (1, 2, 3)  # A -> B -> C -> D -> A
    assert calculate_qubo_energy(bits, qubo) == pytest.approx(10, abs=TOL)
    assert calculate_ising_energy(bits, ising) == pytest.approx(10, abs=TOL)


@pytest.mark.parametrize(
    "bits",
    [(1, 0, 0, 0, 1, 0, 0, 0), (1, 0, 0, 0, 1, 0, 0, 0, 1, 0), ()],
    ids=["8-bits", "10-bits", "empty"],
)
def test_wrong_length_rejected(bits, ising):
    with pytest.raises(ValueError):
        calculate_ising_energy(bits, ising)


@pytest.mark.parametrize(
    "bits, error",
    [
        ((2, 0, 0, 0, 1, 0, 0, 0, 1), ValueError),
        ((-1, 0, 0, 0, 1, 0, 0, 0, 1), ValueError),
        ((0.5, 0, 0, 0, 1, 0, 0, 0, 1), TypeError),
        ("100010001", TypeError),
    ],
    ids=["two", "minus-one", "float", "string"],
)
def test_non_binary_rejected(bits, error, ising):
    with pytest.raises(error):
        calculate_ising_energy(bits, ising)
    with pytest.raises(error):
        bits_to_spins(bits, 9)


# ------------------------------------------------- exhaustive 512-assignment


def test_all_512_assignments_match_qubo(qubo, ising):
    assignments = all_assignments(TOY_NUM_CITIES)
    assert len(assignments) == 512
    worst = max(
        abs(calculate_ising_energy(bits, ising) - calculate_qubo_energy(bits, qubo))
        for bits in assignments
    )
    assert worst <= TOL


def test_valid_routes_equal_classical_distance(toy, ising):
    valid = [
        bits for bits in all_assignments(TOY_NUM_CITIES) if is_valid_assignment(bits)
    ]
    assert len(valid) == 6
    assert {decode_assignment(bits) for bits in valid} == set(all_tours(4))
    for tour in all_tours(4):
        energy = calculate_ising_energy(encode_tour(tour, TOY_NUM_CITIES), ising)
        assert energy == pytest.approx(tour_cost(tour, toy), abs=TOL)


def test_ising_ground_state_is_brute_force_optimum(ising):
    best = min(
        all_assignments(TOY_NUM_CITIES),
        key=lambda bits: calculate_ising_energy(bits, ising),
    )
    assert decode_assignment(best) == (1, 2, 3)
    assert calculate_ising_energy(best, ising) == pytest.approx(10, abs=TOL)
