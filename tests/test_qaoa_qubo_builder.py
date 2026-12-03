"""Tests for atsp.qaoa.qubo_builder: the full nine-variable toy QUBO, including the
exhaustive check of all 2^9 = 512 assignments against the brute-force reference."""

from itertools import product

import numpy as np
import pytest

from atsp.bruteforce import solve_brute_force
from atsp.core import TOY_MATRIX_PATH, all_tours, is_valid_tour, load_matrix, tour_cost
from atsp.qaoa.constraints import calculate_city_penalty, calculate_position_penalty
from atsp.qaoa.encoding import (
    TOY_NUM_CITIES,
    decode_assignment,
    encode_tour,
    is_valid_assignment,
)
from atsp.qaoa.objective import calculate_route_cost
from atsp.qaoa.qubo_builder import TOY_PENALTY_WEIGHT, build_qubo, calculate_qubo_energy

LAMBDA = 20

# Expected coefficients, derived by hand from the toy matrix (see docs/qaoa_toy_qubo_milestone.md).
# Each variable is in one position group and one city group: 2 * (-lambda) = -40,
# plus d[A][i] if it is a position-1 variable and d[i][A] if it is a position-3 variable.
EXPECTED_CONSTANT = 6 * LAMBDA  # 3 position groups + 3 city groups, each +lambda
EXPECTED_LINEAR = {
    0: -40 + 2,  # x[B,1]: d[A][B] = 2
    1: -40,  # x[B,2]
    2: -40 + 3,  # x[B,3]: d[B][A] = 3
    3: -40 + 5,  # x[C,1]: d[A][C] = 5
    4: -40,  # x[C,2]
    5: -40 + 4,  # x[C,3]: d[C][A] = 4
    6: -40 + 4,  # x[D,1]: d[A][D] = 4
    7: -40,  # x[D,2]
    8: -40 + 3,  # x[D,3]: d[D][A] = 3
}
SAME_POSITION = [(0, 3), (0, 6), (3, 6), (1, 4), (1, 7), (4, 7), (2, 5), (2, 8), (5, 8)]
SAME_CITY = [(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5), (6, 7), (6, 8), (7, 8)]
TRANSITIONS = {
    # positions 1 -> 2
    (0, 4): 3,  # x[B,1] x[C,2]: B -> C
    (0, 7): 6,  # x[B,1] x[D,2]: B -> D
    (1, 3): 2,  # x[C,1] x[B,2]: C -> B
    (3, 7): 2,  # x[C,1] x[D,2]: C -> D
    (1, 6): 5,  # x[D,1] x[B,2]: D -> B
    (4, 6): 4,  # x[D,1] x[C,2]: D -> C
    # positions 2 -> 3
    (1, 5): 3,  # x[B,2] x[C,3]: B -> C
    (1, 8): 6,  # x[B,2] x[D,3]: B -> D
    (2, 4): 2,  # x[C,2] x[B,3]: C -> B
    (4, 8): 2,  # x[C,2] x[D,3]: C -> D
    (2, 7): 5,  # x[D,2] x[B,3]: D -> B
    (5, 7): 4,  # x[D,2] x[C,3]: D -> C
}
EXPECTED_QUADRATIC = {
    **{pair: 2 * LAMBDA for pair in SAME_POSITION + SAME_CITY},
    **TRANSITIONS,
}

EXPECTED_DISTANCES = {
    (1, 2, 3): 10,
    (1, 3, 2): 16,
    (2, 1, 3): 16,
    (2, 3, 1): 15,
    (3, 1, 2): 16,
    (3, 2, 1): 13,
}


@pytest.fixture(scope="module")
def toy() -> np.ndarray:
    return load_matrix(TOY_MATRIX_PATH)


@pytest.fixture(scope="module")
def qubo(toy):
    return build_qubo(toy, penalty_weight=LAMBDA)


@pytest.fixture(scope="module")
def energy_table(toy, qubo):
    """Every one of the 2^9 assignments with its QUBO energy, penalties and cost."""
    rows = []
    for bits in product((0, 1), repeat=9):
        rows.append(
            {
                "bits": bits,
                "energy": calculate_qubo_energy(bits, qubo),
                "position_penalty": calculate_position_penalty(bits),
                "city_penalty": calculate_city_penalty(bits),
                "cost": calculate_route_cost(bits, toy),
                "valid": is_valid_assignment(bits),
            }
        )
    return rows


# ------------------------------------------------------------- coefficients


def test_default_penalty_weight_is_20(toy):
    assert TOY_PENALTY_WEIGHT == 20
    assert build_qubo(toy).penalty_weight == 20


def test_qubo_size(qubo):
    assert qubo.num_variables == 9


def test_constant_coefficient(qubo):
    assert qubo.constant == EXPECTED_CONSTANT == 120


def test_linear_coefficients(qubo):
    assert qubo.linear == EXPECTED_LINEAR


def test_quadratic_coefficients(qubo):
    assert all(i < j for i, j in qubo.quadratic)  # unique upper-triangle pairs
    assert (
        len(EXPECTED_QUADRATIC) == 30
    )  # 9 + 9 penalty pairs + 12 transitions, no overlap
    assert qubo.quadratic == EXPECTED_QUADRATIC


def test_rejects_non_positive_penalty(toy):
    with pytest.raises(ValueError):
        build_qubo(toy, penalty_weight=0)


# -------------------------------------------------------- energy evaluation


def test_worked_example_energy(qubo):
    # 120 + (-38 - 40 - 37) + b[0,4] + b[4,8] = 120 - 115 + 3 + 2 = 10
    assert calculate_qubo_energy((1, 0, 0, 0, 1, 0, 0, 0, 1), qubo) == 10


def test_all_zero_energy(qubo):
    assert calculate_qubo_energy((0,) * 9, qubo) == 120  # only the constant offset


def test_energy_equals_cost_plus_weighted_penalties(energy_table):
    for row in energy_table:
        expected = row["cost"] + LAMBDA * (
            row["position_penalty"] + row["city_penalty"]
        )
        assert row["energy"] == pytest.approx(expected)


@pytest.mark.parametrize(
    "bits",
    [
        (1, 0, 0, 0, 1, 0, 0, 0),
        (1, 0, 0, 0, 1, 0, 0, 0, 1, 1),
        (1, 0, 0, 0, 3, 0, 0, 0, 1),
    ],
)
def test_energy_rejects_bad_bits(bits, qubo):
    with pytest.raises(ValueError):
        calculate_qubo_energy(bits, qubo)


def test_energy_rejects_string(qubo):
    with pytest.raises(TypeError):
        calculate_qubo_energy("100010001", qubo)


# ------------------------------------------- exhaustive 512-assignment check


def test_exactly_512_assignments(energy_table):
    assert len(energy_table) == 512 == 2**9


def test_exactly_six_valid_and_506_invalid(energy_table):
    valid = [row for row in energy_table if row["valid"]]
    assert len(valid) == 6
    assert len(energy_table) - len(valid) == 506


def test_valid_assignments_are_the_brute_force_tours(energy_table):
    decoded = {decode_assignment(row["bits"]) for row in energy_table if row["valid"]}
    assert decoded == set(all_tours(4))
    assert all(is_valid_tour(tour, 4) for tour in decoded)


def test_valid_assignments_have_zero_penalties(energy_table):
    for row in energy_table:
        if row["valid"]:
            assert row["position_penalty"] == 0
            assert row["city_penalty"] == 0


def test_valid_energy_equals_route_distance(energy_table, toy):
    for row in energy_table:
        if row["valid"]:
            tour = decode_assignment(row["bits"])
            assert row["energy"] == tour_cost(tour, toy) == EXPECTED_DISTANCES[tour]


def test_invalid_assignments_have_positive_penalties(energy_table):
    for row in energy_table:
        if not row["valid"]:
            assert row["position_penalty"] + row["city_penalty"] >= 1


def test_invalid_assignments_cannot_beat_valid_ones(energy_table):
    best_invalid = min(row["energy"] for row in energy_table if not row["valid"])
    worst_valid = max(row["energy"] for row in energy_table if row["valid"])
    assert best_invalid >= LAMBDA  # the bound from the lambda argument
    assert best_invalid > worst_valid  # every valid tour beats every invalid assignment


def test_global_minimum_is_brute_force_optimum(energy_table, toy):
    best = min(energy_table, key=lambda row: row["energy"])
    minimisers = [row for row in energy_table if row["energy"] == best["energy"]]
    assert best["energy"] == 10
    assert len(minimisers) == 1  # unique ground state
    assert best["bits"] == (1, 0, 0, 0, 1, 0, 0, 0, 1)
    assert decode_assignment(best["bits"]) == (1, 2, 3)

    bf_tour, bf_cost, _ = solve_brute_force(toy)
    assert decode_assignment(best["bits"]) == bf_tour
    assert best["energy"] == bf_cost
    assert encode_tour(bf_tour, TOY_NUM_CITIES) == best["bits"]
