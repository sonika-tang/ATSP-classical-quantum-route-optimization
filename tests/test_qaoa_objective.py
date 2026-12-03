"""Tests for atsp.qaoa.objective: the route-cost term C(x) of the toy QUBO."""

import numpy as np
import pytest

from atsp.core import TOY_MATRIX_PATH, all_tours, load_matrix, tour_cost
from atsp.qaoa.encoding import TOY_NUM_CITIES, encode_tour, variable_index
from atsp.qaoa.objective import calculate_route_cost, route_cost_qubo


@pytest.fixture
def toy() -> np.ndarray:
    return load_matrix(TOY_MATRIX_PATH)


def test_worked_example(toy):
    # A -> B -> C -> D -> A = d[A][B] + d[B][C] + d[C][D] + d[D][A] = 2 + 3 + 2 + 3
    assert calculate_route_cost((1, 0, 0, 0, 1, 0, 0, 0, 1), toy) == 10


@pytest.mark.parametrize("tour", all_tours(4))
def test_matches_tour_cost_for_all_six_tours(tour, toy):
    assert calculate_route_cost(encode_tour(tour, TOY_NUM_CITIES), toy) == tour_cost(
        tour, toy
    )


def test_first_and_return_edges(toy):
    # Only x[C,1] set: just the first edge A -> C = 5.
    only_first = [0] * 9
    only_first[variable_index(2, 0, TOY_NUM_CITIES)] = 1
    assert calculate_route_cost(only_first, toy) == toy[0][2] == 5

    # Only x[C,3] set: just the return edge C -> A = 4 (not A -> C = 5).
    only_last = [0] * 9
    only_last[variable_index(2, 2, TOY_NUM_CITIES)] = 1
    assert calculate_route_cost(only_last, toy) == toy[2][0] == 4


def test_directed_transitions(toy):
    # B at 1 and C at 2: first edge A->B (2) + transition B->C (3) = 5.
    b_then_c = [0] * 9
    b_then_c[variable_index(1, 0, TOY_NUM_CITIES)] = 1
    b_then_c[variable_index(2, 1, TOY_NUM_CITIES)] = 1
    assert calculate_route_cost(b_then_c, toy) == 2 + 3

    # C at 1 and B at 2: first edge A->C (5) + transition C->B (2) = 7, NOT using d[B][C].
    c_then_b = [0] * 9
    c_then_b[variable_index(2, 0, TOY_NUM_CITIES)] = 1
    c_then_b[variable_index(1, 1, TOY_NUM_CITIES)] = 1
    assert calculate_route_cost(c_then_b, toy) == 5 + 2


def test_asymmetry_reverse_tour(toy):
    assert calculate_route_cost(encode_tour((1, 2, 3), TOY_NUM_CITIES), toy) == 10
    assert calculate_route_cost(encode_tour((3, 2, 1), TOY_NUM_CITIES), toy) == 13


def test_rejects_bad_input(toy):
    with pytest.raises(ValueError):
        calculate_route_cost((1, 0, 0), toy)
    with pytest.raises(ValueError):
        calculate_route_cost((1, 0, 0, 0, 2, 0, 0, 0, 1), toy)


def test_route_cost_qubo_coefficients(toy):
    cost = route_cost_qubo(toy)
    assert cost.constant == 0
    # First edges d[A][i] on position-1 variables, return edges d[i][A] on position-3 ones.
    assert cost.linear == {0: 2, 2: 3, 3: 5, 5: 4, 6: 4, 8: 3}
    # 2 transitions x 6 ordered city pairs = 12 directed products.
    assert len(cost.quadratic) == 12
    assert cost.quadratic[(0, 4)] == toy[1][2] == 3  # x[B,1] x[C,2] -> B->C
    assert cost.quadratic[(1, 3)] == toy[2][1] == 2  # x[C,1] x[B,2] -> C->B
