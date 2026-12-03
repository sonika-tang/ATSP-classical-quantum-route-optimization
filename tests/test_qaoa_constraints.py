"""Tests for atsp.qaoa.constraints: the two one-hot penalty terms."""

from itertools import product

import pytest

from atsp.core import all_tours
from atsp.qaoa.constraints import (
    calculate_city_penalty,
    calculate_position_penalty,
    city_penalty_qubo,
    one_hot_penalty_qubo,
    position_penalty_qubo,
)
from atsp.qaoa.encoding import TOY_NUM_CITIES, encode_tour, is_valid_assignment
from atsp.qaoa.qubo_builder import calculate_qubo_energy


@pytest.mark.parametrize("tour", all_tours(4))
def test_valid_assignments_have_zero_penalties(tour):
    bits = encode_tour(tour, TOY_NUM_CITIES)
    assert calculate_position_penalty(bits) == 0
    assert calculate_city_penalty(bits) == 0


def test_missing_city():
    # B at 1, C at 2, nothing at 3: D missing and position 3 empty.
    bits = (1, 0, 0, 0, 1, 0, 0, 0, 0)
    assert calculate_city_penalty(bits) == 1  # D: (0 - 1)^2
    assert calculate_position_penalty(bits) == 1  # position 3: (0 - 1)^2


def test_repeated_city():
    # B at 1 and 2, D at 3: B repeated, C missing; but every position holds exactly one city.
    bits = (1, 1, 0, 0, 0, 0, 0, 0, 1)
    assert (
        calculate_position_penalty(bits) == 0
    )  # the position constraint alone misses this
    assert calculate_city_penalty(bits) == 1 + 1  # B: (2-1)^2, C: (0-1)^2


def test_multiple_cities_in_one_position():
    # B, C and D all at position 1: every city appears once, positions 2 and 3 are empty.
    bits = (1, 0, 0, 1, 0, 0, 1, 0, 0)
    assert calculate_city_penalty(bits) == 0  # the city constraint alone misses this
    assert calculate_position_penalty(bits) == 4 + 1 + 1  # (3-1)^2 + (0-1)^2 + (0-1)^2


def test_all_zero_and_all_one():
    assert calculate_position_penalty((0,) * 9) == 3
    assert calculate_city_penalty((0,) * 9) == 3
    assert calculate_position_penalty((1,) * 9) == 3 * 4
    assert calculate_city_penalty((1,) * 9) == 3 * 4


def test_penalties_zero_exactly_for_valid_assignments():
    for bits in product((0, 1), repeat=9):
        total = calculate_position_penalty(bits) + calculate_city_penalty(bits)
        if is_valid_assignment(bits):
            assert total == 0
        else:
            assert total >= 1


def test_penalties_share_parity():
    # (k - 1)^2 = k - 1 (mod 2), so both penalties equal S - 3 (mod 2) with S = sum(x):
    # they always have the same parity, and a violated assignment has total penalty >= 2.
    for bits in product((0, 1), repeat=9):
        position, city = calculate_position_penalty(bits), calculate_city_penalty(bits)
        assert position % 2 == city % 2 == (sum(bits) - 3) % 2
        if not is_valid_assignment(bits):
            assert position + city >= 2


def test_one_hot_expansion():
    # (x0 + x1 + x2 - 1)^2 = 1 - x0 - x1 - x2 + 2 x0x1 + 2 x0x2 + 2 x1x2
    q = one_hot_penalty_qubo([0, 1, 2], 3)
    assert q.constant == 1
    assert q.linear == {0: -1, 1: -1, 2: -1}
    assert q.quadratic == {(0, 1): 2, (0, 2): 2, (1, 2): 2}
    for bits in product((0, 1), repeat=3):
        assert calculate_qubo_energy(bits, q) == (sum(bits) - 1) ** 2


def test_penalty_qubos_match_direct_penalties():
    position_q = position_penalty_qubo(TOY_NUM_CITIES)
    city_q = city_penalty_qubo(TOY_NUM_CITIES)
    assert position_q.constant == 3 and city_q.constant == 3
    for bits in product((0, 1), repeat=9):
        assert calculate_qubo_energy(bits, position_q) == calculate_position_penalty(
            bits
        )
        assert calculate_qubo_energy(bits, city_q) == calculate_city_penalty(bits)
