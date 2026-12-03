"""Tests for atsp.qaoa.encoding: the nine-variable city-major one-hot encoding of toy tours."""

import numpy as np
import pytest

from atsp.core import all_tours
from atsp.qaoa.encoding import (
    TOY_NUM_CITIES,
    TOY_NUM_VARIABLES,
    all_assignments,
    decode_assignment,
    encode_tour,
    is_valid_assignment,
    num_variables,
    validate_assignment,
    variable_city_position,
    variable_index,
    variable_label,
)

# The documented table: index -> label, with index = (city - 1) * 3 + position.
EXPECTED_LABELS = [
    "x[B,1]",
    "x[B,2]",
    "x[B,3]",
    "x[C,1]",
    "x[C,2]",
    "x[C,3]",
    "x[D,1]",
    "x[D,2]",
    "x[D,3]",
]

# Hand-written encodings of all six toy tours.
EXPECTED_ENCODINGS = {
    (1, 2, 3): (1, 0, 0, 0, 1, 0, 0, 0, 1),
    (1, 3, 2): (1, 0, 0, 0, 0, 1, 0, 1, 0),
    (2, 1, 3): (0, 1, 0, 1, 0, 0, 0, 0, 1),
    (2, 3, 1): (0, 0, 1, 1, 0, 0, 0, 1, 0),
    (3, 1, 2): (0, 1, 0, 0, 0, 1, 1, 0, 0),
    (3, 2, 1): (0, 0, 1, 0, 1, 0, 1, 0, 0),
}


def test_nine_variables():
    assert TOY_NUM_VARIABLES == 9
    assert num_variables(4) == 9


def test_variable_index_city_major():
    for city in (1, 2, 3):
        for position in (0, 1, 2):
            assert (
                variable_index(city, position, TOY_NUM_CITIES)
                == (city - 1) * 3 + position
            )
    assert [variable_label(k, TOY_NUM_CITIES) for k in range(9)] == EXPECTED_LABELS


def test_variable_index_round_trip():
    for k in range(9):
        assert (
            variable_index(*variable_city_position(k, TOY_NUM_CITIES), TOY_NUM_CITIES)
            == k
        )


@pytest.mark.parametrize("city, position", [(0, 0), (4, 0), (1, -1), (1, 3)])
def test_variable_index_rejects_out_of_range(city, position):
    with pytest.raises(ValueError):
        variable_index(city, position, TOY_NUM_CITIES)


@pytest.mark.parametrize("tour", list(EXPECTED_ENCODINGS))
def test_encode_tour(tour):
    bits = encode_tour(tour, TOY_NUM_CITIES)
    assert len(bits) == 9
    assert bits == EXPECTED_ENCODINGS[tour]
    assert sum(bits) == 3


@pytest.mark.parametrize("tour", all_tours(4))
def test_all_six_tours_round_trip(tour):
    assert decode_assignment(encode_tour(tour, TOY_NUM_CITIES)) == tour
    assert is_valid_assignment(encode_tour(tour, TOY_NUM_CITIES))


def test_encode_rejects_invalid_tour():
    with pytest.raises(ValueError):
        encode_tour((1, 1, 3), TOY_NUM_CITIES)


@pytest.mark.parametrize(
    "bits",
    [
        (0, 0, 0, 0, 0, 0, 0, 0, 0),  # nothing assigned
        (1, 0, 0, 0, 1, 0, 0, 0, 0),  # city D missing, position 3 empty
        (1, 1, 0, 0, 0, 1, 0, 0, 0),  # city B twice (positions 1 and 2), D missing
        (1, 0, 0, 1, 0, 0, 0, 0, 1),  # B and C both at position 1
        (1, 1, 1, 1, 1, 1, 1, 1, 1),  # everything set
    ],
    ids=["empty", "missing-city", "repeated-city", "shared-position", "all-ones"],
)
def test_invalid_assignment_detection(bits):
    assert not is_valid_assignment(bits)
    with pytest.raises(ValueError, match="Invalid assignment"):
        decode_assignment(bits)


@pytest.mark.parametrize(
    "bits, error",
    [
        ((1, 0, 0, 0, 1, 0, 0, 0), ValueError),  # 8 values
        ((1, 0, 0, 0, 1, 0, 0, 0, 1, 0), ValueError),  # 10 values
        ((2, 0, 0, 0, 1, 0, 0, 0, 1), ValueError),  # not binary
        ((-1, 0, 0, 0, 1, 0, 0, 0, 1), ValueError),
        ((1.0, 0, 0, 0, 1, 0, 0, 0, 1), TypeError),  # float, not int
        (
            "100010001",
            TypeError,
        ),  # strings are rejected (no hidden bit-order convention)
    ],
)
def test_validate_assignment_rejects(bits, error):
    with pytest.raises(error):
        validate_assignment(bits)


def test_validate_assignment_accepts_numpy_and_lists():
    expected = (1, 0, 0, 0, 1, 0, 0, 0, 1)
    assert validate_assignment(np.array(expected)) == expected
    assert validate_assignment(list(expected)) == expected


def test_all_assignments_count():
    assignments = all_assignments(TOY_NUM_CITIES)
    assert len(assignments) == 512
    assert len(set(assignments)) == 512
    assert sum(is_valid_assignment(bits) for bits in assignments) == 6
