"""Tests for atsp.qaoa.validation.validate_distance_matrix: the strict check every QAOA matrix
passes before a penalty or QUBO is built."""

import numpy as np
import pytest

from atsp.core import PHNOM_PENH_MATRIX_PATH, TOY_MATRIX_PATH, check_matrix, load_matrix
from atsp.qaoa.penalty import analyze_penalty
from atsp.qaoa.qubo_builder import build_qubo
from atsp.qaoa.validation import (
    QAOA_NUM_LOCATIONS,
    DistanceMatrixError,
    validate_distance_matrix,
)


@pytest.fixture
def real():
    return load_matrix(PHNOM_PENH_MATRIX_PATH)


def with_entry(matrix, i, j, value):
    """Copy of matrix (as an object table, so None survives) with matrix[i][j] = value."""
    table = [[float(v) for v in row] for row in matrix]
    table[i][j] = value
    return table


def test_valid_directed_matrix_is_returned_unchanged(real):
    result = validate_distance_matrix(real)
    assert QAOA_NUM_LOCATIONS == 5
    assert result.shape == (5, 5)
    assert result.dtype == float
    assert np.array_equal(result, real)
    assert result is not real  # a copy: the caller's matrix is never touched


def test_asymmetry_is_preserved(real):
    assert not np.allclose(real, real.T)  # the real matrix is directed
    result = validate_distance_matrix(real)
    assert np.array_equal(result, real)
    assert not np.allclose(result, result.T)  # never symmetrized
    assert result[1, 2] != result[2, 1]


def test_nested_lists_and_integers_are_accepted():
    table = [
        [0, 1, 2, 3, 4],
        [5, 0, 6, 7, 8],
        [9, 1, 0, 2, 3],
        [4, 5, 6, 0, 7],
        [8, 9, 1, 2, 0],
    ]
    result = validate_distance_matrix(table)
    assert np.array_equal(result, np.array(table, dtype=float))


@pytest.mark.parametrize("value", [-1.0, -1e-9])
def test_negative_distance_is_rejected(real, value):
    with pytest.raises(DistanceMatrixError, match=r"non-negative.*1->2"):
        validate_distance_matrix(with_entry(real, 1, 2, value))


@pytest.mark.parametrize("value", [np.inf, -np.inf])
def test_infinite_distance_is_rejected(real, value):
    with pytest.raises(DistanceMatrixError, match=r"infinite \(unreachable\).*3->0"):
        validate_distance_matrix(with_entry(real, 3, 0, value))


@pytest.mark.parametrize("value", [np.nan, None], ids=["nan", "none"])
def test_missing_or_unreachable_distance_is_rejected(real, value):
    with pytest.raises(DistanceMatrixError, match=r"missing or unreachable.*2->4"):
        validate_distance_matrix(with_entry(real, 2, 4, value))


@pytest.mark.parametrize(
    "value", ["12.5", True, 1 + 2j], ids=["string", "bool", "complex"]
)
def test_non_numeric_entry_is_rejected(real, value):
    with pytest.raises(DistanceMatrixError, match="real numbers"):
        validate_distance_matrix(with_entry(real, 0, 1, value))


@pytest.mark.parametrize(
    "matrix",
    [np.zeros((5, 4)), np.zeros(5), np.zeros((5, 5, 1)), [[0, 1], [1, 0, 2]]],
    ids=["5x4", "1-D", "3-D", "ragged"],
)
def test_non_square_is_rejected(matrix):
    with pytest.raises(DistanceMatrixError, match="square"):
        validate_distance_matrix(matrix, num_locations=None)


@pytest.mark.parametrize("size", [2, 4, 6])
def test_wrong_number_of_locations_is_rejected(size):
    matrix = np.ones((size, size)) - np.eye(size)
    with pytest.raises(DistanceMatrixError, match="exactly 5 locations"):
        validate_distance_matrix(matrix)


def test_any_size_is_accepted_when_requested():
    toy = load_matrix(TOY_MATRIX_PATH)
    assert np.array_equal(validate_distance_matrix(toy, num_locations=None), toy)
    with pytest.raises(DistanceMatrixError, match="at least 2"):
        validate_distance_matrix([[0.0]], num_locations=None)


def test_nonzero_diagonal_is_rejected(real):
    with pytest.raises(DistanceMatrixError, match=r"Diagonal must be 0.*3->3"):
        validate_distance_matrix(with_entry(real, 3, 3, 0.5))


def test_diagonal_within_tolerance_is_accepted_and_kept(real):
    result = validate_distance_matrix(with_entry(real, 3, 3, 1e-12))
    assert result[3, 3] == 1e-12  # values are never rewritten


def test_error_lists_every_offending_pair(real):
    matrix = with_entry(real, 1, 2, -1.0)
    matrix[4][0] = -2.0
    with pytest.raises(DistanceMatrixError, match=r"1->2 = -1\.0, 4->0 = -2\.0"):
        validate_distance_matrix(matrix)


def test_errors_are_value_errors(real):
    # Callers that already catch ValueError (API, experiments) keep working.
    with pytest.raises(ValueError):
        validate_distance_matrix(with_entry(real, 1, 2, -1.0))


def test_core_check_matrix_is_unchanged_for_other_solvers(real):
    # Brute Force and the CSV loader keep the permissive shared check on purpose.
    check_matrix(np.array(with_entry(real, 1, 2, -1.0)))
    check_matrix(np.array(with_entry(real, 1, 2, np.inf)))


@pytest.mark.parametrize(
    "value, message",
    [(-1.0, "non-negative"), (np.inf, "infinite"), (None, "missing")],
)
def test_qubo_and_penalty_validate_before_building(real, value, message):
    bad = with_entry(real, 1, 2, value)
    with pytest.raises(ValueError, match=message):
        build_qubo(bad, penalty_weight=40.0)
    with pytest.raises(ValueError, match=message):
        analyze_penalty(bad)
