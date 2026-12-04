"""Tests for atsp.core, the shared functions every team member depends on.

Run all tests from the project folder with:   pytest
"""

import importlib

import numpy as np
import pytest

from atsp.core import (
    TOY_MATRIX_PATH,
    all_tours,
    format_route,
    is_valid_tour,
    load_matrix,
    tour_cost,
)


@pytest.fixture
def toy() -> np.ndarray:
    """The 4-location toy matrix from data/toy_matrix.csv."""
    return load_matrix(TOY_MATRIX_PATH)


# ---------------------------------------------------------------- load_matrix


def test_load_toy_matrix(toy):
    assert toy.shape == (4, 4)
    assert np.all(np.diag(toy) == 0)
    # Row = from, column = to:  A->B is 2, but B->A is 3.
    assert toy[0][1] == 2
    assert toy[1][0] == 3


def test_load_matrix_rejects_non_square(tmp_path):
    path = tmp_path / "not_square.csv"
    path.write_text("from/to,A,B,C\nA,0,1,2\nB,1,0,2\n")
    with pytest.raises(ValueError, match="square"):
        load_matrix(path)


def test_load_matrix_rejects_nonzero_diagonal(tmp_path):
    path = tmp_path / "bad_diagonal.csv"
    path.write_text("from/to,A,B\nA,5,1\nB,1,0\n")
    with pytest.raises(ValueError, match="Diagonal"):
        load_matrix(path)


def test_load_matrix_rejects_mismatched_labels(tmp_path):
    # Rows are in the order B, A but columns are A, B, so row i is not column i.
    path = tmp_path / "mixed_up_labels.csv"
    path.write_text("from/to,A,B\nB,0,1\nA,1,0\n")
    with pytest.raises(ValueError, match="labels"):
        load_matrix(path)


# ------------------------------------------------------------------ tour_cost


def test_tour_cost_forward(toy):
    # 0->1->2->3->0  =  2 + 3 + 2 + 3
    assert tour_cost((1, 2, 3), toy) == 10


def test_tour_cost_reverse_is_different(toy):
    # The same cities in the opposite direction: 0->3->2->1->0 = 4 + 4 + 2 + 3.
    # In a symmetric TSP this would also be 10. This is why we need the ATSP.
    assert tour_cost((3, 2, 1), toy) == 13


def test_toy_cost_table(toy):
    """All 6 toy tours. This table is also printed in data/README.md."""
    expected = {
        (1, 2, 3): 10,
        (1, 3, 2): 16,
        (2, 1, 3): 16,
        (2, 3, 1): 15,
        (3, 1, 2): 16,
        (3, 2, 1): 13,
    }
    assert {tour: tour_cost(tour, toy) for tour in all_tours(4)} == expected


def test_tour_cost_rejects_invalid_tour(toy):
    with pytest.raises(ValueError):
        tour_cost((1, 1, 3), toy)


def test_format_route_closes_the_route_at_the_start():
    assert format_route((2, 4, 3, 1)) == "0-2-4-3-1-0"
    assert format_route([1, 2, 3]) == "0-1-2-3-0"
    assert format_route(None) is None


# ------------------------------------------------------------------ all_tours


@pytest.mark.parametrize("n, expected_count", [(4, 6), (5, 24)])
def test_all_tours_count(n, expected_count):
    tours = all_tours(n)
    assert len(tours) == expected_count  # (n-1)!
    assert len(set(tours)) == expected_count  # no duplicates
    assert all(is_valid_tour(tour, n) for tour in tours)


# -------------------------------------------------------------- is_valid_tour


def test_is_valid_tour_accepts_permutations():
    assert is_valid_tour((1, 2, 3), 4)
    assert is_valid_tour((3, 1, 2), 4)


@pytest.mark.parametrize(
    "tour",
    [
        (1, 1, 3),  # repeated city
        (1, 2),  # missing city 3
        (0, 1, 2),  # contains the start city 0 (and misses 3)
        (0, 1, 2, 3),  # contains the start city 0
        (1, 2, 4),  # city 4 does not exist when n = 4
    ],
    ids=["repeat", "missing", "city0-instead", "city0-extra", "out-of-range"],
)
def test_is_valid_tour_rejects(tour):
    assert not is_valid_tour(tour, 4)


# ------------------------------------------------------- every module imports
# Every module must always import, so one person's unfinished work never breaks the others' tests.

MODULES = [
    "atsp",
    "atsp.core",
    "atsp.data_fetch",
    "atsp.bruteforce",
    "atsp.qaoa",
    "atsp.qaoa.qubo_builder",
    "atsp.qaoa.circuit",
    "atsp.qaoa.optimizer",
    "atsp.qaoa.primitives",
    "atsp.qaoa.solver",
    "atsp.api",
    "atsp.api.app",
    "atsp.grover",
    "atsp.grover.encoding",
    "atsp.grover.oracle",
    "atsp.grover.diffuser",
    "atsp.grover.start_state",
    "atsp.grover.solver",
    "atsp.grover.draw",
    "atsp.eval",
    "atsp.eval.metrics",
    "atsp.eval.compare",
    "atsp.eval.experiments",
]


@pytest.mark.parametrize("module_name", MODULES)
def test_module_imports(module_name):
    importlib.import_module(module_name)
