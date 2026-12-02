"""Tests for atsp.eval.compare: brute force and Grover are scored the same way."""

import pytest

from atsp.core import PHNOM_PENH_MATRIX_PATH, TOY_MATRIX_PATH, load_matrix
from atsp.eval.compare import brute_force_rows, classical_looks, comparison, grover_looks, summarize
from atsp.grover.solver import threshold

TOY = load_matrix(TOY_MATRIX_PATH)
REAL_4 = load_matrix(PHNOM_PENH_MATRIX_PATH)[:4, :4]  # the first four real places


def test_summarize_known_answer():
    row = summarize("x", {(1, 2, 3): 50, (3, 2, 1): 25, (1, 3, 2): 5}, 100, TOY, 13, seconds=0)
    assert (row["best_route"], row["best_km"], row["gap_percent"]) == ("0-1-2-3-0", 10, 0)
    assert (row["valid_rate_percent"], row["success_probability"]) == (80, 0.75)


def test_summarize_without_valid_tours():
    row = summarize("x", {}, 100, TOY, 13, seconds=0)
    assert (row["valid_rate_percent"], row["success_probability"]) == (0, 0)
    assert "best_km" not in row


def test_looks():
    assert classical_looks(1, 24) == 12.5  # the good tour is anywhere among 24
    assert classical_looks(4, 24) == 5
    assert grover_looks(3, 1) == 7  # 3 oracle calls x 2, then 1 check
    assert grover_looks(3, 0.5) == 14  # needs two tries on average


def test_brute_force_rows():
    all_tours, stops_early = brute_force_rows(TOY, 13)
    assert (all_tours["best_km"], all_tours["gap_percent"], all_tours["looks"]) == (10, 0, 6)
    assert stops_early["looks"] == pytest.approx(7 / 3)


def test_grover_needs_fewer_looks_than_brute_force_on_real_places():
    table = comparison(REAL_4, threshold(REAL_4)).set_index("method")
    grover = table.loc["Grover, 6 valid tours"]
    assert (grover["oracle_calls"], grover["valid_rate_percent"], grover["gap_percent"]) == (1, 100, 0)
    assert grover["looks"] < table.loc["Brute force", "looks"] == 6
    assert table.loc["Grover, all 64 bitstrings", "oracle_calls"] == 6
