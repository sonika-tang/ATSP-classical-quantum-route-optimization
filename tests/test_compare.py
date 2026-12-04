"""Tests for atsp.eval.compare: brute force and Grover are scored the same way, and looks as n grows."""

from itertools import combinations
from math import factorial, pi, sqrt

import pytest

from atsp.core import PHNOM_PENH_MATRIX_PATH, TOY_MATRIX_PATH, load_matrix
from atsp.eval.compare import (
    brute_force_rows,
    brute_force_success,
    classical_looks,
    comparison,
    grover_looks,
    growth_table,
    looks_chart,
    real_table,
    summarize,
)
from atsp.grover.solver import threshold

TOY = load_matrix(TOY_MATRIX_PATH)
REAL_4 = load_matrix(PHNOM_PENH_MATRIX_PATH)[:4, :4]  # the first four real places


def test_summarize_known_answer():
    row = summarize(
        "x", {(1, 2, 3): 50, (3, 2, 1): 25, (1, 3, 2): 5}, 100, TOY, 13, seconds=0
    )
    assert (row["best_route"], row["best_km"], row["gap_percent"]) == (
        "0-1-2-3-0",
        10,
        0,
    )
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
    assert (all_tours["best_km"], all_tours["gap_percent"], all_tours["looks"]) == (
        10,
        0,
        6,
    )
    assert stops_early["looks"] == pytest.approx(7 / 3)


def test_grover_needs_fewer_looks_than_brute_force_on_real_places():
    table = comparison(REAL_4, threshold(REAL_4)).set_index("method")
    grover = table.loc["Grover, 6 valid tours"]
    assert (
        grover["oracle_calls"],
        grover["valid_rate_percent"],
        grover["gap_percent"],
    ) == (1, 100, 0)
    assert grover["looks"] < table.loc["Brute force", "looks"] == 6
    assert table.loc["Grover, all 64 bitstrings", "oracle_calls"] == 6


def test_brute_force_success_matches_counting_every_choice():
    for looks in range(10):
        choices = list(
            combinations(range(8), min(looks + 1, 8))
        )  # tours checked plus the guess
        hits = sum(0 in choice for choice in choices)  # tour 0 is the good one
        assert brute_force_success(looks, 8) == pytest.approx(hits / len(choices))


def test_grover_beats_brute_force_after_the_same_looks():
    table = real_table(REAL_4, max_calls=1)
    assert table["grover"][0] == pytest.approx(
        table["brute_force"][0]
    )  # no look: a guess
    assert table["grover"][1] > table["brute_force"][1] == pytest.approx(3 / 6)


def test_growth_table_and_chart():
    table = growth_table(REAL_4, largest_n=12)
    assert list(table["brute_force"]) == [factorial(n - 1) for n in range(4, 13)]
    assert table["grover_simulated"][0] == pytest.approx(
        table["grover"][0]
    )  # simulated n = 4
    assert table["grover_simulated"][1:].isna().all()  # larger n: formula only
    assert (table["grover"] < table["brute_force_stops_at_K"]).all()
    assert table["grover"].iloc[-1] == pytest.approx(
        pi / 2 * sqrt(factorial(11)), rel=0.001
    )
    looks_chart(real_table(REAL_4, max_calls=2), table, 6)  # draws without error
