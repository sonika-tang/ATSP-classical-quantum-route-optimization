"""Tests for atsp.eval.queries: the classical strategy, and looks as n grows."""

from itertools import combinations
from math import factorial, pi, sqrt

import pytest

from atsp.core import PHNOM_PENH_MATRIX_PATH, load_matrix
from atsp.eval.queries import brute_force_success, growth_table, real_table

REAL_4 = load_matrix(PHNOM_PENH_MATRIX_PATH)[:4, :4]  # the first four real places


def test_brute_force_success_matches_counting_every_choice():
    for looks in range(10):
        choices = list(combinations(range(8), min(looks + 1, 8)))  # tours checked plus the guess
        hits = sum(0 in choice for choice in choices)  # tour 0 is the good one
        assert brute_force_success(looks, 8) == pytest.approx(hits / len(choices))


def test_grover_beats_brute_force_after_the_same_looks():
    table = real_table(REAL_4, max_calls=1)
    assert table["grover"][0] == pytest.approx(table["brute_force"][0])  # no look: a guess
    assert table["grover"][1] > table["brute_force"][1] == pytest.approx(3 / 6)


def test_growth_table():
    table = growth_table(REAL_4, largest_n=12)
    assert list(table["brute_force"]) == [factorial(n - 1) for n in range(4, 13)]
    assert table["grover_simulated"][0] == pytest.approx(table["grover"][0])  # simulated n = 4
    assert table["grover_simulated"][1:].isna().all()  # larger n: formula only
    assert (table["grover"] < table["brute_force_stops_at_K"]).all()
    assert table["grover"].iloc[-1] == pytest.approx(pi / 2 * sqrt(factorial(11)), rel=0.001)
