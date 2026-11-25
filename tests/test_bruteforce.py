"""Tests for atsp.bruteforce: the toy matrix must give tour (1, 2, 3) with cost 10."""

import csv

import numpy as np
import pytest

from atsp.core import (
    TOY_MATRIX_PATH,
    load_matrix,
    tour_cost
)

from atsp.bruteforce import save_results_csv, solve_brute_force

TOY_NAMES = ["A", "B", "C", "D"]


@pytest.fixture
def toy_matrix():
    return load_matrix(TOY_MATRIX_PATH)


@pytest.fixture
def toy_results(toy_matrix):
    best_tour, best_cost, all_results = solve_brute_force(toy_matrix)
    return all_results


@pytest.fixture
def toy_csv_rows(toy_results, tmp_path):
    """Save the toy results with names A-D and read the rows back."""
    path = save_results_csv(toy_results, tmp_path / "toy.csv", TOY_NAMES)
    with open(path, encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def test_brute_force_finds_optimum(toy_matrix):

    best_tour, best_cost, all_results = solve_brute_force(
        toy_matrix
    )

    assert best_tour == (1, 2, 3)
    assert best_cost == 10.0


def test_brute_force_checks_all_six_routes(toy_matrix):

    best_tour, best_cost, all_results = solve_brute_force(
        toy_matrix
    )

    assert len(all_results) == 6


def test_all_routes_have_correct_cost(toy_matrix):

    best_tour, best_cost, all_results = solve_brute_force(
        toy_matrix
    )

    for tour, cost in all_results:
        assert cost == tour_cost(tour, toy_matrix)


def test_best_route_has_minimum_cost(toy_matrix):

    best_tour, best_cost, all_results = solve_brute_force(
        toy_matrix
    )

    expected_minimum = min(
        cost for tour, cost in all_results
    )

    assert best_cost == expected_minimum


# ----- save_results_csv -----

def test_csv_file_is_created(toy_results, tmp_path):
    path = save_results_csv(toy_results, tmp_path / "toy.csv", TOY_NAMES)

    assert path == tmp_path / "toy.csv"
    assert path.is_file()

    with open(path, encoding="utf-8", newline="") as file:
        header = next(csv.reader(file))
    assert header == ["rank", "route", "route_indices", "distance"]


def test_csv_saves_all_six_routes(toy_csv_rows):
    assert len(toy_csv_rows) == 6


def test_csv_is_sorted_by_distance(toy_csv_rows):
    distances = [float(row["distance"]) for row in toy_csv_rows]
    ranks = [int(row["rank"]) for row in toy_csv_rows]

    assert distances == sorted(distances)
    assert ranks == [1, 2, 3, 4, 5, 6]


def test_csv_first_route_is_optimum(toy_csv_rows):
    first = toy_csv_rows[0]

    assert first["route"] == "A -> B -> C -> D -> A"
    assert float(first["distance"]) == 10.0


def test_csv_has_all_expected_toy_distances(toy_csv_rows):
    expected = {
        "A -> B -> C -> D -> A": 10.0,
        "A -> B -> D -> C -> A": 16.0,
        "A -> C -> B -> D -> A": 16.0,
        "A -> C -> D -> B -> A": 15.0,
        "A -> D -> B -> C -> A": 16.0,
        "A -> D -> C -> B -> A": 13.0,
    }
    saved = {row["route"]: float(row["distance"]) for row in toy_csv_rows}

    assert saved == expected


def test_csv_route_indices_match_names(toy_csv_rows):
    for row in toy_csv_rows:
        indices = [int(city) for city in row["route_indices"].split("-")]
        names = row["route"].split(" -> ")

        assert indices[0] == indices[-1] == 0
        assert names == [TOY_NAMES[i] for i in indices]

    assert toy_csv_rows[0]["route_indices"] == "0-1-2-3-0"


def test_csv_without_names_uses_city_numbers(toy_results, tmp_path):
    path = save_results_csv(toy_results, tmp_path / "toy.csv")
    with open(path, encoding="utf-8", newline="") as file:
        first = next(csv.DictReader(file))

    assert first["route"] == "0 -> 1 -> 2 -> 3 -> 0"


def test_csv_creates_missing_folders(toy_results, tmp_path):
    path = tmp_path / "new" / "nested" / "toy.csv"

    saved = save_results_csv(toy_results, path, TOY_NAMES)

    assert saved.is_file()


def test_csv_rejects_empty_results(tmp_path):
    path = tmp_path / "empty.csv"

    with pytest.raises(ValueError, match="empty"):
        save_results_csv([], path)

    assert not path.exists()


def test_csv_rejects_wrong_number_of_names(toy_results, tmp_path):
    with pytest.raises(ValueError, match="location names"):
        save_results_csv(toy_results, tmp_path / "toy.csv", ["A", "B", "C"])


def test_csv_rejects_invalid_tour(tmp_path):
    bad_results = [((1, 2, 3), 10.0), ((1, 1, 3), 12.0)]

    with pytest.raises(ValueError, match="not a valid tour"):
        save_results_csv(bad_results, tmp_path / "bad.csv")