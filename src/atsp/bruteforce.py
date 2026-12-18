"""Exact classical solver: check every tour (core.all_tours + core.tour_cost) and return
the optimal tour and its cost. This is the reference answer the quantum solvers are compared against."""

import csv
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from atsp.core import (
    START,
    Tour,
    all_tours,
    check_matrix,
    is_valid_tour,
    tour_cost,
)

CSV_COLUMNS = ["rank", "route", "route_indices", "distance"]


def solve_brute_force(
    matrix: np.ndarray,
) -> tuple[Tour, float, list[tuple[Tour, float]]]:
    """The shortest tour, its cost, and (tour, cost) for all (n-1)! tours.

    all_results is in the fixed order of core.all_tours; on a tie the first of those tours is
    returned as best_tour. Raises ValueError for an invalid matrix (core.check_matrix).
    """
    matrix = np.asarray(matrix, dtype=float)
    check_matrix(matrix)
    all_results = [(tour, tour_cost(tour, matrix)) for tour in all_tours(len(matrix))]
    best_tour, best_cost = min(all_results, key=lambda result: result[1])
    return best_tour, best_cost, all_results


def save_results_csv(
    all_results: Sequence[tuple[Tour, float]],
    output_path: str | Path,
    location_names: Sequence[str] | None = None,
) -> Path:
    """
    Save every evaluated route to a CSV file, shortest route first.

    Args:
        all_results: The (tour, cost) pairs returned by solve_brute_force().
        output_path: Where to write the CSV. Missing folders are created.
        location_names: Optional names for cities 0..n-1, e.g. ["A", "B", "C", "D"].
            Without names, the route column shows the city numbers.

    Returns:
        The path of the saved CSV file.

    Raises:
        ValueError: If all_results is empty, contains an invalid tour, mixes
            tours of different sizes, or location_names has the wrong length.

    CSV columns:
        rank:          1 = shortest route.
        route:         Readable route with the start city at both ends, e.g. A -> B -> C -> D -> A.
        route_indices: The same route as city numbers, e.g. 0-1-2-3-0.
        distance:      Total route distance (taken from all_results, not recomputed).
    """

    if not all_results:
        raise ValueError("all_results is empty: there are no routes to save.")

    n = len(all_results[0][0]) + 1  # tours leave out the start city
    for tour, cost in all_results:
        if not is_valid_tour(tour, n):
            raise ValueError(
                f"{tuple(tour)} is not a valid tour for n = {n} locations."
            )

    if location_names is None:
        names = [str(city) for city in range(n)]
    else:
        names = [str(name) for name in location_names]
        if len(names) != n:
            raise ValueError(f"Expected {n} location names, got {len(names)}: {names}.")

    # Ties keep a fixed order (by tour), so the CSV is reproducible.
    sorted_results = sorted(
        all_results, key=lambda result: (result[1], tuple(result[0]))
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(CSV_COLUMNS)

        for rank, (tour, cost) in enumerate(sorted_results, start=1):
            route = [START, *tour, START]  # e.g. [0, 1, 2, 3, 0]
            writer.writerow(
                [
                    rank,
                    " -> ".join(names[city] for city in route),
                    "-".join(str(city) for city in route),
                    float(cost),
                ]
            )

    return output_path
