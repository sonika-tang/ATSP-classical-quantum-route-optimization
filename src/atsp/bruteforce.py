"""Exact classical solver: check every tour (core.all_tours + core.tour_cost) and return
the optimal tour and its cost. This is the reference answer the quantum solvers are compared against."""


import csv
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from atsp.core import (
    PHNOM_PENH_MATRIX_PATH,
    RESULTS_DIR,
    START,
    all_tours,
    load_matrix,
    is_valid_tour,
    tour_cost,
    check_matrix,
    Tour
)

CSV_COLUMNS = ["rank", "route", "route_indices", "distance"]

def solve_brute_force(matrix: np.ndarray):
    """
    Find the shortest route by checking every possible tour.

    Args:
        matrix: Directed distance matrix.

    Returns:
        best_tour: The shortest visiting order.
        best_cost: Total distance of the shortest route.
        all_results: All routes and their distances.
    """

    # 1. Convert input into a NumPy array
    matrix = np.asarray(matrix, dtype=float)

    # 2. Validate the distance matrix
    check_matrix(matrix)

    # 3. Generate every possible tour
    n = matrix.shape[0]
    tours = all_tours(n)

    # 4. Calculate the distance of every tour
    all_results = []

    for tour in tours:
        cost = tour_cost(tour, matrix)

        all_results.append((tour, cost))

    # 5. Find the route with the minimum distance
    best_tour, best_cost = min(
        all_results,
        key=lambda result: result[1]
    )

    # 6. Return all results and the best route
    return best_tour, best_cost, all_results


def save_results_csv(
    all_results: Sequence[tuple[Tour, float]],
    output_path: str | Path,
    location_names: Sequence[str] | None = None,
    decimals: int = 6,
) -> Path:
    """
    Save every evaluated route to a CSV file, shortest route first.

    Args:
        all_results: The (tour, cost) pairs returned by solve_brute_force().
        output_path: Where to write the CSV. Missing folders are created.
        location_names: Optional names for cities 0..n-1, e.g. ["A", "B", "C", "D"].
            Without names, the route column shows the city numbers.
        decimals: Distances are rounded to this many decimals when written, which removes
            float noise such as 44.650999999999996 (sorting uses the exact values).

    Returns:
        The path of the saved CSV file.

    Raises:
        ValueError: If all_results is empty, contains an invalid tour, mixes
            tours of different sizes, or location_names has the wrong length.

    CSV columns:
        rank:          1 = shortest route.
        route:         Readable route with the start city at both ends, e.g. A -> B -> C -> D -> A.
        route_indices: The same route as city numbers, e.g. 0-1-2-3-0.
        distance:      Total route distance (taken from all_results, not recomputed), rounded.
    """

    # 1. Validate the results
    if not all_results:
        raise ValueError("all_results is empty: there are no routes to save.")

    n = len(all_results[0][0]) + 1  # tours leave out the start city
    for tour, cost in all_results:
        if not is_valid_tour(tour, n):
            raise ValueError(f"{tuple(tour)} is not a valid tour for n = {n} locations.")

    # 2. Validate the location names
    if location_names is None:
        names = [str(city) for city in range(n)]
    else:
        names = [str(name) for name in location_names]
        if len(names) != n:
            raise ValueError(
                f"Expected {n} location names, got {len(names)}: {names}."
            )

    # 3. Sort by distance (ties keep a fixed order by tour)
    sorted_results = sorted(
        all_results,
        key=lambda result: (result[1], tuple(result[0]))
    )

    # 4. Create the output folder if needed
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 5. Write one row per route
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(CSV_COLUMNS)

        for rank, (tour, cost) in enumerate(sorted_results, start=1):
            route = [START, *tour, START]  # e.g. [0, 1, 2, 3, 0]
            writer.writerow([
                rank,
                " -> ".join(names[city] for city in route),
                "-".join(str(city) for city in route),
                round(float(cost), decimals),
            ])

    return output_path


REAL_RESULTS_PATH = RESULTS_DIR / "brute_force_real.csv"


def matrix_labels(path: str | Path) -> list[str]:
    """Location names of a matrix CSV, in row/column order (load_matrix checks rows == columns)."""
    return [str(label) for label in pd.read_csv(path, index_col=0, encoding="utf-8").index]


def main() -> None:
    """Solve the real Phnom Penh matrix and save all routes to results/brute_force_real.csv.

    Run with:  python -m atsp.bruteforce
    """
    matrix = load_matrix(PHNOM_PENH_MATRIX_PATH)
    names = matrix_labels(PHNOM_PENH_MATRIX_PATH)

    best_tour, best_cost, all_results = solve_brute_force(matrix)
    csv_path = save_results_csv(all_results, REAL_RESULTS_PATH, names)

    best_route = [START, *best_tour, START]
    print(f"Locations: {len(names)}  |  routes evaluated: {len(all_results)}")
    print("Best route:", " -> ".join(names[city] for city in best_route))
    print(f"Minimum distance: {best_cost:.3f} km")
    print("Saved all routes to:", csv_path)


if __name__ == "__main__":
    main()