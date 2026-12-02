"""Brute force and Grover on the real data, scored with the same metrics. QAOA is added later.

`looks` counts how often a tour's cost is worked out. An oracle call works it out and undoes it, so
it counts as 2 looks. The measured tour is checked (1 look) and Grover is repeated if it is not <= K.
"""

from collections.abc import Mapping
from math import factorial
from time import perf_counter

import numpy as np
import pandas as pd
from qiskit import QuantumCircuit

from atsp.bruteforce import solve_brute_force
from atsp.core import PHNOM_PENH_MATRIX_PATH, RESULTS_DIR, Tour, load_matrix, tour_cost
from atsp.eval.metrics import optimality_gap, valid_tour_rate
from atsp.grover.oracle import COST_TOLERANCE, good_tours
from atsp.grover.solver import (
    SHOTS,
    found_tours,
    route_text,
    run_circuit,
    threshold,
    threshold_search,
    transpiled_resources,
)

COMPARISON_CSV = RESULTS_DIR / "brute_force_vs_grover.csv"


def classical_looks(num_good: int, num_tours: int) -> float:
    """Average looks if brute force stops at the first good tour (tours in random order)."""
    return (num_tours + 1) / (num_good + 1)


def grover_looks(calls: int, success: float) -> float:
    """Average looks until Grover has found and checked a good tour."""
    return (2 * calls + 1) / success


def summarize(
    method: str,
    tour_counts: Mapping[Tour, int],
    shots: int,
    matrix: np.ndarray,
    K: float,
    seconds: float,
    circuit: QuantumCircuit | None = None,
) -> dict:
    """One row from the shots per valid tour (invalid shots are only counted in `shots`)."""
    optimum = solve_brute_force(matrix)[1]
    costs = {tour: tour_cost(tour, matrix) for tour in tour_counts}
    good = sum(count for tour, count in tour_counts.items() if costs[tour] <= K + COST_TOLERANCE)
    row = {"method": method}
    if costs:
        best = min(costs, key=costs.get)
        row |= {"best_route": route_text(best), "best_km": costs[best]}
        row["gap_percent"] = optimality_gap(max(costs[best], optimum), optimum)
    row["valid_rate_percent"] = valid_tour_rate(sum(tour_counts.values()), shots)
    row["success_probability"] = good / shots
    row["seconds"] = seconds
    if circuit is not None:
        row |= transpiled_resources(circuit)
    return row


def brute_force_rows(matrix: np.ndarray, K: float) -> list[dict]:
    """Brute force as we run it (all tours), and if it stopped at the first tour <= K."""
    start = perf_counter()
    best_tour, _, results = solve_brute_force(matrix)
    seconds = perf_counter() - start
    stop_early = classical_looks(len(good_tours(matrix, K)), len(results))
    row = summarize("Brute force", {best_tour: 1}, 1, matrix, K, seconds) | {"looks": len(results)}
    return [row, {"method": "Brute force, stops at K (average)", "looks": stop_early}]


def grover_row(matrix: np.ndarray, K: float, valid_only: bool) -> dict:
    """Grover over the valid tours, or over all bitstrings."""
    n = len(matrix)
    start = perf_counter()
    circuit, calls = threshold_search(matrix, K, valid_only)
    counts = found_tours(run_circuit(circuit), n)
    seconds = perf_counter() - start
    space = f"{factorial(n - 1)} valid tours" if valid_only else f"all {4 ** (n - 1)} bitstrings"
    unmeasured = circuit.remove_final_measurements(inplace=False)
    row = summarize(f"Grover, {space}", counts, SHOTS, matrix, K, seconds, unmeasured)
    return row | {"oracle_calls": calls, "looks": grover_looks(calls, row["success_probability"])}


def comparison(matrix: np.ndarray, K: float) -> pd.DataFrame:
    """One row per method."""
    grover = [grover_row(matrix, K, valid_only) for valid_only in (False, True)]
    table = pd.DataFrame(brute_force_rows(matrix, K) + grover)
    first = ["method", "oracle_calls", "looks", "success_probability"]
    return table[first + [column for column in table if column not in first]]


def main() -> None:
    """Save results/brute_force_vs_grover.csv. K is the brute-force optimum, the hardest threshold.

    Run with:  python -m atsp.eval.compare
    """
    matrix = load_matrix(PHNOM_PENH_MATRIX_PATH)
    K = threshold(matrix)
    table = comparison(matrix, K)
    table.to_csv(COMPARISON_CSV, index=False, float_format="%.6g")
    print(f"Real data, K = {K:.3f} km (brute force)\n{table.to_string(index=False)}")


if __name__ == "__main__":
    main()
