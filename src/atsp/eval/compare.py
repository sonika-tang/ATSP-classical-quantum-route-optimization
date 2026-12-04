"""Brute force vs Grover on the real data, measured the same way. QAOA is added later.

1 look = working out the cost of one tour. An oracle call works it out and undoes it, so it counts as
2 looks; checking the measured tour is 1 more look, and Grover is repeated if that tour is not <= K.

Saves two files to present:
    results/brute_force_vs_grover.csv   one row per method: looks, success, best route, time, gates
    results/looks.png                   left: chance of the shortest tour after the same number of looks
                                        right: looks needed as the number of places n grows

Run with:  python -m atsp.eval.compare     (~1.5 min)
"""

from collections.abc import Mapping
from math import factorial
from time import perf_counter

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from qiskit import QuantumCircuit

from atsp.bruteforce import solve_brute_force
from atsp.core import PHNOM_PENH_MATRIX_PATH, RESULTS_DIR, Tour, load_matrix, tour_cost
from atsp.eval.metrics import optimality_gap, valid_tour_rate
from atsp.grover.oracle import COST_TOLERANCE, good_tours
from atsp.grover.solver import (
    SHOTS,
    fastest_method,
    found_tours,
    optimal_iterations,
    route_text,
    run_circuit,
    success_by_calls,
    theory_success,
    threshold,
    threshold_search,
    transpiled_resources,
)

COMPARISON_CSV = RESULTS_DIR / "brute_force_vs_grover.csv"
LOOKS_PNG = RESULTS_DIR / "looks.png"
BLUE, ORANGE, GRAY, INK, MUTED, GRID = (
    "#257de0",
    "#f47230",
    "#8a8a8a",
    "#191919",
    "#666666",
    "#e7e7e7",
)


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
    good = sum(
        count
        for tour, count in tour_counts.items()
        if costs[tour] <= K + COST_TOLERANCE
    )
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
    row = summarize("Brute force", {best_tour: 1}, 1, matrix, K, seconds) | {
        "looks": len(results)
    }
    return [row, {"method": "Brute force, stops at K (average)", "looks": stop_early}]


def grover_row(matrix: np.ndarray, K: float, valid_only: bool) -> dict:
    """Grover over the valid tours, or over all bitstrings."""
    n = len(matrix)
    start = perf_counter()
    circuit, calls = threshold_search(matrix, K, valid_only)
    counts = found_tours(run_circuit(circuit, method=fastest_method(valid_only)), n)
    seconds = perf_counter() - start
    space = (
        f"{factorial(n - 1)} valid tours"
        if valid_only
        else f"all {4 ** (n - 1)} bitstrings"
    )
    unmeasured = circuit.remove_final_measurements(inplace=False)
    row = summarize(f"Grover, {space}", counts, SHOTS, matrix, K, seconds, unmeasured)
    return row | {
        "oracle_calls": calls,
        "looks": grover_looks(calls, row["success_probability"]),
    }


def comparison(matrix: np.ndarray, K: float) -> pd.DataFrame:
    """One row per method."""
    grover = [grover_row(matrix, K, valid_only) for valid_only in (False, True)]
    table = pd.DataFrame(brute_force_rows(matrix, K) + grover)
    first = ["method", "oracle_calls", "looks", "success_probability"]
    return table[first + [column for column in table if column not in first]]


# ---------------------------------------------------------------- looks: the metric Grover wins


def brute_force_success(looks: int, num_tours: int) -> float:
    """Best classical chance of naming the one good tour: check `looks` tours, then guess."""
    return min(looks + 1, num_tours) / num_tours


def real_table(matrix: np.ndarray, max_calls: int = 5) -> pd.DataFrame:
    """Real data, K = the shortest tour: chance of the shortest tour for Grover (real circuit, exact)
    and for brute force after the same number of looks."""
    num_tours = factorial(len(matrix) - 1)
    grover = success_by_calls(matrix, threshold(matrix), max_calls)
    return pd.DataFrame(
        {
            "oracle_calls": calls,
            "looks": 2 * calls,
            "grover": success,
            "brute_force": brute_force_success(2 * calls, num_tours),
        }
        for calls, success in enumerate(grover)
    )


def growth_table(matrix: np.ndarray, largest_n: int = 15) -> pd.DataFrame:
    """Average looks to find the one shortest tour as n grows: brute force (N+1)/2 and N, Grover
    (2r+1)/p with r = floor(pi/4 theta), p = sin^2((2r+1) theta), sin theta = 1/sqrt(N). Where the real
    circuit can be simulated (the first 4 and all 5 places), also Grover simulated."""
    rows = []
    for n in range(4, largest_n + 1):
        tours = factorial(n - 1)
        calls = optimal_iterations(1, tours)
        row = {
            "n": n,
            "brute_force": tours,
            "brute_force_stops_at_K": classical_looks(1, tours),
            "grover_calls": calls,
            "grover": grover_looks(calls, theory_success(1, tours, calls)),
        }
        if n <= len(matrix):
            places = matrix[:n, :n]
            row["grover_simulated"] = grover_looks(
                calls, success_by_calls(places, threshold(places), calls)[-1]
            )
        rows.append(row)
    return pd.DataFrame(rows)


def tidy(axes: Axes, legend: str | None = "best", grid: str = "y") -> None:
    """The look of every chart: light grid, no top/right frame, legend without a box."""
    axes.grid(axis=grid, color=GRID, linewidth=1)
    axes.set_axisbelow(True)
    axes.spines[["top", "right"]].set_visible(False)
    if legend:
        axes.legend(frameon=False, loc=legend)


def looks_chart(real: pd.DataFrame, growth: pd.DataFrame, num_tours: int) -> Figure:
    figure = Figure(figsize=(13, 5), facecolor="white")
    left, right = figure.subplots(1, 2)
    dots = {
        "marker": "o",
        "markersize": 8,
        "markeredgecolor": "white",
        "markeredgewidth": 2,
    }

    looks = np.arange(num_tours)
    left.plot(
        looks,
        (looks + 1) / num_tours,
        color=GRAY,
        linewidth=2,
        label="brute force: check tours, then guess",
    )
    left.plot(
        real["looks"],
        real["grover"],
        color=BLUE,
        linewidth=2,
        **dots,
        label="Grover, real circuit",
    )
    best = real.loc[real["grover"].idxmax()]
    left.annotate(
        f"{best['grover']:.0%} after {best['looks']:.0f} looks\n(brute force: {best['brute_force']:.0%})",
        (best["looks"], best["grover"]),
        xytext=(70, 0),
        textcoords="offset points",
        va="top",
        color=INK,
        arrowprops={"arrowstyle": "-", "color": MUTED},
    )
    left.set(
        xlabel="looks (tour costs worked out)",
        ylabel="chance of naming the shortest tour",
        ylim=(0, 1.05),
        title=f"Real data, 1 good tour of {num_tours}: Grover is sure after 6 looks",
    )

    right.plot(
        growth["n"],
        growth["brute_force_stops_at_K"],
        color=GRAY,
        linewidth=2,
        label="brute force, stops at the good tour: (N+1)/2",
    )
    right.plot(
        growth["n"],
        growth["grover"],
        color=BLUE,
        linewidth=2,
        label="Grover: (2r+1)/p, formula",
    )
    right.plot(
        growth["n"],
        growth["grover_simulated"],
        color=BLUE,
        linestyle="none",
        **dots,
        label="Grover: simulated with the real circuit",
    )
    last = growth.iloc[-1]
    for column in ("brute_force_stops_at_K", "grover"):
        right.annotate(
            f"{last[column]:,.0f}",
            (last["n"], last[column]),
            xytext=(-8, 6),
            textcoords="offset points",
            ha="right",
            color=INK,
        )
    right.set(
        xlabel="number of places n (N = (n-1)! tours)",
        ylabel="average looks (log scale)",
        yscale="log",
        ylim=(1, 1e12),
        xticks=growth["n"],
        title="The gap grows with n: about √N against N/2",
    )
    tidy(left, "lower right")
    tidy(right, "upper left")
    figure.tight_layout()
    return figure


def main() -> None:
    """Save results/brute_force_vs_grover.csv and results/looks.png. K = the brute-force optimum."""
    matrix = load_matrix(PHNOM_PENH_MATRIX_PATH)
    K = threshold(matrix)
    table = comparison(matrix, K)
    table.to_csv(COMPARISON_CSV, index=False, float_format="%.6g")
    print(f"Real data, K = {K:.3f} km (brute force)\n{table.to_string(index=False)}")

    real, growth = real_table(matrix), growth_table(matrix)
    print(real.to_string(index=False, float_format="%.4f"))
    print(growth.to_string(index=False, float_format="{:,.2f}".format))
    looks_chart(real, growth, factorial(len(matrix) - 1)).savefig(LOOKS_PNG, dpi=150)
    print("Saved:", COMPARISON_CSV, LOOKS_PNG)


if __name__ == "__main__":
    main()
