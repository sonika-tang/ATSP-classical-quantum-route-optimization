"""Looks at the cost function: the metric where Grover beats brute force, and how it grows with n.

1 look = working out the cost of one tour. An oracle call works it out and undoes it, so it counts as
2 looks, and checking the measured tour is 1 more. N = (n-1)! is the number of tours.

Left chart, real data (measured): chance of naming the shortest tour after q looks.
    Grover        the real circuit, simulated with 0, 1, 2, ... oracle calls
    brute force   check q tours, then guess one of the rest: (q + 1) / N   (README [8], [9])

Right chart, n grows: average looks until the shortest tour is found.
    brute force   N looks
    Grover        (2r + 1) / p looks, with r = floor(pi / (4 theta)) oracle calls, success chance
                  p = sin^2((2r + 1) theta) and sin(theta) = 1 / sqrt(N)   (README [1], [2])
    The lines are these formulas. The dots are simulated with the real circuit on the real distances:
    n = 4 (the first four places) and n = 5. From n = 6 it needs about 33 qubits: too many to simulate.
"""

from math import factorial
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from atsp.core import PHNOM_PENH_MATRIX_PATH, RESULTS_DIR, load_matrix
from atsp.eval.compare import classical_looks, grover_looks
from atsp.grover.solver import optimal_iterations, success_by_calls, theory_success, threshold

BLUE, GRAY, INK, GRID = "#257de0", "#8a8a8a", "#191919", "#e7e7e7"


def brute_force_success(looks: int, num_tours: int) -> float:
    """Best classical chance of naming the one good tour: check `looks` tours, then guess."""
    return min(looks + 1, num_tours) / num_tours


def real_table(matrix: np.ndarray, max_calls: int = 5) -> pd.DataFrame:
    """Real data, K = the shortest tour: success of Grover and of brute force after the same looks."""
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
    """Average looks as n grows (formulas), and `grover_simulated` where the circuit can be simulated."""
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
            success = success_by_calls(places, threshold(places), calls)[-1]
            row["grover_simulated"] = grover_looks(calls, success)
        rows.append(row)
    return pd.DataFrame(rows)


def save_chart(real: pd.DataFrame, growth: pd.DataFrame, num_tours: int, path: Path) -> None:
    figure = Figure(figsize=(12, 4.6), facecolor="white")
    left, right = figure.subplots(1, 2)
    dots = {"marker": "o", "markersize": 8, "markeredgecolor": "white", "markeredgewidth": 2}

    looks = np.arange(num_tours)
    left.plot(looks, (looks + 1) / num_tours, color=GRAY, linewidth=2, label="brute force: check, then guess")
    left.plot(real["looks"], real["grover"], color=BLUE, linewidth=2, **dots, label="Grover, real circuit")
    best = real.loc[real["grover"].idxmax()]
    left.text(
        best["looks"] + 2.8, 0.93, color=INK, va="center",
        s=f"{best['grover']:.0%} after {best['looks']:.0f} looks\n(brute force {best['brute_force']:.0%})",
    )
    left.set(xlabel="looks", ylabel="chance of naming the shortest tour", ylim=(0, 1.05),
             title=f"Real data: one good tour of {num_tours}")

    right.plot(growth["n"], growth["brute_force"], color=GRAY, linewidth=2, label="brute force: (n-1)!")
    right.plot(growth["n"], growth["grover"], color=BLUE, linewidth=2, label="Grover: formula")
    right.plot(growth["n"], growth["grover_simulated"], color=BLUE, linestyle="none", **dots,
               label="Grover: simulated, real circuit")
    last = growth.iloc[-1]
    for column in ("brute_force", "grover"):
        right.annotate(f"{last[column]:,.0f}", (last["n"], last[column]), xytext=(-8, 4),
                       textcoords="offset points", ha="right", va="bottom", color=INK)
    right.set(xlabel="number of places n", ylabel="looks (log scale)", yscale="log",
              ylim=(1, 1e13), xticks=growth["n"], title="Looks needed to find the shortest tour as n grows")

    for axes, place in ((left, "lower right"), (right, "upper left")):
        axes.grid(axis="y", color=GRID, linewidth=1)
        axes.set_axisbelow(True)
        axes.spines[["top", "right"]].set_visible(False)
        axes.legend(frameon=False, loc=place)
    figure.tight_layout()
    figure.savefig(path, dpi=150)


def main() -> None:
    """Save results/looks_real.csv, results/looks_by_n.csv and the chart results/looks.png.

    Run with:  python -m atsp.eval.queries
    """
    matrix = load_matrix(PHNOM_PENH_MATRIX_PATH)
    real, growth = real_table(matrix), growth_table(matrix)
    real.to_csv(RESULTS_DIR / "looks_real.csv", index=False, float_format="%.4f")
    growth.to_csv(RESULTS_DIR / "looks_by_n.csv", index=False, float_format="%.10g")
    save_chart(real, growth, factorial(len(matrix) - 1), RESULTS_DIR / "looks.png")
    print(real.to_string(index=False, float_format="%.4f"))
    print(growth.to_string(index=False, float_format="{:,.2f}".format))


if __name__ == "__main__":
    main()
