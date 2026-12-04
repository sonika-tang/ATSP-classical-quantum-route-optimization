"""The three figures of QAOA benchmark v2 (Matplotlib, PNG, one chart per figure).

    1_optimizer_performance.png     COBYLA vs SPSA vs Adam: exact P(optimal) at the best
                                    candidate of every Stage B Aer run, p = 1 and p = 2
    2_optimization_convergence.png  median best-candidate exact P(optimal) at 100 / 250 / 500 /
                                    1,000 executions, p = 2, Aer
    3_simulator_runtime.png         median time per Stage B run, Aer vs Reference, p = 1 and 2

All three use I1 only (the Phnom Penh OSRM matrix). Each PNG has a CSV next to it with
exactly the numbers that were plotted. Only completed, sealed benchmark run records are used
(never the pilot); a figure without data is skipped (and reported), never filled with
placeholder values. Called by benchmark_v2_analysis.analyze().
"""

import math
from pathlib import Path
from typing import Any

import numpy as np

from atsp.experiments import optimizer_simulator_benchmark_v2 as bench
from atsp.experiments.benchmark_v2_analysis import (
    NATIVE_POINT,
    PRIMARY_POINT,
    SIMULATOR_LABELS,
    completed,
    exact,
    runtime,
    stage_b,
    write_csv,
)

# Reference palette (dataviz skill): first three categorical slots, validated all-pairs.
COLORS = {"COBYLA": "#257de0", "SPSA": "#f47230", "ADAM": "#00b894"}
SIMULATOR_COLORS = {bench.AER: "#257de0", bench.REFERENCE: "#f47230"}
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
DPI = 150

FIGURE_1 = "1_optimizer_performance"
FIGURE_2 = "2_optimization_convergence"
FIGURE_3 = "3_simulator_runtime"


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")  # files only, no window
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 10,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK_2,
            "axes.titlecolor": INK,
            "axes.titlesize": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "legend.frameon": False,
            "savefig.facecolor": "white",
        }
    )
    return plt


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    import matplotlib.pyplot as plt

    plt.close(fig)


# ----------------------------------------------------------------- figure 1


def figure_1_rows(config, records) -> list[dict]:
    """One row per completed Stage B Aer run (p = 1 and 2); zeros are kept."""
    rows = []
    for p in bench.DEPTHS:
        for r in completed(stage_b(records, p, bench.AER)):
            cand = exact(r, PRIMARY_POINT)
            rows.append(
                {
                    "run_id": r["run_id"],
                    "seed": r["seed"],
                    "optimizer": r["variant"],
                    "p": r["p"],
                    "exact_p_optimal_percent": 100 * cand["p_optimal"],
                    "returned_point_p_optimal_percent": 100
                    * exact(r, NATIVE_POINT)["p_optimal"],
                    "random_guess_percent": 100 * cand["uniform_p_optimal"],
                }
            )
    return rows


def figure_1(path: Path, rows: list[dict]) -> None:
    """Strip plot on a log axis; exact zeros are drawn on a separate '0' row below it."""
    plt = _pyplot()
    positive = [
        x["exact_p_optimal_percent"] for x in rows if x["exact_p_optimal_percent"] > 0
    ]
    guess = [x["random_guess_percent"] for x in rows]
    low = min(positive + guess)
    zero_row = 10 ** (math.floor(math.log10(low)) - 1)  # one decade below every value
    rng = np.random.default_rng(0)  # jitter only; deterministic

    fig, ax = plt.subplots(figsize=(8, 5))
    offsets = {1: -0.18, 2: 0.18}
    markers = {
        1: ("o", "none"),
        2: ("D", None),
    }  # p = 1 hollow circle, p = 2 filled diamond
    zeros_total = 0
    for i, optimizer in enumerate(bench.OPTIMIZERS):
        for p in bench.DEPTHS:
            values = np.array(
                [
                    x["exact_p_optimal_percent"]
                    for x in rows
                    if x["optimizer"] == optimizer and x["p"] == p
                ]
            )
            if values.size == 0:
                continue
            zeros = int(np.sum(values == 0))
            zeros_total += zeros
            shown = np.where(values > 0, values, zero_row)
            x = i + offsets[p] + rng.uniform(-0.07, 0.07, size=values.size)
            marker, face = markers[p]
            ax.scatter(
                x,
                shown,
                s=26,
                marker=marker,
                facecolors=face or COLORS[optimizer],
                edgecolors=COLORS[optimizer],
                linewidths=1.2,
                alpha=0.85,
                zorder=3,
            )
            median = float(np.median(values))
            if median > 0:
                ax.hlines(
                    median,
                    i + offsets[p] - 0.13,
                    i + offsets[p] + 0.13,
                    color=INK,
                    lw=2,
                    zorder=4,
                )
            if zeros:
                ax.annotate(
                    f"{zeros} at 0",
                    (i + offsets[p], zero_row),
                    xytext=(0, 7),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color=INK_2,
                )

    baseline = float(np.median(guess))
    ax.axhline(baseline, color=INK_2, ls="--", lw=1, zorder=2)
    ax.text(
        len(bench.OPTIMIZERS) - 0.5,
        baseline,
        " random guess",
        va="bottom",
        ha="right",
        fontsize=8,
        color=INK_2,
    )

    ax.set_yscale("log")
    top = max(positive) if positive else baseline
    if zeros_total:
        # exact zeros cannot sit on a log axis: they get their own shaded row labelled "0"
        ax.set_ylim(zero_row / 3, top * 3)
        ticks = [t for t in ax.get_yticks() if zero_row * 3 < t <= top * 3]
        ax.set_yticks([zero_row, *ticks])
        ax.set_yticklabels(["0"] + [f"{t:g}" for t in ticks])
        ax.axhspan(zero_row / 3, zero_row * 3, color=GRID, alpha=0.5, zorder=1, lw=0)
    else:
        ax.set_ylim(low / 3, top * 3)
    ax.set_xticks(range(len(bench.OPTIMIZERS)))
    ax.set_xticklabels(bench.OPTIMIZERS)
    ax.set_xlim(-0.6, len(bench.OPTIMIZERS) - 0.4)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Exact probability of the optimal tour (%, log scale)")
    ax.set_title(
        "Optimizer performance: exact P(optimal) at the best candidate\n"
        "(Phnom Penh I1, Aer, 10 seeds per optimizer and depth)"
    )

    from matplotlib.lines import Line2D

    handles = [
        Line2D(
            [],
            [],
            marker="o",
            ls="",
            markerfacecolor="none",
            markeredgecolor=INK_2,
            label="p = 1",
        ),
        Line2D([], [], marker="D", ls="", color=INK_2, label="p = 2"),
        Line2D([], [], color=INK, lw=2, label="median"),
        Line2D([], [], color=INK_2, ls="--", lw=1, label="random guess (uniform)"),
    ]
    ax.legend(
        handles=handles, loc="upper left", ncols=4, fontsize=8, bbox_to_anchor=(0, 1.0)
    )
    _save(fig, path)


# ----------------------------------------------------------------- figure 2


def figure_2_rows(config, records, p: int = 2) -> list[dict]:
    """Median best-candidate P(optimal) per checkpoint (Stage B, Aer, depth p)."""
    rows = []
    for optimizer in bench.OPTIMIZERS:
        runs = completed(stage_b(records, p, bench.AER, optimizer))
        for budget in config["budget"]["checkpoints"]:
            values = [
                100 * c["p_optimal"]
                for r in runs
                for c in r.get("checkpoints") or []
                if c["budget"] == budget and "p_optimal" in c
            ]
            if values:
                rows.append(
                    {
                        "optimizer": optimizer,
                        "p": p,
                        "budget_circuit_executions": budget,
                        "runs": len(values),
                        "median_best_so_far_p_optimal_percent": float(
                            np.median(values)
                        ),
                        "p25_percent": float(np.percentile(values, 25)),
                        "p75_percent": float(np.percentile(values, 75)),
                    }
                )
    return rows


def figure_2(path: Path, rows: list[dict], checkpoints: list[int]) -> None:
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(8, 5))
    markers = {"COBYLA": "o", "SPSA": "s", "ADAM": "^"}
    for optimizer in bench.OPTIMIZERS:
        mine = sorted(
            (x for x in rows if x["optimizer"] == optimizer),
            key=lambda x: x["budget_circuit_executions"],
        )
        if not mine:
            continue
        xs = [x["budget_circuit_executions"] for x in mine]
        ys = [x["median_best_so_far_p_optimal_percent"] for x in mine]
        ax.plot(
            xs,
            ys,
            marker=markers[optimizer],
            color=COLORS[optimizer],
            lw=2,
            ms=6,
            label=optimizer,
        )
        ax.annotate(
            f"{ys[-1]:.3g} %",
            (xs[-1], ys[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=COLORS[optimizer],
        )
    ax.set_xscale("log")
    ax.set_xticks(checkpoints)
    ax.set_xticklabels([f"{c:,}" for c in checkpoints])
    ax.minorticks_off()
    ax.set_xlim(checkpoints[0] * 0.85, checkpoints[-1] * 1.35)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Circuit executions used (budget checkpoint)")
    ax.set_ylabel("Median exact P(optimal) of best candidate so far (%)")
    ax.set_title(
        "Convergence at p = 2: best candidate within each budget\n"
        "(Phnom Penh I1, Aer, median of 10 seeds)"
    )
    ax.legend(loc="upper left")
    _save(fig, path)


# ----------------------------------------------------------------- figure 3


def figure_3_rows(records) -> list[dict]:
    rows = []
    for p in bench.DEPTHS:
        for simulator in bench.SIMULATORS:
            times = [
                runtime(r)
                for r in completed(records)
                if r["stage"] == "B" and r["simulator"] == simulator and r["p"] == p
            ]
            if times:
                rows.append(
                    {
                        "p": p,
                        "simulator": SIMULATOR_LABELS[simulator],
                        "runs": len(times),
                        "median_time_per_run_s": float(np.median(times)),
                        "p25_s": float(np.percentile(times, 25)),
                        "p75_s": float(np.percentile(times, 75)),
                    }
                )
    return rows


def figure_3(path: Path, rows: list[dict]) -> None:
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(7, 5))
    width = 0.36
    for j, simulator in enumerate(bench.SIMULATORS):
        label = SIMULATOR_LABELS[simulator]
        mine = [x for x in rows if x["simulator"] == label]
        xs = [bench.DEPTHS.index(x["p"]) + (j - 0.5) * width for x in mine]
        ys = [x["median_time_per_run_s"] for x in mine]
        bars = ax.bar(
            xs,
            ys,
            width=width * 0.95,
            color=SIMULATOR_COLORS[simulator],
            label=label,
            zorder=3,
        )
        ax.bar_label(
            bars,
            labels=[f"{y:,.0f} s" if y >= 10 else f"{y:.2g} s" for y in ys],
            padding=3,
            fontsize=9,
            color=INK,
        )
    ax.set_xticks(range(len(bench.DEPTHS)))
    ax.set_xticklabels([f"p = {p}" for p in bench.DEPTHS])
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, max(x["median_time_per_run_s"] for x in rows) * 1.15)
    ax.set_xlabel("QAOA depth")
    ax.set_ylabel("Median wall-clock time per run (seconds)")
    ax.set_title(
        "Simulator runtime: median time per run\n"
        "(Phnom Penh I1, 1,000 circuit executions + 8,192 shots, 30 runs per bar)"
    )
    ax.legend(loc="upper left")
    _save(fig, path)


# ------------------------------------------------------------------- entry


def write_figures(folder: Path, config: dict, records: list[dict]) -> dict[str, Any]:
    """Draw every figure that has data. Returns {name: png path | 'skipped: reason'}."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {}

    rows = figure_1_rows(config, records)
    write_csv(folder / f"{FIGURE_1}.csv", rows)
    if rows:
        figure_1(folder / f"{FIGURE_1}.png", rows)
        out[FIGURE_1] = str(folder / f"{FIGURE_1}.png")
    else:
        out[FIGURE_1] = "skipped: no completed Stage B Aer runs"

    checkpoints = list(config["budget"]["checkpoints"])
    rows = figure_2_rows(config, records)
    write_csv(folder / f"{FIGURE_2}.csv", rows)
    if rows:
        figure_2(folder / f"{FIGURE_2}.png", rows, checkpoints)
        out[FIGURE_2] = str(folder / f"{FIGURE_2}.png")
    else:
        out[FIGURE_2] = "skipped: no completed p = 2 Stage B Aer runs with checkpoints"

    rows = figure_3_rows(records)
    write_csv(folder / f"{FIGURE_3}.csv", rows)
    if rows:
        figure_3(folder / f"{FIGURE_3}.png", rows)
        out[FIGURE_3] = str(folder / f"{FIGURE_3}.png")
    else:
        out[FIGURE_3] = "skipped: no completed Stage B runs"
    return out
