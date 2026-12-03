"""PNG charts of the optimizer x simulator benchmark, drawn from the individual run records.

Called by optimizer_simulator_benchmark.analyze(); nothing here is typed in by hand. Every
value comes from a completed run record (runs/run_NNN.json) or from the frozen configuration
(the Brute Force optimum and the uniform-random valid-tour probability).

Encoding, the same in every chart:
- colour = optimizer (COBYLA blue, SPSA orange, Adam aqua; a colour-blind-safe set);
- marker = simulator (circle = Aer, triangle = Reference), so identity is never colour alone;
- one panel per QAOA depth p (depths are never mixed);
- one point per run, so every run is visible; a short dark line marks the mean;
- reference values (optimum, random guessing) are thin grey lines named in the legend.

Charts are static PNGs (200 dpi) for reports; the numbers behind them are in summary.csv.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: never opens a window

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

OPTIMIZERS = ("COBYLA", "SPSA", "ADAM")
LABELS = {"COBYLA": "COBYLA", "SPSA": "SPSA", "ADAM": "Adam"}
COLORS = {"COBYLA": "#257de0", "SPSA": "#f47230", "ADAM": "#00b894"}
SIMULATORS = ("aer", "reference")
SIM_LABELS = {"aer": "Aer", "reference": "Reference"}
MARKERS = {"aer": "o", "reference": "^"}
SIM_OFFSET = {"aer": -0.14, "reference": 0.14}
SEED_JITTER = (-0.045, 0.0, 0.045)  # fixed offsets, so the PNGs are reproducible

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
SURFACE = "#ffffff"
MEAN = "#191919"
REFERENCE_LINE = "#8c8c8c"

CHARTS = {
    "valid": "01_valid_solution_rate.png",
    "distance": "02_best_route_distance.png",
    "energy": "03_final_energy.png",
    "convergence": "04_convergence.png",
    "simulators": "05_simulator_energy_agreement.png",
    "time": "06_execution_time.png",
}


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT,
            "axes.titlecolor": TEXT,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "grid.linestyle": "-",
            "xtick.color": TEXT_2,
            "ytick.color": TEXT_2,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "font.size": 10,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "savefig.dpi": 200,
        }
    )


def _completed(records):
    return [r for r in records if r.get("status") == "completed"]


def _depths(records):
    return sorted({r["p"] for r in records})


def _figure(
    n_panels: int, title: str, subtitle: str, width: float = 10.0, height: float = 4.8
):
    fig, axes = plt.subplots(
        1, n_panels, figsize=(width, height), sharey=True, squeeze=False
    )
    # Fixed distances from the top edge (in inches), whatever the figure height.
    fig.text(
        0.01,
        1 - 0.22 / height,
        title,
        ha="left",
        va="baseline",
        fontsize=13,
        color=TEXT,
        weight="bold",
    )
    fig.text(
        0.01,
        1 - 0.36 / height,
        subtitle,
        ha="left",
        va="top",
        fontsize=9.5,
        color=TEXT_2,
        linespacing=1.4,
    )
    fig.subplots_adjust(
        left=0.08, right=0.98, top=1 - 1.05 / height, bottom=0.9 / height, wspace=0.08
    )
    for ax in axes[0]:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    return fig, axes[0]


def _reference_handle(label: str) -> Line2D:
    return Line2D([], [], color=REFERENCE_LINE, linewidth=1, label=label)


def _legend(fig, extra=(), mean_label="mean of 6 runs"):
    handles = [
        Line2D(
            [],
            [],
            color=TEXT_2,
            marker=MARKERS[s],
            linestyle="",
            markersize=7,
            label=SIM_LABELS[s],
        )
        for s in SIMULATORS
    ]
    handles.append(Line2D([], [], color=MEAN, linewidth=1.6, label=mean_label))
    handles.extend(extra)
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(handles),
        bbox_to_anchor=(0.5, 0.01),
    )


def _save(fig, path: Path) -> None:
    fig.savefig(path, metadata={"Software": None})  # no version string: stable bytes
    plt.close(fig)


def _strip(ax, records, p, key, *, ylabel=None, mean_per_simulator=False):
    """One point per run at x = optimizer (offset by simulator), plus the optimizer's mean
    (or one mean per simulator, when pooling both would hide a difference)."""
    for i, opt in enumerate(OPTIMIZERS):
        group = [r for r in records if r["optimizer"] == opt and r["p"] == p]
        values = []
        for r in group:
            value = key(r)
            if value is None:
                continue
            values.append(value)
            x = i + SIM_OFFSET[r["simulator"]] + SEED_JITTER[r["seed"] % 3]
            ax.scatter(
                x,
                value,
                s=46,
                marker=MARKERS[r["simulator"]],
                color=COLORS[opt],
                edgecolor=SURFACE,
                linewidth=1.2,
                zorder=3,
            )
        if mean_per_simulator:
            for sim in SIMULATORS:
                sim_values = [
                    key(r)
                    for r in group
                    if r["simulator"] == sim and key(r) is not None
                ]
                if sim_values:
                    x = i + SIM_OFFSET[sim]
                    ax.hlines(
                        np.mean(sim_values),
                        x - 0.12,
                        x + 0.12,
                        color=MEAN,
                        linewidth=1.6,
                        zorder=4,
                    )
        elif values:
            ax.hlines(
                np.mean(values), i - 0.32, i + 0.32, color=MEAN, linewidth=1.6, zorder=4
            )
    ax.set_xticks(range(len(OPTIMIZERS)), [LABELS[o] for o in OPTIMIZERS])
    ax.set_xlim(-0.6, len(OPTIMIZERS) - 0.4)
    ax.set_title(f"QAOA depth p = {p}")
    ax.grid(axis="x", visible=False)
    for tick, opt in zip(ax.get_xticklabels(), OPTIMIZERS, strict=True):
        tick.set_color(
            TEXT
        )  # labels stay in text ink; colour identity sits on the marks
        tick.set_fontweight("bold" if opt == "COBYLA" else "normal")
    if ylabel:
        ax.set_ylabel(ylabel)


def valid_rate_chart(records, config, path: Path) -> None:
    problem = config["problem"]
    uniform = 100 * problem["valid_tours"] / problem["binary_assignments"]
    fig, axes = _figure(
        len(_depths(records)),
        "Valid-solution rate per run",
        "Share of the 4096 measured samples of each run that are valid tours. "
        "Higher is better.",
    )
    for ax, p in zip(axes, _depths(records), strict=True):
        _strip(
            ax,
            records,
            p,
            lambda r: r["valid_solution_rate_percent"],
            ylabel="valid-solution rate (%)" if ax is axes[0] else None,
        )
        ax.axhline(uniform, color=REFERENCE_LINE, linewidth=1, zorder=2)
    axes[0].set_ylim(bottom=0)  # after all panels: the shared axis sees every point
    _legend(fig, [_reference_handle(f"random guessing ({uniform:.3f} %)")])
    _save(fig, path)


def distance_chart(records, config, path: Path) -> None:
    optimum = config["problem"]["brute_force_optimal_distance_km"]
    fig, axes = _figure(
        len(_depths(records)),
        "Best valid route found per run",
        "Shortest valid tour among each run's samples. Lower is better; the grey line "
        "is the exact optimum.",
    )
    for ax, p in zip(axes, _depths(records), strict=True):
        _strip(
            ax,
            records,
            p,
            lambda r: r["best_valid_distance_km"],
            ylabel="best valid route (km)" if ax is axes[0] else None,
        )
        ax.axhline(optimum, color=REFERENCE_LINE, linewidth=1, zorder=2)
        for i, opt in enumerate(OPTIMIZERS):
            none = sum(
                r["valid_measurements"] == 0
                for r in records
                if r["optimizer"] == opt and r["p"] == p
            )
            if none:
                ax.text(
                    i,
                    0.97,
                    f"{none} run{'s' if none > 1 else ''} with\nno valid tour",
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    va="top",
                    fontsize=8,
                    color=TEXT_2,
                )
    _legend(
        fig,
        [_reference_handle(f"Brute Force optimum ({optimum:.3f} km)")],
        mean_label="mean (runs with a valid tour)",
    )
    _save(fig, path)


def energy_chart(records, config, path: Path) -> None:
    fig, axes = _figure(
        len(_depths(records)),
        "Final expected energy per run",
        "The penalized QAOA objective <H_C> each optimizer minimizes. Lower means better "
        "optimization; it is not a route distance.",
    )
    for ax, p in zip(axes, _depths(records), strict=True):
        _strip(
            ax,
            records,
            p,
            lambda r: r["final_expected_energy"],
            ylabel="final <H_C> (penalized energy)" if ax is axes[0] else None,
        )
    _legend(fig)
    _save(fig, path)


def convergence_chart(records, config, path: Path) -> None:
    budget = config["budget"]["max_circuit_executions_per_run"]
    depths = _depths(records)
    fig, axes = _figure(
        len(depths),
        "Optimization progress (Aer simulator, one line per seed)",
        "Lowest energy evaluated so far against circuit executions used "
        f"(budget {budget}). Lower and earlier is better.\n"
        "SPSA and Adam return their LAST point, which can be higher than this line "
        "(SPSA's low values are perturbation probes); see chart 03.",
    )
    for ax, p in zip(axes, depths, strict=True):
        for opt in OPTIMIZERS:
            runs = [
                r
                for r in records
                if r["optimizer"] == opt and r["p"] == p and r["simulator"] == "aer"
            ]
            for r in sorted(runs, key=lambda r: r["seed"]):
                history = np.minimum.accumulate(np.asarray(r["energy_history"], float))
                ax.plot(
                    np.arange(1, len(history) + 1),
                    history,
                    color=COLORS[opt],
                    linewidth=1.6,
                    alpha=0.9,
                )
        ax.set_title(f"QAOA depth p = {p}")
        ax.set_xlabel("circuit executions")
        ax.set_xlim(0, budget)
        if ax is axes[0]:
            ax.set_ylabel("lowest <H_C> so far")
    handles = [
        Line2D([], [], color=COLORS[o], linewidth=2, label=LABELS[o])
        for o in OPTIMIZERS
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.01))
    fig.subplots_adjust(bottom=0.24)
    _save(fig, path)


def simulator_chart(records, config, path: Path) -> None:
    pairs = {}
    for r in records:
        pairs.setdefault((r["optimizer"], r["p"], r["seed"]), {})[r["simulator"]] = r
    fig, axes = _figure(
        1,
        "Aer and Reference reach the same energy",
        "One point per (optimizer, p, seed) run on both simulators.\n"
        "Points on the diagonal mean identical results.",
        width=6.4,
        height=6.6,
    )
    fig.subplots_adjust(left=0.14, right=0.96)
    ax = axes[0]
    values = []
    for (opt, p, _seed), pair in sorted(pairs.items()):
        if set(pair) != set(SIMULATORS):
            continue
        x = pair["aer"]["final_expected_energy"]
        y = pair["reference"]["final_expected_energy"]
        values += [x, y]
        ax.scatter(
            x,
            y,
            s=52,
            marker="o" if p == 1 else "s",
            color=COLORS[opt],
            edgecolor=SURFACE,
            linewidth=1.2,
            zorder=3,
        )
    if values:
        low, high = min(values), max(values)
        pad = 0.05 * (high - low)
        ax.plot(
            [low - pad, high + pad],
            [low - pad, high + pad],
            color=REFERENCE_LINE,
            linewidth=1,
            zorder=2,
        )
        ax.set_xlim(low - pad, high + pad)
        ax.set_ylim(low - pad, high + pad)
    ax.set_aspect("equal")
    ax.set_xlabel("final <H_C> on Aer")
    ax.set_ylabel("final <H_C> on Reference")
    handles = [
        Line2D(
            [],
            [],
            color=COLORS[o],
            marker="o",
            linestyle="",
            markersize=7,
            label=LABELS[o],
        )
        for o in OPTIMIZERS
    ]
    handles += [
        Line2D(
            [], [], color=TEXT_2, marker=m, linestyle="", markersize=7, label=f"p = {p}"
        )
        for p, m in ((1, "o"), (2, "s"))
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=5,
        bbox_to_anchor=(0.5, 0.01),
        columnspacing=1.0,
        handletextpad=0.3,
    )
    _save(fig, path)


def time_chart(records, config, path: Path) -> None:
    fig, axes = _figure(
        len(_depths(records)),
        "Execution time per run",
        "Wall-clock seconds for one complete run (optimization, sampling, decoding) "
        "on one laptop. Lower is better.",
    )
    for ax, p in zip(axes, _depths(records), strict=True):
        _strip(
            ax,
            records,
            p,
            lambda r: r["timing"]["execution_time_s"],
            ylabel="execution time (s)" if ax is axes[0] else None,
            mean_per_simulator=True,
        )
    axes[0].set_ylim(bottom=0)  # after all panels: the shared axis sees every point
    _legend(fig, mean_label="mean of 3 runs (per simulator)")
    _save(fig, path)


def write_charts(directory: Path, config: dict, records) -> dict[str, Path]:
    """Write every chart into `directory`; returns {key: path}."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    records = _completed(records)
    _style()
    makers = {
        "valid": valid_rate_chart,
        "distance": distance_chart,
        "energy": energy_chart,
        "convergence": convergence_chart,
        "simulators": simulator_chart,
        "time": time_chart,
    }
    paths = {}
    for key, make in makers.items():
        paths[key] = directory / CHARTS[key]
        make(records, config, paths[key])
    return paths
