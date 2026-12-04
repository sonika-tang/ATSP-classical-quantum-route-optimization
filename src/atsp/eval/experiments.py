"""Grover design experiments: five questions about how we build and run the real circuit.

Real oracle, real Phnom Penh data, K from brute force, ideal circuit (no noise). Each experiment prints
its table and saves one chart in results/grover_experiments/. In every chart, blue = what we use.

    simulators    Which simulator runs the circuit fastest, with the same answer?
    shots         How many shots do we need?
    search_space  Should Grover start from the 24 valid tours or from all 256 bitstrings?
    qubits        How exact must the distances be (how many cost qubits)?
    threshold     Which threshold K?


Run with:  python -m atsp.eval.experiments          all five (~10 min)
           python -m atsp.eval.experiments shots    only one
"""

import re
import sys
from math import factorial
from time import perf_counter

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from qiskit import QuantumCircuit, transpile
from qiskit.providers.basic_provider import BasicSimulator
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

from atsp.core import (
    PHNOM_PENH_MATRIX_PATH,
    RESULTS_DIR,
    all_tours,
    load_matrix,
    tour_cost,
)
from atsp.eval.compare import (
    BLUE,
    GRAY,
    INK,
    MUTED,
    ORANGE,
    classical_looks,
    grover_looks,
    tidy,
)
from atsp.grover.encoding import encode_tour
from atsp.grover.oracle import good_tours
from atsp.grover.solver import (
    SEED,
    SHOTS,
    exact_data,
    route_text,
    run_circuit,
    success_by_calls,
    theory_success,
    threshold,
    threshold_search,
    transpiled_resources,
)

OUT_DIR = RESULTS_DIR / "grover_experiments"
MPS = "matrix_product_state"
AQUA = "#00b894"
DOTS = {
    "marker": "o",
    "markersize": 8,
    "markeredgecolor": "white",
    "markeredgewidth": 1.5,
}


# ---------------------------------------------------------------- shared


def real_problem(n: int = 5, decimals: int = 3, valid_only: bool = True) -> tuple:
    """The first n real places with distances rounded to `decimals` of a km (3 = metres = the data as
    it is), K = their shortest tour, and the measured Grover circuit."""
    matrix = np.round(load_matrix(PHNOM_PENH_MATRIX_PATH)[:n, :n], decimals)
    K = threshold(matrix)
    return matrix, K, threshold_search(matrix, K, valid_only, scale=10**decimals)[0]


def tours_by_distance(n: int = 5) -> list:
    """All tours of the first n real places, shortest first (brute force, in metres)."""
    matrix = load_matrix(PHNOM_PENH_MATRIX_PATH)[:n, :n]
    return sorted(all_tours(n), key=lambda tour: tour_cost(tour, matrix))


def route_chances(circuit: QuantumCircuit, method: str = MPS) -> np.ndarray:
    """Exact chance of every route bitstring at the end of a measured Grover circuit (no shots)."""
    unmeasured = circuit.remove_final_measurements(inplace=False)
    unmeasured.save_probabilities(range(circuit.num_clbits))
    return np.asarray(exact_data(unmeasured, method)["probabilities"])


def timed(function, *args, **kwargs) -> tuple:
    """The function's result and how many seconds it took."""
    start = perf_counter()
    return function(*args, **kwargs), perf_counter() - start


def space_name(n: int, valid_only: bool) -> str:
    return (
        f"{factorial(n - 1)} valid tours"
        if valid_only
        else f"all {4 ** (n - 1)} bitstrings"
    )


def seconds_text(seconds: float) -> str:
    return (
        f"{seconds:.2f} s"
        if seconds < 1
        else f"{seconds:.1f} s"
        if seconds < 10
        else f"{seconds:,.0f} s"
    )


# ---------------------------------------------------------------- 1. which simulator?

SIMULATORS = [
    "Aer matrix product state",
    "Aer statevector",
    "Qiskit BasicSimulator",
    "Qiskit Statevector class",
]
CASES = [(4, True), (5, True), (4, False)]  # (places n, start from the valid tours?)


def sample(
    simulator: str, circuit: QuantumCircuit, shots: int = SHOTS
) -> dict[str, int]:
    """Measured counts from one simulator."""
    if (
        simulator == "Qiskit BasicSimulator"
    ):  # Qiskit's reference simulator, written in Python
        backend = BasicSimulator()
        return (
            backend.run(transpile(circuit, backend), shots=shots, seed_simulator=SEED)
            .result()
            .get_counts()
        )
    if (
        simulator == "Qiskit Statevector class"
    ):  # the exact state as a numpy array, then sampled
        state = Statevector(circuit.remove_final_measurements(inplace=False))
        state.seed(SEED)
        return state.sample_counts(shots, qargs=range(circuit.num_clbits))
    return run_circuit(
        circuit,
        shots,
        method=MPS if simulator == "Aer matrix product state" else "statevector",
    )


def largest_bond_dimension(circuit: QuantumCircuit) -> int:
    """Largest MPS bond dimension during the run, from Aer's log: how many terms link neighbouring
    qubits. Small = small, fast MPS."""
    simulator = AerSimulator(method=MPS, mps_log_data=True)
    log = (
        simulator.run(transpile(circuit, simulator), shots=1)
        .result()
        .results[0]
        .metadata["MPS_log_data"]
    )
    return max(
        int(size)
        for sizes in re.findall(r"BD=\[([^\]]*)\]", log)
        for size in sizes.split()
    )


def simulator_table() -> pd.DataFrame:
    """Seconds for 4096 shots of the real circuit on each simulator. The Qiskit simulators only at
    n = 4: at n = 5 they would take an hour or more."""
    rows = []
    for n, valid_only in CASES:
        _, _, circuit = real_problem(n, valid_only=valid_only)
        shortest = encode_tour(tours_by_distance(n)[0], n)
        for simulator in SIMULATORS if (n, valid_only) == (4, True) else SIMULATORS[:2]:
            counts, seconds = timed(sample, simulator, circuit)
            rows.append(
                {
                    "case": f"n = {n}, start: {space_name(n, valid_only)} ({circuit.num_qubits} qubits)",
                    "simulator": simulator,
                    "seconds": seconds,
                    "shortest_tour_share": counts.get(shortest, 0) / SHOTS,
                    "bond_dimension": largest_bond_dimension(circuit)
                    if simulator == SIMULATORS[0]
                    else None,
                }
            )
    return pd.DataFrame(rows)


def simulators_chart(table: pd.DataFrame) -> Figure:
    figure = Figure(figsize=(16, 4.8), facecolor="white")
    panels = figure.subplots(1, len(CASES), sharex=True, sharey=True)
    for axes, (case, rows) in zip(panels, table.groupby("case", sort=False)):
        rows = rows.set_index("simulator")
        for y, simulator in enumerate(SIMULATORS):
            if simulator not in rows.index:
                axes.text(0.06, y, "not run: too slow", va="center", color=MUTED)
                continue
            row = rows.loc[simulator]
            fastest = row["seconds"] == rows["seconds"].min()
            axes.barh(y, row["seconds"], height=0.6, color=BLUE if fastest else GRAY)
            note = (
                ""
                if pd.isna(row["bond_dimension"])
                else f", bond dimension {row['bond_dimension']:.0f}"
            )
            axes.text(
                row["seconds"] * 1.15,
                y,
                seconds_text(row["seconds"]) + note,
                va="center",
                color=INK,
            )
        axes.set(
            title=case,
            xscale="log",
            xlim=(0.05, 3000),
            xlabel="seconds for 4096 shots (log scale)",
            yticks=range(len(SIMULATORS)),
            yticklabels=SIMULATORS,
        )
        axes.invert_yaxis()
        tidy(axes, legend=None, grid="x")
    shares = table.groupby("case", sort=False)["shortest_tour_share"].mean()
    figure.suptitle(
        "Which simulator? All give the same answer (the shortest tour in "
        + ", ".join(f"{share:.0%}" for share in shares)
        + " of the shots); blue = the fastest",
        color=INK,
        fontsize=13,
    )
    figure.tight_layout()
    return figure


# ---------------------------------------------------------------- 2. how many shots?

SHOT_COUNTS = [2**k for k in range(14)]  # 1, 2, 4, ..., 8192
POOL, REPEATS = (
    2**19,
    500,
)  # one long run, cut into at most REPEATS repeats of each shot count


def shot_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """One long run of the real circuit, keeping every shot in order. Its first 4096 shots give the
    measured routes; cut into repeats of s shots it shows how much the estimate moves for each s."""
    matrix, _, circuit = real_problem()
    tours = tours_by_distance()
    labels = [encode_tour(tour, 5) for tour in tours]
    simulator = AerSimulator(method=MPS, seed_simulator=SEED)
    memory = (
        simulator.run(transpile(circuit, simulator), shots=POOL, memory=True)
        .result()
        .get_memory()
    )

    first = memory[:SHOTS]
    routes = pd.DataFrame(
        {
            "route": route_text(tour),
            "km": tour_cost(tour, matrix),
            "share": first.count(label) / SHOTS,
        }
        for tour, label in zip(tours, labels)
    )
    rows = []
    for shots in SHOT_COUNTS:
        repeats = [
            memory[i : i + shots] for i in range(0, min(POOL, REPEATS * shots), shots)
        ]
        shares = np.array([repeat.count(labels[0]) / shots for repeat in repeats])
        rows.append(
            {
                "shots": shots,
                "repeats": len(repeats),
                "average": shares.mean(),
                "low": np.percentile(shares, 2.5),
                "high": np.percentile(shares, 97.5),
            }
        )
    precision = pd.DataFrame(rows).assign(
        exact=route_chances(circuit)[int(labels[0], 2)]
    )
    return routes, precision


def shots_chart(routes: pd.DataFrame, precision: pd.DataFrame) -> Figure:
    figure = Figure(figsize=(15, 5.2), facecolor="white")
    left, right = figure.subplots(1, 2, gridspec_kw={"width_ratios": [1.3, 1]})

    colors = [BLUE] + [GRAY] * (len(routes) - 1)
    left.bar(range(len(routes)), routes["share"] * 100, color=colors, width=0.7)
    left.annotate(
        f"shortest tour {routes['route'][0]} ({routes['km'][0]:.3f} km):\n"
        f"{routes['share'][0]:.1%} of the {SHOTS} shots\nthe other {len(routes) - 1} routes together: "
        f"{1 - routes['share'][0]:.1%}",
        (0.4, routes["share"][0] * 100),
        xytext=(40, -60),
        textcoords="offset points",
        color=INK,
        arrowprops={"arrowstyle": "-", "color": MUTED},
    )
    left.set(
        xticks=range(len(routes)),
        ylim=(0, 105),
        ylabel="share of the shots (%)",
        title=f"One run of {SHOTS} shots: almost every shot is the shortest tour",
    )
    left.set_xticklabels(routes["route"], rotation=90, fontsize=8)
    left.set_xlabel("all 24 routes, shortest first")

    exact = precision["exact"].iloc[0]
    right.fill_between(
        precision["shots"],
        precision["low"] * 100,
        precision["high"] * 100,
        color=BLUE,
        alpha=0.2,
        linewidth=0,
        label="95% of repeated runs land here",
    )
    right.plot(
        precision["shots"],
        precision["average"] * 100,
        color=BLUE,
        linewidth=2,
        **DOTS,
        label="average",
    )
    right.axhline(
        exact * 100, color=GRAY, linewidth=1.5, label=f"exact chance: {exact:.2%}"
    )
    ours = precision.set_index("shots").loc[SHOTS]
    right.annotate(
        f"we use {SHOTS} shots:\n{ours['low']:.1%} to {ours['high']:.1%}",
        (SHOTS, ours["low"] * 100),
        xytext=(-30, -70),
        textcoords="offset points",
        ha="right",
        color=INK,
        arrowprops={"arrowstyle": "-", "color": MUTED},
    )
    one = precision.iloc[0]
    right.annotate(
        f"1 shot is the shortest tour\n{one['average']:.0%} of the time",
        (1, one["average"] * 100),
        xytext=(12, -40),
        textcoords="offset points",
        color=INK,
    )
    right.set(
        xscale="log",
        xticks=SHOT_COUNTS[::2],
        xticklabels=SHOT_COUNTS[::2],
        ylim=(85, 100.5),
        xlabel="shots per run",
        ylabel="share of shots on the shortest tour (%)",
        title="More shots give a more precise percentage",
    )
    tidy(left, legend=None)
    tidy(right, legend="lower right")
    figure.tight_layout()
    return figure


# ---------------------------------------------------------------- 3. which start (search space)?


def search_space_table() -> pd.DataFrame:
    """Exact chance of the shortest tour after 0, 1, 2, ... oracle calls for both start states, and the
    CX gates of each full circuit (with its best number of calls) compiled to basic gates."""
    matrix = load_matrix(PHNOM_PENH_MATRIX_PATH)
    K = threshold(matrix)
    rows = []
    for valid_only, max_calls in ((True, 8), (False, 26)):
        circuit, best = threshold_search(matrix, K, valid_only)
        cx = transpiled_resources(circuit.remove_final_measurements(inplace=False))[
            "cx"
        ]
        states = 24 if valid_only else 256
        rows += [
            {
                "start": space_name(5, valid_only),
                "oracle_calls": calls,
                "chance": chance,
                "theory": theory_success(1, states, calls),
                "best": calls == best,
                "cx": cx,
            }
            for calls, chance in enumerate(
                success_by_calls(matrix, K, max_calls, valid_only)
            )
        ]
    return pd.DataFrame(rows)


def search_space_chart(table: pd.DataFrame) -> Figure:
    figure = Figure(figsize=(11, 5.2), facecolor="white")
    axes = figure.subplots()
    for (start, rows), color, note in zip(
        table.groupby("start", sort=False), (BLUE, GRAY), (" (we use this)", "")
    ):
        axes.plot(
            rows["oracle_calls"],
            rows["theory"] * 100,
            color=color,
            linewidth=1.5,
            alpha=0.6,
        )
        axes.plot(
            rows["oracle_calls"],
            rows["chance"] * 100,
            color=color,
            linestyle="none",
            **DOTS,
            label=f"start: {start}{note}",
        )
        best = rows[rows["best"]].iloc[0]
        axes.annotate(
            f"{best['oracle_calls']:.0f} calls: {best['chance']:.2%}\n{best['cx']:,.0f} CX gates",
            (best["oracle_calls"], best["chance"] * 100),
            xytext=(0, 12),
            textcoords="offset points",
            ha="center",
            color=INK,
        )
    axes.set(
        xlabel="oracle calls",
        ylabel="chance of measuring the shortest tour (%)",
        ylim=(0, 125),
        yticks=range(0, 101, 20),
        title="Start from the 24 valid tours: 3 oracle calls instead of 12, 3x fewer gates\n"
        "(dots: real circuit, lines: theory sin²((2r+1)θ))",
    )
    tidy(axes, legend="upper right")
    figure.tight_layout()
    return figure


# ---------------------------------------------------------------- 4. how many qubits?

UNITS = {
    "1 m": 3,
    "10 m": 2,
    "100 m": 1,
    "1 km": 0,
}  # distances rounded to this many decimals of a km


def qubit_table() -> pd.DataFrame:
    """Coarser distances need fewer cost qubits. Rounding moves a tour (5 roads) by at most 5 x step/2,
    so the shortest tour surely stays the shortest if 5 x step < the gap to the 2nd shortest tour."""
    matrix = load_matrix(PHNOM_PENH_MATRIX_PATH)
    tours = tours_by_distance()
    gap = tour_cost(tours[1], matrix) - tour_cost(tours[0], matrix)
    rows = []
    for unit, decimals in UNITS.items():
        rounded, K, circuit = real_problem(5, decimals)
        _, seconds = timed(
            run_circuit, circuit
        )  # statevector: its time grows with every qubit
        rows.append(
            {
                "unit": unit,
                **{
                    f"{register.name}_qubits": register.size
                    for register in circuit.qregs
                },
                "qubits": circuit.num_qubits,
                "statevector_seconds": seconds,
                "finds_shortest": good_tours(rounded, K) == [tours[0]],
                "guaranteed": 5 * 10.0**-decimals < gap,
            }
        )
    return pd.DataFrame(rows)


def qubits_chart(table: pd.DataFrame) -> Figure:
    figure = Figure(figsize=(13, 4.6), facecolor="white")
    axes = figure.subplots()
    left = np.zeros(len(table))
    for register, color in (("route", BLUE), ("cost", ORANGE), ("valid", AQUA)):
        axes.barh(
            range(len(table)),
            table[f"{register}_qubits"],
            left=left,
            height=0.6,
            color=color,
            edgecolor="white",
            linewidth=2,
            label=f"{register} qubits",
        )
        left += table[f"{register}_qubits"]
    for y, row in table.iterrows():
        answer = (
            "finds the shortest tour, guaranteed"
            if row["guaranteed"]
            else "finds it here only by luck: not guaranteed"
            if row["finds_shortest"]
            else "wrong tour"
        )
        axes.text(
            row["qubits"] + 0.5,
            y,
            f"{row['qubits']} qubits · statevector {seconds_text(row['statevector_seconds'])}"
            f" · {answer}",
            va="center",
            color=INK,
        )
    labels = [
        f"{unit} (we use)" if i == 0 else unit for i, unit in enumerate(table["unit"])
    ]
    axes.set(
        yticks=range(len(table)),
        yticklabels=labels,
        xlim=(0, 60),
        xlabel="qubits",
        ylabel="distances rounded to",
        title="Coarser distances: fewer cost qubits, and each qubit fewer about halves the statevector time",
    )
    axes.invert_yaxis()
    tidy(axes, legend="lower right", grid="x")
    figure.tight_layout()
    return figure


# ---------------------------------------------------------------- 5. which threshold K?


def threshold_table() -> pd.DataFrame:
    """K = the M-th shortest tour, so M tours are good: Grover's oracle calls, its chance of a good tour
    and of the shortest tour (exact), and the average looks of Grover and of brute force."""
    matrix = load_matrix(PHNOM_PENH_MATRIX_PATH)
    tours = tours_by_distance()
    shortest = int(encode_tour(tours[0], 5), 2)
    rows = []
    for M in range(1, len(tours) + 1):
        K = threshold(matrix, M)
        circuit, calls = threshold_search(matrix, K)
        chances = route_chances(circuit)
        good = sum(
            chances[int(encode_tour(tour, 5), 2)] for tour in good_tours(matrix, K)
        )
        rows.append(
            {
                "good_tours": M,
                "oracle_calls": calls,
                "chance_good": good,
                "chance_shortest": chances[shortest],
                "grover_looks": grover_looks(calls, good),
                "brute_force_looks": classical_looks(M, len(tours)),
            }
        )
    return pd.DataFrame(rows)


def threshold_chart(table: pd.DataFrame) -> Figure:
    figure = Figure(figsize=(14, 5), facecolor="white")
    left, right = figure.subplots(1, 2)
    M = table["good_tours"]
    left.plot(
        M,
        table["chance_good"] * 100,
        color=GRAY,
        linewidth=2,
        **DOTS,
        label="a tour with cost ≤ K",
    )
    left.plot(
        M,
        table["chance_shortest"] * 100,
        color=BLUE,
        linewidth=2,
        **DOTS,
        label="the shortest tour",
    )
    left.set(
        xlabel="good tours M  (K = the M-th shortest tour)",
        ylabel="chance of measuring (%)",
        ylim=(0, 105),
        title="Only K = the shortest tour (M = 1) makes Grover return the shortest tour",
    )
    right.plot(
        M,
        table["brute_force_looks"],
        color=GRAY,
        linewidth=2,
        label="brute force, stops at a tour ≤ K",
    )
    right.plot(
        M,
        table["grover_looks"],
        color=BLUE,
        linewidth=2,
        **DOTS,
        label="Grover, real circuit",
    )
    first = table.iloc[0]
    right.annotate(
        f"we use M = 1: Grover {first['grover_looks']:.1f} looks,\nbrute force {first['brute_force_looks']:.1f}",
        (1, first["grover_looks"]),
        xytext=(70, 30),
        textcoords="offset points",
        color=INK,
        arrowprops={"arrowstyle": "-", "color": MUTED},
    )
    right.set(
        xlabel="good tours M",
        ylabel="average looks to find a tour ≤ K",
        title="Grover saves the most looks when few tours are good",
    )
    tidy(left, legend="center right")
    tidy(right, legend="upper right")
    figure.tight_layout()
    return figure


# ---------------------------------------------------------------- run

EXPERIMENTS = {  # name: (make the table(s), draw the chart)
    "simulators": (simulator_table, simulators_chart),
    "shots": (shot_tables, shots_chart),
    "search_space": (search_space_table, search_space_chart),
    "qubits": (qubit_table, qubits_chart),
    "threshold": (threshold_table, threshold_chart),
}


def main(names: list[str]) -> None:
    OUT_DIR.mkdir(exist_ok=True)
    for name in names or EXPERIMENTS:
        make_tables, draw = EXPERIMENTS[name]
        print(f"{name} ...")
        tables, seconds = timed(make_tables)
        tables = tables if isinstance(tables, tuple) else (tables,)
        for table in tables:
            print(table.to_string(index=False, float_format="{:.4g}".format))
        draw(*tables).savefig(OUT_DIR / f"{name}.png", dpi=150)
        print(f"Saved {OUT_DIR / name}.png ({seconds:.0f} s)")


if __name__ == "__main__":
    main(sys.argv[1:])
