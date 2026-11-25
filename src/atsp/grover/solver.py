"""Assemble and run the Grover circuit (superposition, repeated oracle + diffuser, measurement)
on the simulator, and return the tours found with cost <= K."""

from collections.abc import Iterable
from math import asin, floor, pi, sin, sqrt
from pathlib import Path

import pandas as pd
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator

from atsp.core import RESULTS_DIR, TOY_MATRIX_PATH, Tour, load_matrix
from atsp.eval.metrics import circuit_resources, grover_success_probability
from atsp.grover.diffuser import diffuser
from atsp.grover.encoding import decode_tour, encode_tour
from atsp.grover.oracle import good_tours, lookup_oracle

BASIS_GATES = ["cx", "rz", "sx", "x"]  # common basis so gate counts are comparable across solvers
TOY_SWEEP_CSV = RESULTS_DIR / "grover_toy_iterations.csv"
TOY_SWEEP_PNG = RESULTS_DIR / "grover_toy_iterations.png"


def rotation_angle(num_marked: int, num_qubits: int) -> float:
    """theta with sin(theta) = sqrt(M / 2^m): each Grover iteration rotates by 2*theta."""
    return asin(sqrt(num_marked / 2**num_qubits))


def optimal_iterations(num_marked: int, num_qubits: int) -> int:
    """floor(pi / (4 theta)): the iteration count that gets closest to the marked states."""
    return floor(pi / (4 * rotation_angle(num_marked, num_qubits)))


def theory_success(num_marked: int, num_qubits: int, iterations: int) -> float:
    """sin^2((2r + 1) theta): chance of measuring a marked state after r iterations."""
    return sin((2 * iterations + 1) * rotation_angle(num_marked, num_qubits)) ** 2


def grover_circuit(oracle: QuantumCircuit, num_qubits: int, iterations: int, measure: bool = True) -> QuantumCircuit:
    """H on the route qubits 0..m-1, then `iterations` x (oracle, diffuser), then measure them.

    Any oracle ancillas sit after the route qubits and are never measured.
    """
    route = list(range(num_qubits))
    circuit = QuantumCircuit(oracle.num_qubits, num_qubits if measure else 0)
    circuit.h(route)
    for _ in range(iterations):
        circuit.compose(oracle, inplace=True)
        circuit.compose(diffuser(num_qubits), qubits=route, inplace=True)
    if measure:
        circuit.measure(route, route)  # qubit i -> bit i, so counts keys match encode_tour
    return circuit


def run_circuit(circuit: QuantumCircuit, shots: int = 2048, seed: int | None = None) -> dict[str, int]:
    """Measured bitstring counts from the Aer simulator."""
    simulator = AerSimulator(seed_simulator=seed)
    return simulator.run(transpile(circuit, simulator), shots=shots).result().get_counts()


def found_tours(counts: dict[str, int], n: int) -> dict[Tour, int]:
    """Counts per valid tour, most frequent first; invalid bitstrings are dropped."""
    tours: dict[Tour, int] = {}
    for bitstring, count in counts.items():
        try:
            tour = decode_tour(bitstring, n)
        except ValueError:
            continue
        tours[tour] = tours.get(tour, 0) + count
    return dict(sorted(tours.items(), key=lambda item: -item[1]))


def success_probability(counts: dict[str, int], tours: Iterable[Tour], n: int) -> float:
    """Share of shots that measured one of the given (good) tours."""
    labels = {encode_tour(tour, n) for tour in tours}
    hits = sum(count for bitstring, count in counts.items() if bitstring in labels)
    return grover_success_probability(hits, sum(counts.values()))


def transpiled_resources(circuit: QuantumCircuit) -> dict:
    """Qubits, depth and gates after optimising into BASIS_GATES, plus the CX count."""
    compiled = transpile(circuit, basis_gates=BASIS_GATES, optimization_level=3, seed_transpiler=0)
    return {**circuit_resources(compiled), "cx": compiled.count_ops().get("cx", 0)}


def iteration_sweep(matrix, K: float, max_iterations: int, shots: int = 2048, seed: int = 7) -> pd.DataFrame:
    """Stage A Grover for r = 0..max_iterations: measured vs theory success, and circuit size."""
    n = len(matrix)
    m = 2 * (n - 1)
    good = good_tours(matrix, K)
    oracle = lookup_oracle(good, n)
    rows = []
    for r in range(max_iterations + 1):
        circuit = grover_circuit(oracle, m, r)
        counts = run_circuit(circuit, shots, seed)
        rows.append({
            "iterations": r,
            "success_probability": success_probability(counts, good, n),
            "theory_probability": theory_success(len(good), m, r),
            **transpiled_resources(circuit.remove_final_measurements(inplace=False)),
        })
    return pd.DataFrame(rows)


def save_sweep_plot(sweep: pd.DataFrame, path: str | Path, title: str, num_marked: int, num_qubits: int) -> Path:
    """Success probability vs iterations: measured points on the smooth theory curve."""
    import numpy as np
    from matplotlib.figure import Figure

    r = np.linspace(0, sweep["iterations"].max(), 300)
    theta = rotation_angle(num_marked, num_qubits)
    fig = Figure(figsize=(6, 4))
    ax = fig.subplots()
    ax.plot(r, np.sin((2 * r + 1) * theta) ** 2, "-", color="0.6", label="theory sin²((2r+1)θ)")
    ax.plot(sweep["iterations"], sweep["success_probability"], "o", label="simulator")
    ax.set(xlabel="Grover iterations r", ylabel="P(measure a tour with cost ≤ K)", ylim=(0, 1.05), title=title)
    ax.legend()
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    return path


def main() -> None:
    """Toy, K = 13 (2 good tours): sweep the iterations and save the CSV and chart.

    Run with:  python -m atsp.grover.solver
    """
    matrix, K = load_matrix(TOY_MATRIX_PATH), 13
    n, m = len(matrix), 2 * (len(matrix) - 1)
    good = good_tours(matrix, K)
    best_r = optimal_iterations(len(good), m)

    sweep = iteration_sweep(matrix, K, max_iterations=2 * best_r)
    sweep.to_csv(TOY_SWEEP_CSV, index=False, float_format="%.4f")
    save_sweep_plot(sweep, TOY_SWEEP_PNG, f"Grover on the toy, K = {K} ({len(good)} good tours)", len(good), m)

    counts = run_circuit(grover_circuit(lookup_oracle(good, n), m, best_r), seed=7)
    print(f"Good tours (K = {K}): {good}  |  {m} qubits, best r = {best_r}")
    print(sweep.round(4).to_string(index=False))
    print("Most measured tours at best r:", list(found_tours(counts, n).items())[:3])
    print("Saved:", TOY_SWEEP_CSV, "and", TOY_SWEEP_PNG)


if __name__ == "__main__":
    main()
