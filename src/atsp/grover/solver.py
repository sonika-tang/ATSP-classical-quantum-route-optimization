"""Grover on the real data: assemble the circuit, run it on the simulator, compare with brute force.
Prints the result (nothing is saved; results/grover_experiments/shots.png shows the same as a chart).

K is taken from brute force. Brute force also gives the number of good tours, which sets the number
of iterations, and checks the result. The oracle itself only gets the distance matrix and K.

Run with:  python -m atsp.grover.solver      K = the shortest tour, so 1 tour is good
           python -m atsp.grover.solver 4    K = the 4th shortest tour, so 4 tours are good
"""

import sys
from collections.abc import Iterable
from math import asin, factorial, floor, pi, sin, sqrt

import numpy as np
import pandas as pd
from qiskit import ClassicalRegister, QuantumCircuit, transpile
from qiskit_aer import AerSimulator

from atsp.bruteforce import solve_brute_force
from atsp.core import PHNOM_PENH_MATRIX_PATH, START, Tour, load_matrix
from atsp.eval.metrics import circuit_resources, grover_success_probability
from atsp.grover.diffuser import diffuser
from atsp.grover.encoding import decode_tour, encode_tour
from atsp.grover.oracle import COST_TOLERANCE, good_tours, threshold_oracle
from atsp.grover.start_state import tour_diffuser, tour_state

BASIS_GATES = [
    "cx",
    "rz",
    "sx",
    "x",
]  # common basis so gate counts are comparable across solvers
SHOTS, SEED = 4096, 7


# ---------------------------------------------------------------- K and the theory


def threshold(matrix: np.ndarray, rank: int = 1) -> float:
    """K from brute force: the distance of the rank-th shortest tour, so `rank` tours are good."""
    return sorted(cost for _, cost in solve_brute_force(matrix)[2])[rank - 1]


def rotation_angle(num_good: int, num_states: int) -> float:
    """theta with sin(theta) = sqrt(M / N): each Grover iteration rotates by 2*theta."""
    return asin(sqrt(num_good / num_states))


def optimal_iterations(num_good: int, num_states: int) -> int:
    """floor(pi / (4 theta)): the iteration count that gets closest to the good states (README [2])."""
    return floor(pi / (4 * rotation_angle(num_good, num_states)))


def theory_success(num_good: int, num_states: int, iterations: int) -> float:
    """sin^2((2r + 1) theta): chance of measuring a good state after r iterations."""
    return sin((2 * iterations + 1) * rotation_angle(num_good, num_states)) ** 2


# ---------------------------------------------------------------- circuit


def grover_circuit(
    oracle: QuantumCircuit,
    num_qubits: int,
    iterations: int,
    measure: bool = True,
    start: QuantumCircuit | None = None,
    reflect: QuantumCircuit | None = None,
) -> QuantumCircuit:
    """`start`, then `iterations` x (oracle, reflect), then measure the route qubits 0..num_qubits-1.

    Default: search all bitstrings (H gates and grover.diffuser). Pass tour_state(n) and
    tour_diffuser(n) to search the valid tours only; their helper qubits are borrowed from `cost`.
    """
    if start is None:
        start, reflect = QuantumCircuit(num_qubits), diffuser(num_qubits)
        start.h(range(num_qubits))
    circuit = QuantumCircuit(*oracle.qregs)
    circuit.append(start.to_gate(label="start"), range(start.num_qubits))
    for _ in range(iterations):
        circuit.append(
            oracle.to_gate(label="    oracle"), range(oracle.num_qubits)
        )  # spaces: for drawing
        circuit.append(reflect.to_gate(label="diffuser"), range(reflect.num_qubits))
    if measure:
        circuit.add_register(ClassicalRegister(num_qubits, "tour"))
        circuit.measure(
            range(num_qubits), range(num_qubits)
        )  # counts keys match encode_tour
    return circuit


def threshold_search(
    matrix: np.ndarray, K: float, valid_only: bool = True, scale: int = 1000
) -> tuple[QuantumCircuit, int]:
    """The measured Grover circuit that looks for a tour with cost <= K, and its oracle calls.

    valid_only: search the (n-1)! valid tours; otherwise all 2^(2(n-1)) bitstrings.
    scale: distance units per km inside the oracle (1000 = metres, see oracle.to_units).
    """
    n, m = len(matrix), 2 * (len(matrix) - 1)
    num_good = len(good_tours(matrix, K))
    if num_good == 0:
        raise ValueError(f"No tour has cost <= {K}.")
    calls = optimal_iterations(num_good, factorial(n - 1) if valid_only else 2**m)
    start, reflect = (tour_state(n), tour_diffuser(n)) if valid_only else (None, None)
    return grover_circuit(
        threshold_oracle(matrix, K, scale), m, calls, start=start, reflect=reflect
    ), calls


# ---------------------------------------------------------------- running


def fastest_method(valid_only: bool) -> str:
    """The fastest Aer simulator for our search (results/grover_experiments/simulators.png).

    Valid tours only: matrix product state. At most (n-1)! tours are ever in superposition, so the MPS
    stays small (bond dimension 24 at n = 5): 3.6 s instead of 23.9 s, same answer.
    All bitstrings: statevector. With 256 bitstrings in superposition the MPS grows and becomes slower.
    """
    return "matrix_product_state" if valid_only else "statevector"


def run_circuit(
    circuit: QuantumCircuit,
    shots: int = SHOTS,
    seed: int | None = SEED,
    method: str = "statevector",
    **options,
) -> dict[str, int]:
    """Measured bitstring counts from the Aer simulator. `options` go to AerSimulator (e.g. precision)."""
    simulator = AerSimulator(method=method, seed_simulator=seed, **options)
    return (
        simulator.run(transpile(circuit, simulator, optimization_level=1), shots=shots)
        .result()
        .get_counts()
    )


def exact_data(circuit: QuantumCircuit, method: str = "statevector") -> dict:
    """Exact data saved by a circuit's save_... instructions (no shots)."""
    simulator = AerSimulator(method=method)
    return (
        simulator.run(transpile(circuit, simulator, optimization_level=1))
        .result()
        .data()
    )


def marked_bitstrings(oracle: QuantumCircuit, num_qubits: int) -> set[str]:
    """Route bitstrings whose sign one oracle call flips, out of all 2^num_qubits."""
    circuit = grover_circuit(oracle, num_qubits, iterations=0, measure=False)
    circuit.compose(oracle, inplace=True)
    circuit.save_statevector()
    amplitudes = np.asarray(exact_data(circuit)["statevector"])
    if not np.allclose(amplitudes[2**num_qubits :], 0):
        raise ValueError("The oracle did not return its helper qubits to 0.")
    return {
        format(i, f"0{num_qubits}b")
        for i in np.flatnonzero(amplitudes[: 2**num_qubits].real < 0)
    }


def success_by_calls(
    matrix: np.ndarray,
    K: float,
    max_calls: int,
    valid_only: bool = True,
    method: str | None = None,
) -> list[float]:
    """Exact chance of measuring a good tour after 0, 1, ..., max_calls oracle calls.

    valid_only: start from the valid tours (as threshold_search does); otherwise from all bitstrings.
    method: the Aer simulator; by default the fastest one for this start (fastest_method).
    """
    n, m = len(matrix), 2 * (len(matrix) - 1)
    oracle = threshold_oracle(matrix, K)
    start, reflect = (
        (tour_state(n), tour_diffuser(n)) if valid_only else (None, diffuser(m))
    )
    circuit = grover_circuit(oracle, m, 0, measure=False, start=start, reflect=reflect)
    circuit.save_probabilities(range(m), label="0")
    for call in range(1, max_calls + 1):
        circuit.compose(oracle, inplace=True)
        circuit.compose(reflect, range(reflect.num_qubits), inplace=True)
        circuit.save_probabilities(range(m), label=str(call))
    data = exact_data(circuit, method or fastest_method(valid_only))
    good = [int(encode_tour(tour, n), 2) for tour in good_tours(matrix, K)]
    return [float(data[str(call)][good].sum()) for call in range(max_calls + 1)]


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
    compiled = transpile(
        circuit, basis_gates=BASIS_GATES, optimization_level=3, seed_transpiler=0
    )
    return {**circuit_resources(compiled), "cx": compiled.count_ops().get("cx", 0)}


# ---------------------------------------------------------------- real data


def route_text(tour: Tour) -> str:
    """(1, 2, 3) -> "0-1-2-3-0"."""
    return "-".join(map(str, (START, *tour, START)))


def route_table(
    matrix: np.ndarray, K: float, marked: set[str], counts: dict[str, int]
) -> pd.DataFrame:
    """All tours, shortest first: good in brute force, marked by the oracle, shots measured."""
    n = len(matrix)
    shots = found_tours(counts, n)
    results = sorted(solve_brute_force(matrix)[2], key=lambda r: r[1])
    return pd.DataFrame(
        {
            "rank": rank,
            "route": route_text(tour),
            "distance_km": round(cost, 3),
            "good_brute_force": cost <= K + COST_TOLERANCE,
            "marked_by_oracle": encode_tour(tour, n) in marked,
            "shots": shots.get(tour, 0),
        }
        for rank, (tour, cost) in enumerate(results, start=1)
    )


def main(rank: int = 1) -> None:
    matrix = load_matrix(PHNOM_PENH_MATRIX_PATH)
    n, m, K = len(matrix), 2 * (len(matrix) - 1), threshold(matrix, rank)
    oracle = threshold_oracle(matrix, K)
    marked = marked_bitstrings(oracle, m)
    circuit, calls = threshold_search(matrix, K)
    counts = run_circuit(circuit, method=fastest_method(valid_only=True))
    table = route_table(matrix, K, marked, counts)
    success = success_probability(counts, good_tours(matrix, K), n)

    print(f"K = {K:.3f} km (tour {rank} of the brute-force list)")
    print("Oracle:", transpiled_resources(oracle))
    print(
        "Grover:",
        transpiled_resources(circuit.remove_final_measurements(inplace=False)),
    )
    print(table.to_string(index=False))
    print(f"The oracle marks {len(marked)} of {2**m} bitstrings")
    print(f"Brute force: {len(table)} tours checked")
    print(
        f"Grover: {calls} oracle calls, {success:.1%} of {SHOTS} shots are a tour with cost <= K"
    )


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
