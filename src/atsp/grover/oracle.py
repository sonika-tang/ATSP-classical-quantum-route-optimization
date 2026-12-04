"""Grover oracle: flip the sign of every valid tour with cost <= K.

Stage B, the real oracle (`threshold_oracle`), works this out inside the circuit. Its only inputs are
the distance matrix and K: it is never given a list of tours. One call does, to all tours at once:

    1. check   valid = 1 if every city is visited exactly once
    2. add     cost = the n roads of the tour, looked up and added, minus (K + 1)
    3. flip    Z on the sign qubit of cost if valid = 1   (cost < 0 means the tour is <= K)
    4. undo    steps 2 and 1 backwards, so all helper qubits are 0 again for the diffuser

Qubits: route (layout of grover.encoding), cost (whole metres, can be negative), valid.
Ideas from README [4] (check and compare, undo), [5] (sign qubit), [6] (adding with phases).
"""

from collections.abc import Sequence
from math import floor, log2, pi

import numpy as np
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit.library import DiagonalGate
from qiskit.synthesis import synth_qft_full
from scipy.optimize import linear_sum_assignment

from atsp.bruteforce import solve_brute_force
from atsp.core import START, Tour, check_matrix
from atsp.grover.encoding import encode_tour
from atsp.grover.start_state import stop_bits, stop_qubits

COST_TOLERANCE = 1e-9  # float sums of km values may miss K by ~1e-14


# ------------------------------------------------------------ Stage B: the real oracle


def to_units(matrix: np.ndarray, K: float, scale: int) -> tuple[np.ndarray, int]:
    """Distances and K as whole numbers. scale = 1000 turns km into metres: exact for our data."""
    scaled = np.asarray(matrix, dtype=float) * scale
    if not np.allclose(scaled, np.rint(scaled), rtol=0, atol=1e-6):
        raise ValueError(f"Distances are not whole numbers when multiplied by {scale}.")
    return np.rint(scaled).astype(int), floor(K * scale + 1e-6)


def cost_bits(units: np.ndarray, K_units: int) -> int:
    """Size of the cost register: it must hold cost - (K + 1) of every tour without overflow.

    A tour leaves and enters each place once, so the cheapest and the dearest way to assign a next
    place to every place bound the cost of all tours (found in polynomial time, no tour list).
    """
    bounds = []
    for no_loops, maximize in ((np.inf, False), (-np.inf, True)):
        roads = units.astype(float)
        np.fill_diagonal(roads, no_loops)
        chosen = linear_sum_assignment(roads, maximize=maximize)
        bounds.append(int(roads[chosen].sum()) - (K_units + 1))
    return 1 + max(
        (x if x >= 0 else ~x).bit_length() for x in bounds
    )  # 1 + for the sign


def visit_check(n: int) -> QuantumCircuit:
    """Step 1: flip `valid` if every city is visited exactly once. Qubits: route, n-1 flags, valid.

    Flag c flips at every stop in city c. With n-1 stops, all n-1 flags can only be 1 if each city is
    visited exactly once. The flags are 0 before and after, so the cost register lends its qubits.
    """
    m = stop_bits(n) * (n - 1)
    flags, valid = list(range(m, m + n - 1)), m + n - 1
    visits = QuantumCircuit(valid + 1)
    for city in range(1, n):
        for position in range(n - 1):
            visits.mcx(stop_qubits(position, n), flags[city - 1], ctrl_state=city - 1)

    check = QuantumCircuit(valid + 1, name="each city once?")
    check.compose(visits, inplace=True)
    check.mcx(flags, valid)
    check.compose(visits, inplace=True)  # clears the flags
    return check


def add_from_table(table: np.ndarray, bits: int, name: str) -> QuantumCircuit:
    """Look up table[x] for the stop qubits x and add it to the cost register.

    The register is in the Fourier basis, where adding d only turns cost qubit j by the angle
    2 pi d / 2^(j+1). A diagonal gate holds that angle for every x: this is the look-up table.
    """
    selectors = int(log2(len(table)))
    circuit = QuantumCircuit(selectors + bits, name=name)
    for j in range(bits):
        half = pi * (table % 2 ** (j + 1)) / 2 ** (j + 1)
        phases = np.exp(
            1j * np.stack([-half, half], axis=1)
        ).ravel()  # cost qubit 0 or 1, for each x
        turn = QuantumCircuit(1 + selectors, name=f"turn 2pi d/2^{j + 1}")
        turn.append(DiagonalGate(phases), range(1 + selectors))
        circuit.append(turn.to_gate(), [selectors + j, *range(selectors)])
    return circuit


def add_tour_cost(units: np.ndarray, K_units: int, bits: int) -> QuantumCircuit:
    """Step 2: cost register = cost of the tour - (K + 1). Qubits: route, cost."""
    n, m = len(units), stop_bits(len(units)) * (len(units) - 1)
    unused = (0, 2 ** stop_bits(n) - (n - 1))  # bit patterns that are no city
    between = np.pad(
        units[1:, 1:].T, unused
    ).ravel()  # x = this stop + 2^bits * next stop
    roads = [("0,s1", [0], np.pad(units[START, 1:], unused))]
    roads += [(f"s{k + 1},s{k + 2}", [k, k + 1], between) for k in range(n - 2)]
    roads += [(f"s{n - 1},0", [n - 2], np.pad(units[1:, START], unused))]

    circuit = QuantumCircuit(m + bits)
    cost = list(range(m, m + bits))
    circuit.h(cost)  # Fourier basis of 0
    for name, stops, table in roads:
        selectors = [q for stop in stops for q in stop_qubits(stop, n)]
        circuit.append(
            add_from_table(table, bits, f"+ d({name})").to_gate(), selectors + cost
        )

    subtract = QuantumCircuit(bits, name="- (K+1)")
    for j in range(bits):
        subtract.p(-2 * pi * ((K_units + 1) % 2 ** (j + 1)) / 2 ** (j + 1), j)
    circuit.append(subtract.to_gate(), cost)

    to_binary = synth_qft_full(bits, do_swaps=False, inverse=True)
    to_binary.name = "inverse QFT"
    circuit.append(to_binary.to_gate(), cost)
    return circuit


def threshold_oracle(matrix: np.ndarray, K: float, scale: int = 1000) -> QuantumCircuit:
    """Stage B oracle: multiply every valid tour with cost <= K by -1 and leave the rest unchanged."""
    check_matrix(matrix)
    n, m = len(matrix), stop_bits(len(matrix)) * (len(matrix) - 1)
    units, K_units = to_units(matrix, K, scale)
    bits = max(cost_bits(units, K_units), n - 1)  # visit_check borrows n-1 cost qubits
    route, cost, valid = (
        QuantumRegister(m, "route"),
        QuantumRegister(bits, "cost"),
        QuantumRegister(1, "valid"),
    )

    check = visit_check(n).to_gate()
    add = add_tour_cost(units, K_units, bits)
    oracle = QuantumCircuit(route, cost, valid, name="oracle")
    oracle.append(check, [*route, *cost[: n - 1], *valid])
    oracle.compose(add, [*route, *cost], inplace=True)
    oracle.cz(valid[0], cost[-1])  # the top cost qubit is the sign
    oracle.compose(add.inverse(), [*route, *cost], inplace=True)
    oracle.append(check, [*route, *cost[: n - 1], *valid])
    return oracle


# ------------------------------------------- brute-force answer key and the Stage A oracle


def good_tours(matrix: np.ndarray, K: float) -> list[Tour]:
    """Tours with cost <= K, cheapest first (classical, from brute force)."""
    _, _, all_results = solve_brute_force(matrix)
    return [
        tour
        for tour, cost in sorted(all_results, key=lambda r: r[1])
        if cost <= K + COST_TOLERANCE
    ]


def lookup_oracle(tours: Sequence[Tour], n: int) -> QuantumCircuit:
    """Stage A oracle on m = 2(n-1) qubits: it is told the good tours and multiplies them by -1.

    Only the tests still use it: the Stage B oracle must do the same without being told.
    Per tour: X on the qubits whose bit is 0 (so the tour's state becomes |11...1>),
    a multi-controlled Z (phase pi only on |11...1>), then the same X gates to undo.
    """
    m = 2 * (n - 1)
    oracle = QuantumCircuit(m, name="oracle")
    for tour in tours:
        label = encode_tour(tour, n)
        zeros = [
            m - 1 - i for i, bit in enumerate(label) if bit == "0"
        ]  # char i = qubit m-1-i
        if zeros:
            oracle.x(zeros)
        oracle.mcp(pi, list(range(m - 1)), m - 1)
        if zeros:
            oracle.x(zeros)
    return oracle
