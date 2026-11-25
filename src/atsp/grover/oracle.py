"""Threshold oracle: flip the phase of every bitstring that encodes a valid tour with cost <= K.

Stage A (this file for now): the good tours come from the brute-force list, so the oracle
is told the answers. It proves the Grover pipeline works; Stage B will compute costs itself.
"""

from collections.abc import Sequence
from math import pi

import numpy as np
from qiskit import QuantumCircuit

from atsp.bruteforce import solve_brute_force
from atsp.core import Tour
from atsp.grover.encoding import encode_tour

COST_TOLERANCE = 1e-9  # float sums of km values may miss K by ~1e-14


def good_tours(matrix: np.ndarray, K: float) -> list[Tour]:
    """Tours with cost <= K, cheapest first (classical, from brute force)."""
    _, _, all_results = solve_brute_force(matrix)
    return [tour for tour, cost in sorted(all_results, key=lambda r: r[1]) if cost <= K + COST_TOLERANCE]


def lookup_oracle(tours: Sequence[Tour], n: int) -> QuantumCircuit:
    """Stage A oracle on m = 2(n-1) qubits: multiply the basis state of each given tour by -1.

    Per tour: X on the qubits whose bit is 0 (so the tour's state becomes |11...1>),
    a multi-controlled Z (phase pi only on |11...1>), then the same X gates to undo.
    """
    m = 2 * (n - 1)
    oracle = QuantumCircuit(m, name="oracle")
    for tour in tours:
        label = encode_tour(tour, n)
        zeros = [m - 1 - i for i, bit in enumerate(label) if bit == "0"]  # char i = qubit m-1-i
        if zeros:
            oracle.x(zeros)
        oracle.mcp(pi, list(range(m - 1)), m - 1)
        if zeros:
            oracle.x(zeros)
    return oracle
