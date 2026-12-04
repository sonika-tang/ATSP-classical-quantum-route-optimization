"""Grover start state and diffuser that contain only valid tours, for any number of locations.

The start state is the Fisher-Yates shuffle with quantum random numbers (README [7]): begin with the
tour 1, 2, ..., n-1 and, for i = 1, 2, ..., swap stop i with a random stop j <= i. Every value of j
happens at once, so the result is the equal superposition of all (n-1)! tours. No distances here.

Stops are numbered from 0. `helper` qubits hold j; they start at 0 and are 0 again at the end.
"""

from math import pi

from qiskit import QuantumCircuit
from qiskit.circuit.library import UniformSuperpositionGate


def stop_bits(n: int) -> int:
    """Qubits per stop: 2 for n = 4 and 5, as in grover.encoding."""
    return max(2, (n - 2).bit_length())


def stop_qubits(position: int, n: int) -> list[int]:
    """Qubits of one stop, lowest bit first, in the layout of grover.encoding."""
    first = stop_bits(n) * (n - 2 - position)
    return list(range(first, first + stop_bits(n)))


def tour_state(n: int) -> QuantumCircuit:
    """Prepare the equal superposition of all valid tours from |0...0>: route qubits, then helper."""
    m = stop_bits(n) * (n - 1)
    helper = list(range(m, m + stop_bits(n)))
    circuit = QuantumCircuit(m + len(helper), name="all valid tours")

    # The tour 1, 2, ..., n-1 (city c has code c - 1).
    circuit.x(
        [
            q
            for stop in range(n - 1)
            for bit, q in enumerate(stop_qubits(stop, n))
            if stop >> bit & 1
        ]
    )

    for i in range(1, n - 1):
        j_qubits = helper[: i.bit_length()]
        circuit.append(
            UniformSuperpositionGate(i + 1, len(j_qubits)), j_qubits
        )  # j = 0, 1, ..., i

        for j in range(i):  # swap stops i and j if the random number is j
            for a, b in zip(stop_qubits(i, n), stop_qubits(j, n)):
                circuit.cx(a, b)
                circuit.mcx([*j_qubits, b], a, ctrl_state=j | 1 << len(j_qubits))
                circuit.cx(a, b)

        for j in range(
            1, i + 1
        ):  # erase j: the city that began at stop i is now at stop j
            for bit, q in enumerate(j_qubits):
                if j >> bit & 1:
                    circuit.mcx(stop_qubits(j, n), q, ctrl_state=i)
    return circuit


def tour_diffuser(n: int) -> QuantumCircuit:
    """2|s><s| - I about the valid-tour superposition |s>: undo it, flip |0...0>, prepare it again."""
    start = tour_state(n)
    qubits = list(range(start.num_qubits))

    circuit = QuantumCircuit(len(qubits), name="diffuser", global_phase=pi)
    circuit.compose(start.inverse(), inplace=True)
    circuit.x(qubits)
    circuit.mcp(pi, qubits[:-1], qubits[-1])
    circuit.x(qubits)
    circuit.compose(start, inplace=True)
    return circuit
