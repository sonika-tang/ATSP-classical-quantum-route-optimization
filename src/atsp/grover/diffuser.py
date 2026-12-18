"""Grover diffuser over all bitstrings: 2|s><s| - I, with |s> = H^n |0...0> the uniform
superposition. It reflects every amplitude about the mean, which amplifies the states the oracle
has marked. (start_state.tour_diffuser is the same reflection about the valid-tour state.)"""

from math import pi

from qiskit import QuantumCircuit


def diffuser(num_qubits: int) -> QuantumCircuit:
    """H^n X^n (multi-controlled Z) X^n H^n: the controlled Z flips the sign of |0...0> only
    (after the X gates), i.e. I - 2|0><0|; the global phase pi turns that into 2|0><0| - I, and
    the H layers move the reflection from |0...0> to |s>."""
    if num_qubits < 2:
        raise ValueError("The diffuser needs at least 2 qubits.")
    circuit = QuantumCircuit(num_qubits)
    target, controls = num_qubits - 1, list(range(num_qubits - 1))
    circuit.h(range(num_qubits))
    circuit.x(range(num_qubits))
    circuit.h(target)  # H X H = Z: the multi-controlled X becomes a multi-controlled Z
    circuit.mcx(controls, target)
    circuit.h(target)
    circuit.x(range(num_qubits))
    circuit.h(range(num_qubits))
    circuit.global_phase = pi
    return circuit
