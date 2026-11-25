"""Grover diffuser (inversion about the mean, 2|s><s| - I) that amplifies the states marked by the oracle."""



from math import pi

from qiskit import QuantumCircuit


def diffuser(num_qubits):
    """Create a Grover diffuser for the given number of qubits."""

    if num_qubits < 2:
        raise ValueError("The diffuser needs at least 2 qubits.")

    circuit = QuantumCircuit(num_qubits)

    # Apply Hadamard gates to all qubits
    circuit.h(range(num_qubits))

    # Apply X gates to all qubits
    circuit.x(range(num_qubits))

    # Apply a multi-controlled Z operation
    # The last qubit is the target and all other qubits are controls.
    target = num_qubits - 1
    controls = list(range(num_qubits - 1))

    circuit.h(target)
    circuit.mcx(controls, target)
    circuit.h(target)

    # Reverse the X gates.
    circuit.x(range(num_qubits))

    # Reverse the Hadamard gates.
    circuit.h(range(num_qubits))

    # Match the exact convention: 2|s><s| - I.
    circuit.global_phase = pi

    return circuit
