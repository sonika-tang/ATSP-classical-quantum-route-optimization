"""Ising model -> Qiskit SparsePauliOp cost Hamiltonian.

    H_C = E0 * I + sum_i h_i Z_i + sum_{i<j} J_ij Z_i Z_j

The coefficients are taken unchanged from an IsingModel (ising.qubo_to_ising); nothing is
recomputed, rounded or simplified here.

Qubit ordering: logical variable i is qubit i. Qiskit labels are little-endian, i.e. the
RIGHTMOST character of a Pauli string acts on qubit 0, so the Z for qubit i sits at string
position num_qubits - 1 - i:

    3 qubits:  Z on q0 -> "IIZ",  Z on q2 -> "ZII",  Z on q0 and q1 -> "IZZ"

The same convention makes the computational-basis index of an assignment
    sum(bit << i for i, bit in enumerate(bits))
so diagonal entry [k, k] of the operator matrix is the Ising energy of assignment k.

This module only builds the operator (the observable). It does not create a circuit.
"""

from collections.abc import Iterable

from qiskit.quantum_info import SparsePauliOp

from atsp.qaoa.ising import IsingModel


def z_label(qubits: Iterable[int], num_qubits: int) -> str:
    """Pauli label with Z on the given qubits and I elsewhere, in Qiskit's order.

    z_label([0], 3) == "IIZ", z_label([2], 3) == "ZII", z_label([0, 1], 3) == "IZZ",
    z_label([], 3) == "III".
    """
    if num_qubits < 1:
        raise ValueError(f"Need at least one qubit, got {num_qubits}.")
    chars = ["I"] * num_qubits
    for q in qubits:
        if not 0 <= q < num_qubits:
            raise ValueError(f"Qubit {q} is outside 0..{num_qubits - 1}.")
        if chars[num_qubits - 1 - q] == "Z":
            raise ValueError(f"Qubit {q} appears twice.")
        chars[num_qubits - 1 - q] = "Z"  # qubit 0 is the rightmost character
    return "".join(chars)


def ising_to_sparse_pauli_op(ising: IsingModel) -> SparsePauliOp:
    """Build E0 I + sum h_i Z_i + sum J_ij Z_i Z_j as a SparsePauliOp on ising.num_variables qubits.

    Term order: identity first, then Z_i by increasing i, then Z_i Z_j by increasing (i, j).
    The identity term is always kept (it makes eigenvalues equal route distances). Linear
    and quadratic terms whose coefficient is exactly 0 are omitted; no tolerance is applied.
    The IsingModel is only read, never modified.
    """
    n = ising.num_variables
    terms: list[tuple[str, float]] = [(z_label([], n), float(ising.offset))]

    for i in sorted(ising.linear):
        h = float(ising.linear[i])
        if h != 0:
            terms.append((z_label([i], n), h))

    for i, j in sorted(ising.quadratic):
        if not i < j:
            raise ValueError(f"Quadratic pair {(i, j)} must have i < j.")
        coupling = float(ising.quadratic[(i, j)])
        if coupling != 0:
            terms.append((z_label([i, j], n), coupling))

    return SparsePauliOp.from_list(terms, num_qubits=n)
