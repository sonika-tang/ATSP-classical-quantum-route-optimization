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

This module only builds and inspects the operator (the observable). It does not create a
circuit; circuit.py does. build_cost_hamiltonian chains the whole classical pipeline:

    matrix -> qubo_builder.build_qubo -> ising.qubo_to_ising -> ising_to_sparse_pauli_op
"""

from collections.abc import Iterable

import numpy as np
from qiskit.quantum_info import SparsePauliOp

from atsp.qaoa.ising import IsingModel, qubo_to_ising
from atsp.qaoa.qubo_builder import build_qubo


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


def build_cost_hamiltonian(
    matrix: np.ndarray, penalty_weight: float | None = None
) -> SparsePauliOp:
    """Cost Hamiltonian H_C (real cost units) for this matrix and penalty weight.

    penalty_weight may be omitted only for a 4-location (toy) matrix, where it defaults to
    qubo_builder.TOY_PENALTY_WEIGHT (20); build_qubo raises ValueError for any other size.
    """
    return ising_to_sparse_pauli_op(qubo_to_ising(build_qubo(matrix, penalty_weight)))


def identity_mask(cost_op: SparsePauliOp) -> np.ndarray:
    """True for every term of cost_op that is the identity (no X and no Z on any qubit)."""
    return ~(cost_op.paulis.z.any(axis=1) | cost_op.paulis.x.any(axis=1))


def identity_offset(cost_op: SparsePauliOp) -> float:
    """Sum of the identity coefficients (real part).

    For a diagonal (I/Z) operator this is the energy of the uniform superposition |+>^n,
    because every Z term has expectation 0 there.
    """
    return float(cost_op.coeffs.real[identity_mask(cost_op)].sum())
