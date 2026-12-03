"""QUBO -> Ising conversion (pure Python, no Qiskit).

The QUBO from qubo_builder.build_qubo is

    Q(x) = c + sum_i a_i x_i + sum_{i<j} b_ij x_i x_j,      x_i in {0, 1}.

Substituting x_i = (1 - Z_i) / 2, with Z_i in {+1, -1} (the eigenvalue of Pauli Z on
qubit i: |0> -> +1, |1> -> -1), gives the Ising form

    H(Z) = E0 + sum_i h_i Z_i + sum_{i<j} J_ij Z_i Z_j

with
    E0   = c + (1/2) sum_i a_i + (1/4) sum_{i<j} b_ij
    h_i  = -a_i / 2 - (1/4) sum_{j != i} b_ij      (every stored pair that contains i)
    J_ij = b_ij / 4

Derivation of one quadratic term:
    b x_i x_j = b (1 - Z_i)(1 - Z_j) / 4 = b/4 - (b/4) Z_i - (b/4) Z_j + (b/4) Z_i Z_j,
so each pair adds b/4 to E0, -b/4 to BOTH h_i and h_j, and b/4 to J_ij.
One linear term:  a x_i = a/2 - (a/2) Z_i.

For every binary x, H(Z(x)) == Q(x) exactly (up to float rounding): this is the same
function written in different variables. Variable i of the QUBO is spin/qubit i here; the
city-major ordering of encoding.py is kept unchanged.

Pair handling: the QUBO already stores each unordered pair once as (i, j), i < j (QUBO.add_quadratic
folds x_j x_i into it), so every interaction reaches exactly one J_ij here and both of its h
coefficients; nothing is combined twice and nothing is dropped. Negative coefficients need no
special case: every formula above is linear in a_i and b_ij.

The offset E0 is part of the model, never dropped. calculate_ising_energy includes it by default;
include_offset=False gives the "operator part" sum h_i Z_i + sum J_ij Z_i Z_j alone, so that

    Q(x) = E0 + [sum_i h_i Z_i + sum_{i<j} J_ij Z_i Z_j]      (Z = 1 - 2x)

This is still a classical, diagonal energy function. qiskit_operator.ising_to_sparse_pauli_op
turns (E0, h, J) into Pauli Z / ZZ operators.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

from atsp.qaoa.encoding import validate_bits
from atsp.qaoa.qubo import QUBO

Spins = tuple[int, ...]


@dataclass
class IsingModel:
    """Coefficients of H(Z) = E0 + sum_i h_i Z_i + sum_{i<j} J_ij Z_i Z_j.

    Attributes:
        num_variables: Number of spins / qubits (9 for the toy ATSP).
        offset: The constant E0.
        linear: {i: h_i} for every i in 0 .. num_variables-1.
        quadratic: {(i, j): J_ij} with i < j, one entry per QUBO pair.
    """

    num_variables: int
    offset: float = 0.0
    linear: dict[int, float] = field(default_factory=dict)
    quadratic: dict[tuple[int, int], float] = field(default_factory=dict)


def qubo_to_ising(qubo: QUBO) -> IsingModel:
    """Convert a QUBO to the equivalent Ising model via x_i = (1 - Z_i) / 2.

    The QUBO stores each pair once as (i, j) with i < j, so every pair is applied to
    BOTH of its variables' h coefficients here.

    Raises:
        ValueError: For a pair that is not 0 <= i < j < n, a linear index outside 0..n-1, or
            a coefficient that is not finite (it would corrupt every energy).
    """
    n = qubo.num_variables
    for i, j in qubo.quadratic:
        if not (0 <= i < j < n):
            raise ValueError(f"QUBO pair {(i, j)} must satisfy 0 <= i < j < {n}.")
    for i in qubo.linear:
        if not 0 <= i < n:
            raise ValueError(f"QUBO linear index {i} is outside 0..{n - 1}.")
    values = [qubo.constant, *qubo.linear.values(), *qubo.quadratic.values()]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("QUBO has a non-finite (NaN or infinite) coefficient.")

    offset = qubo.constant
    linear = {i: 0.0 for i in range(n)}

    for i, a in qubo.linear.items():
        offset += a / 2
        linear[i] -= a / 2

    quadratic: dict[tuple[int, int], float] = {}
    for (i, j), b in qubo.quadratic.items():
        offset += b / 4
        linear[i] -= b / 4
        linear[j] -= b / 4
        quadratic[(i, j)] = b / 4

    return IsingModel(n, offset=offset, linear=linear, quadratic=quadratic)


def bits_to_spins(bits: Sequence[int], num_variables: int | None = None) -> Spins:
    """Map binary x_i to Z_i = 1 - 2 x_i (0 -> +1, 1 -> -1).

    Validated with encoding.validate_bits (same rules as calculate_qubo_energy):
    exactly num_variables 0/1 integers; strings and floats are rejected.
    If num_variables is None, any length is accepted.
    """
    length = len(bits) if num_variables is None else num_variables
    return tuple(1 - 2 * x for x in validate_bits(bits, length))


def calculate_ising_energy(
    bits: Sequence[int], ising: IsingModel, include_offset: bool = True
) -> float:
    """H(Z) = E0 + sum_i h_i Z_i + sum_{i<j} J_ij Z_i Z_j, for a binary assignment.

    Args:
        bits: The same binary assignment as for calculate_qubo_energy (element k = x_k).
        ising: Model from qubo_to_ising.
        include_offset: True (default): the full energy, equal to the QUBO energy Q(x).
            False: without E0, so that Q(x) = ising.offset + this value.

    Raises:
        TypeError / ValueError: If bits is not exactly ising.num_variables binary integers.
    """
    z = bits_to_spins(bits, ising.num_variables)
    energy = ising.offset if include_offset else 0.0
    energy += sum(h * z[i] for i, h in ising.linear.items())
    energy += sum(J * z[i] * z[j] for (i, j), J in ising.quadratic.items())
    return float(energy)
