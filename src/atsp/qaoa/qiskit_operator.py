"""Ising model -> Qiskit SparsePauliOp cost Hamiltonian, and the conventions that connect it to
assignments, basis states and measured bitstrings.

    H_C = E0 * I + sum_i h_i Z_i + sum_{i<j} J_ij Z_i Z_j

The coefficients are taken unchanged from an IsingModel (ising.qubo_to_ising); nothing is
recomputed, rounded or simplified here.

Responsibilities (pipeline: matrix -> qubo_builder.build_qubo -> ising.qubo_to_ising -> here):
    qubo.py / qubo_builder.py   QUBO coefficients (c, a_i, b_ij)          plain Python
    ising.py                    x = (1 - Z)/2 conversion -> (E0, h_i, J_ij)  plain Python
    qiskit_operator.py          (E0, h, J) -> SparsePauliOp; bit order; energies of an operator
    circuit.py                  QAOA circuit from cost_op / scale (scale: hamiltonian_scale here)

Energies. Four quantities are kept apart, and the offset is applied exactly ONCE:
    1. operator part   H' = sum h_i Z_i + sum J_ij Z_i Z_j            without_identity(op)
    2. offset          E0, the identity coefficient                     identity_offset(op)
    3. QUBO energy     Q(x) = E0 + <x|H'|x> = <x|H_C|x>                  operator_energy(op, x)
    4. circuit scale   s = max |coefficient| of H' (hamiltonian_scale); the circuit evolves
                       exp(-i gamma H_C / s)
The operator built here ALWAYS contains the identity term, so an estimator evaluating
<psi|H_C|psi> already returns real cost units (km) with E0 included; never add E0 again.
Inside the circuit the identity only contributes a global phase exp(-i gamma E0 / s), which no
measurement or expectation value can see, so it is harmless there. Scaling affects only the
angle convention (gamma_physical = gamma / s); energies are evaluated with the UNSCALED operator.

Qubit and bit order (the authoritative variable order is encoding.py's city-major index):
- variable k = x[city, position] with k = (city - 1) * (n - 1) + position  ->  qubit k;
- Qiskit labels are little-endian: the RIGHTMOST character of a Pauli string acts on qubit 0,
  so the Z of qubit k sits at string position num_qubits - 1 - k:
      3 qubits:  Z on q0 -> "IIZ",  Z on q2 -> "ZII",  Z on q0 and q1 -> "IZZ";
- the computational-basis index of an assignment is sum(bit_k << k) (bits_to_basis_index);
- a measured Qiskit bitstring prints qubit 0 LAST, so bitstring = reversed(bits)
  (bits_to_bitstring / bitstring_to_bits; solver.decode_counts uses the same reversal).
Worked example, 5 locations: tour S -> 2 -> 4 -> 3 -> 1 -> S sets x[2,1], x[4,2], x[3,3], x[1,4],
i.e. qubits 4, 13, 10, 3; basis index 2^3 + 2^4 + 2^10 + 2^13 = 9240; bitstring
"0010010000011000" (qubit 15 first ... qubit 0 last).
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
from qiskit.quantum_info import SparsePauliOp

from atsp.qaoa.encoding import validate_bits, variable_city_position
from atsp.qaoa.ising import IsingModel, qubo_to_ising
from atsp.qaoa.qubo import QUBO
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
    and quadratic terms whose coefficient is exactly 0 are omitted; no tolerance is applied,
    because dropping a small but non-zero coefficient would change the Hamiltonian. Every label
    is unique (one dict entry per qubit or pair), so no two terms need combining.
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
    """Cost Hamiltonian H_C (real cost units, identity offset included) for this matrix and
    penalty weight. Same operator as build_cost_hamiltonian_model(...).operator.

    penalty_weight may be omitted only for a 4-location (toy) matrix, where it defaults to
    qubo_builder.TOY_PENALTY_WEIGHT (20); build_qubo raises ValueError for any other size.
    """
    return ising_to_sparse_pauli_op(qubo_to_ising(build_qubo(matrix, penalty_weight)))


# ------------------------------------------------------------------ identity / offset


def identity_mask(cost_op: SparsePauliOp) -> np.ndarray:
    """True for every term of cost_op that is the identity (no X and no Z on any qubit)."""
    return ~(cost_op.paulis.z.any(axis=1) | cost_op.paulis.x.any(axis=1))


def identity_offset(cost_op: SparsePauliOp) -> float:
    """Sum of the identity coefficients (real part): the offset E0.

    For a diagonal (I/Z) operator this is the energy of the uniform superposition |+>^n,
    because every Z term has expectation 0 there.
    """
    return float(cost_op.coeffs.real[identity_mask(cost_op)].sum())


def without_identity(cost_op: SparsePauliOp) -> SparsePauliOp:
    """The operator part H' (every non-identity term, unchanged): cost_op = E0 I + H'.

    Use it when an offset-free operator is needed; energies of H' must have identity_offset
    added back to be QUBO energies.
    """
    return cost_op[~identity_mask(cost_op)]


def hamiltonian_scale(cost_op: SparsePauliOp) -> float:
    """The circuit scale s: the largest |coefficient| over the NON-identity terms of cost_op.

    This is the one scaling rule of the project. circuit.build_qaoa_circuit evolves
    exp(-i gamma cost_op / s) and CostHamiltonian.scale returns the same value. The identity
    (offset E0) is excluded, so s depends only on h_i and J_ij: 24.25 for the toy matrix at
    lambda = 20, 88.2045 for the real matrix at lambda = 36.764375. Energies are never divided
    by s; it only sets the gamma angle convention (gamma_physical = gamma / s).

    Raises ValueError if cost_op has no non-zero non-identity term (nothing to optimize).
    """
    scale = float(np.abs(cost_op.coeffs[~identity_mask(cost_op)]).max(initial=0.0))
    if scale == 0:
        raise ValueError(
            "cost_op has no non-zero non-identity terms; nothing to optimize."
        )
    return scale


# ------------------------------------------------------------------ bit order


def bits_to_basis_index(bits: Sequence[int]) -> int:
    """Computational-basis index of an assignment: sum(bit_k << k) (qubit 0 least significant)."""
    return sum(bit << k for k, bit in enumerate(validate_bits(bits, len(bits))))


def basis_index_to_bits(index: int, num_qubits: int) -> tuple[int, ...]:
    """Inverse of bits_to_basis_index: bits[k] = (index >> k) & 1."""
    if not 0 <= index < 2**num_qubits:
        raise ValueError(f"Basis index {index} is outside 0..{2**num_qubits - 1}.")
    return tuple((index >> k) & 1 for k in range(num_qubits))


def bits_to_bitstring(bits: Sequence[int]) -> str:
    """Assignment -> Qiskit measurement string (qubit 0 is the LAST character)."""
    return "".join(str(bit) for bit in reversed(validate_bits(bits, len(bits))))


def bitstring_to_bits(bitstring: str) -> tuple[int, ...]:
    """Qiskit measurement string -> assignment (bits[k] = qubit k = variable k)."""
    if not bitstring or set(bitstring) - {"0", "1"}:
        raise ValueError(
            f"Bitstring {bitstring!r} must be non-empty and contain only 0/1."
        )
    return tuple(int(char) for char in reversed(bitstring))


# ------------------------------------------------------------------ energies


def diagonal_energies(
    cost_op: SparsePauliOp, states: Sequence[int] | np.ndarray | None = None
) -> np.ndarray:
    """<k|cost_op|k> for basis indices k (default: all 2^n), without building a matrix.

    Entry k is the energy of the assignment with bit q = (k >> q) & 1 (Qiskit's convention),
    offset included. Raises ValueError unless cost_op is diagonal (I/Z only) and real.
    """
    if cost_op.paulis.x.any():
        raise ValueError("cost_op must contain only I and Z.")
    if np.abs(cost_op.coeffs.imag).max() > 0:
        raise ValueError("cost_op must have real coefficients.")
    states = (
        np.arange(2**cost_op.num_qubits)
        if states is None
        else np.asarray(states, dtype=np.int64)
    )
    energies = np.zeros(len(states))
    for z, coeff in zip(cost_op.paulis.z, cost_op.coeffs.real):  # z[q]: Z on qubit q
        term = np.full(len(states), coeff)
        for qubit in np.flatnonzero(z):
            term *= 1 - 2 * ((states >> qubit) & 1)
        energies += term
    return energies


def operator_energy(cost_op: SparsePauliOp, bits: Sequence[int]) -> float:
    """<x|cost_op|x> for one assignment x (offset included when cost_op has it)."""
    if len(bits) != cost_op.num_qubits:
        raise ValueError(f"Expected {cost_op.num_qubits} bits, got {len(bits)}.")
    return float(diagonal_energies(cost_op, [bits_to_basis_index(bits)])[0])


# ------------------------------------------------------------------ bundle


@dataclass(frozen=True)
class CostHamiltonian:
    """One cost Hamiltonian with everything the circuit and evaluation code may need.

    Nothing is stored twice: the offset, qubit count and scale are read from `operator` (and
    checked against `ising` on construction).
    """

    qubo: QUBO
    ising: IsingModel
    operator: SparsePauliOp  # E0 I + H', unscaled, real cost units
    num_cities: int  # locations including the start

    def __post_init__(self):
        if self.operator.num_qubits != self.ising.num_variables:
            raise ValueError("operator and Ising model have different qubit counts.")
        if identity_offset(self.operator) != self.ising.offset:
            raise ValueError("operator identity term differs from the Ising offset.")

    @property
    def num_qubits(self) -> int:
        return self.operator.num_qubits

    @property
    def offset(self) -> float:
        """E0: the identity coefficient (already inside `operator`)."""
        return identity_offset(self.operator)

    @property
    def penalty_weight(self) -> float | None:
        return self.qubo.penalty_weight

    @property
    def operator_without_identity(self) -> SparsePauliOp:
        return without_identity(self.operator)

    @property
    def scale(self) -> float:
        """The circuit scale s (hamiltonian_scale of `operator`): the factor
        circuit.build_qaoa_circuit divides by. Energies stay unscaled."""
        return hamiltonian_scale(self.operator)

    def qubit_variables(self) -> list[tuple[int, int, int]]:
        """(qubit, city, zero-based position) for every qubit, from encoding.py's mapping."""
        return [
            (k, *variable_city_position(k, self.num_cities))
            for k in range(self.num_qubits)
        ]

    def energy(self, bits: Sequence[int]) -> float:
        """Q(x) from the operator: E0 + <x|H'|x>."""
        return operator_energy(self.operator, bits)


def build_cost_hamiltonian_model(
    matrix: np.ndarray, penalty_weight: float | None = None
) -> CostHamiltonian:
    """QUBO, Ising model and operator of build_cost_hamiltonian, kept together."""
    qubo = build_qubo(matrix, penalty_weight)
    ising = qubo_to_ising(qubo)
    num_cities = int(np.shape(matrix)[0])
    return CostHamiltonian(qubo, ising, ising_to_sparse_pauli_op(ising), num_cities)
