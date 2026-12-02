"""Gradients of the QAOA objective E(theta) = <psi(theta)| H_C |psi(theta)> for gradient-based
optimizers (Adam).

Why not shift each beta / gamma by +-pi/2? The two-term parameter-shift rule
dF/dt = [F(t + pi/2) - F(t - pi/2)] / 2 is exact only for a gate exp(-i t P / 2) whose generator
P/2 has the two eigenvalues +-1/2. A QAOA layer parameter is shared by many gates with DIFFERENT
coefficients: gamma_k appears in RZ(2 gamma_k h_i / s) and RZZ(2 gamma_k J_ij / s) for every
Ising term, so E as a function of gamma_k contains many non-integer frequencies and a single
+-pi/2 shift of gamma_k is wrong (tests/test_qaoa_gradients.py demonstrates the error).

PARAMETER_SHIFT (exact): every parameterized gate g of the circuit that is actually evaluated
(the transpiled circuit, where each is an RZ whose angle is t_g = a_g theta_k + b_g) gets its own
angle; each t_g is shifted by +-pi/2 (exact for that gate), and the chain rule combines them:

    dE/dtheta_k = sum_g a_g [F(t + pi/2 e_g) - F(t - pi/2 e_g)] / 2,   a_g = dt_g/dtheta_k

Cost: 2 G circuit executions per gradient (G = 116 gates at p = 1 on 16 qubits), sent to the
estimator as ONE batched call. It is exact for an exact (precision 0) estimator, as both
simulators of primitives.py are; for a shot-based estimator each term would be an unbiased but
noisy estimate.

FINITE_DIFFERENCE (approximate, explicit): central differences of E itself with step h,
2 P objective evaluations (P = 2p). Its truncation error is O(h^2) and it is only sensible
with an exact objective; with shot noise the error would grow like sigma / h.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterExpression, ParameterVector
from qiskit.primitives import BaseEstimatorV2
from qiskit.quantum_info import SparsePauliOp

PARAMETER_SHIFT = "parameter_shift"
FINITE_DIFFERENCE = "finite_difference"
GRADIENT_METHODS = (PARAMETER_SHIFT, FINITE_DIFFERENCE)
SHIFT = np.pi / 2

# Gates exp(-i t P / 2) with a single Pauli generator P (eigenvalues of P/2: +-1/2). P(t) equals
# RZ(t) up to a global phase, which no expectation value can see.
SHIFTABLE_GATES = frozenset({"rz", "rx", "ry", "rzz", "rxx", "ryy", "rzx", "p"})


@dataclass(frozen=True)
class GateParameterMap:
    """The circuit with one free angle per parameterized gate, and how those angles depend on
    the circuit parameters: t = offsets + jacobian @ theta (theta in circuit.parameters order).
    """

    circuit: QuantumCircuit  # parameters: one per gate, in gate order
    jacobian: np.ndarray  # (G, P), dt_g / dtheta_k
    offsets: np.ndarray  # (G,), t_g at theta = 0

    @property
    def num_gates(self) -> int:
        return len(self.offsets)

    def gate_angles(self, params: np.ndarray) -> np.ndarray:
        return self.offsets + self.jacobian @ np.asarray(params, dtype=float)


def gate_parameter_map(circuit: QuantumCircuit) -> GateParameterMap:
    """Give every parameterized gate of `circuit` its own angle.

    Raises ValueError for a gate the two-term rule does not cover, for an angle that depends on
    more than one parameter, or for an angle that is not linear in its parameter.
    """
    params = list(circuit.parameters)
    index = {param: k for k, param in enumerate(params)}
    gates = [
        inst
        for inst in circuit.data
        if any(
            isinstance(p, ParameterExpression) and p.parameters
            for p in inst.operation.params
        )
    ]
    angles = ParameterVector("t", len(gates))
    jacobian = np.zeros((len(gates), len(params)))
    offsets = np.zeros(len(gates))

    unrolled = circuit.copy_empty_like()
    unrolled.global_phase = 0  # a (parameterized) global phase never changes <H>
    g = 0
    for inst in circuit.data:
        op = inst.operation
        if not any(
            isinstance(p, ParameterExpression) and p.parameters for p in op.params
        ):
            unrolled.append(op, inst.qubits, inst.clbits)
            continue
        if op.name not in SHIFTABLE_GATES or len(op.params) != 1:
            raise ValueError(
                f"Gate {op.name!r} is not covered by the two-term parameter-shift rule."
            )
        expr = op.params[0]
        if len(expr.parameters) != 1:
            raise ValueError(f"Angle {expr} depends on several parameters.")
        (theta,) = expr.parameters
        slope = expr.gradient(theta)
        if isinstance(slope, ParameterExpression) and slope.parameters:
            raise ValueError(f"Angle {expr} is not linear in {theta}.")
        jacobian[g, index[theta]] = float(slope)
        offsets[g] = float(expr.bind({theta: 0.0}))
        new_op = op.to_mutable()
        new_op.params = [angles[g]]
        unrolled.append(new_op, inst.qubits, inst.clbits)
        g += 1
    return GateParameterMap(unrolled, jacobian, offsets)


def parameter_shift_gradient(
    gate_map: GateParameterMap,
    params: np.ndarray,
    cost_op: SparsePauliOp,
    estimator: BaseEstimatorV2,
) -> tuple[np.ndarray, int]:
    """(exact dE/dtheta in circuit.parameters order, circuit executions used = 2 G).

    All 2 G shifted circuits go to the estimator as one batched primitive call.
    """
    angles = gate_map.gate_angles(params)
    n = gate_map.num_gates
    shifted = np.repeat(angles[None, :], 2 * n, axis=0)
    rows = np.arange(n)
    shifted[2 * rows, rows] += SHIFT
    shifted[2 * rows + 1, rows] -= SHIFT
    result = estimator.run([(gate_map.circuit, cost_op, shifted)]).result()
    values = np.asarray(result[0].data.evs, dtype=float).reshape(-1)
    with np.errstate(
        invalid="ignore"
    ):  # inf - inf -> nan; callers reject non-finite output
        per_gate = (values[0::2] - values[1::2]) / 2
        return gate_map.jacobian.T @ per_gate, 2 * n


def finite_difference_gradient(
    energies: Callable[[np.ndarray], np.ndarray], params: np.ndarray, step: float
) -> tuple[np.ndarray, int]:
    """(central-difference estimate of dE/dtheta, objective evaluations used = 2 P).

    `energies` evaluates E at a batch of parameter vectors (rows).
    """
    params = np.asarray(params, dtype=float)
    p = len(params)
    points = np.repeat(params[None, :], 2 * p, axis=0)
    rows = np.arange(p)
    points[2 * rows, rows] += step
    points[2 * rows + 1, rows] -= step
    values = energies(points)
    with np.errstate(invalid="ignore"):  # callers reject non-finite output
        return (values[0::2] - values[1::2]) / (2 * step), 2 * p
