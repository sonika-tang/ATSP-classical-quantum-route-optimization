"""QAOA circuit construction: cost Hamiltonian -> scaled ansatz -> transpiled circuit, plus the
helpers that map a flat parameter vector to (betas, gammas) and summarize circuit resources.

    matrix -> qiskit_operator.build_cost_hamiltonian      (= cost_op, real units)
           -> build_qaoa_circuit                          (circuit, scale)

Depth: `reps` (Qiskit's name) is the QAOA depth that papers and the reports call p.

Scaling: the circuit is built from cost_op / scale, where scale is the largest |coefficient| of
the non-identity terms. It is computed from each cost_op, never reused: 24.25 for the toy at
lambda = 20, 88.2045 for the real matrix at lambda = 36.764375. The gamma angles therefore stay
in a convenient range, and

    cost layer  = exp(-i gamma H_C / scale) = exp(-i gamma_physical H_C)
    gamma_physical    = gamma / scale
    normalized energy = <H_C> / scale

Parameter order: Qiskit sorts circuit parameters by name, so a parameter vector is
[beta_0, ..., beta_{p-1}, gamma_0, ..., gamma_{p-1}] (beta first). Check circuit.parameters.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Parameter
from qiskit.circuit.library import qaoa_ansatz
from qiskit.quantum_info import SparsePauliOp

from atsp.eval import metrics
from atsp.qaoa.qiskit_operator import identity_mask

BASIS_GATES = ["cx", "rz", "sx", "x"]
# Names qaoa_ansatz gives its two ParameterVectors (Qiskit-defined, hence the Greek letters).
BETA_NAME = "β"
GAMMA_NAME = "γ"


# ---------------------------------------------------------------------- scaling


def _scale_factor(cost_op: SparsePauliOp) -> float:
    """Largest |coefficient| over the non-identity terms."""
    scale = float(np.abs(cost_op.coeffs[~identity_mask(cost_op)]).max(initial=0.0))
    if scale == 0:
        raise ValueError(
            "cost_op has no non-zero non-identity terms; nothing to optimize."
        )
    return scale


# ---------------------------------------------------------------------- circuit


def build_qaoa_ansatz(
    cost_op: SparsePauliOp, reps: int
) -> tuple[QuantumCircuit, float]:
    """Logical QAOA ansatz (h, rz, rzz, rx) for cost_op / scale with `reps` layers, and scale."""
    if reps < 1:
        raise ValueError(f"reps must be at least 1, got {reps}.")
    scale = _scale_factor(cost_op)
    return qaoa_ansatz(cost_op / scale, reps=reps), scale


def transpile_to_basis(circuit: QuantumCircuit) -> QuantumCircuit:
    """Transpile a logical circuit to BASIS_GATES (optimization level 1)."""
    return transpile(circuit, basis_gates=BASIS_GATES, optimization_level=1)


def build_qaoa_circuit(
    cost_op: SparsePauliOp, reps: int
) -> tuple[QuantumCircuit, float]:
    """build_qaoa_ansatz transpiled to BASIS_GATES.

    Returns (circuit, scale). The circuit has cost_op.num_qubits qubits, no measurements and
    2 * reps parameters. cost_op itself is not modified.
    """
    ansatz, scale = build_qaoa_ansatz(cost_op, reps)
    return transpile_to_basis(ansatz), scale


# ------------------------------------------------------------------- parameters


def parameter_kind(parameter: Parameter) -> str:
    """Vector name of a circuit parameter: BETA_NAME or GAMMA_NAME."""
    name = parameter.vector.name if hasattr(parameter, "vector") else parameter.name
    if name not in (BETA_NAME, GAMMA_NAME):
        raise ValueError(
            f"Unexpected circuit parameter {parameter}; expected {BETA_NAME} or {GAMMA_NAME}."
        )
    return name


def check_params(circuit: QuantumCircuit, params: np.ndarray) -> np.ndarray:
    """params as a float array; raises ValueError unless it has one value per circuit parameter."""
    params = np.asarray(params, dtype=float)
    if params.shape != (circuit.num_parameters,):
        raise ValueError(
            f"Expected {circuit.num_parameters} parameters, got shape {params.shape}."
        )
    return params


def split_params(
    circuit: QuantumCircuit, params: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """(betas, gammas), each in layer order, from a vector in circuit.parameters order."""
    params = check_params(circuit, params)
    kinds = np.array([parameter_kind(parameter) for parameter in circuit.parameters])
    return params[kinds == BETA_NAME], params[kinds == GAMMA_NAME]


def join_params(
    circuit: QuantumCircuit, betas: Sequence[float], gammas: Sequence[float]
) -> np.ndarray:
    """Inverse of split_params: a vector in circuit.parameters order."""
    layers = circuit.num_parameters // 2
    if len(betas) != layers or len(gammas) != layers:
        raise ValueError(
            f"Expected {layers} betas and gammas, got {len(betas)} and {len(gammas)}."
        )
    values = {BETA_NAME: iter(betas), GAMMA_NAME: iter(gammas)}
    return np.array(
        [
            float(next(values[parameter_kind(parameter)]))
            for parameter in circuit.parameters
        ]
    )


# -------------------------------------------------------------------- resources


def circuit_resources_with_gate_counts(circuit: QuantumCircuit) -> dict[str, Any]:
    """atsp.eval.metrics.circuit_resources (qubits, depth, gates) plus per-gate counts."""
    resources = metrics.circuit_resources(circuit)
    resources["gate_counts"] = dict(circuit.count_ops())
    return resources
