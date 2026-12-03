"""QAOA circuit construction: cost Hamiltonian -> scaled ansatz -> transpiled circuit, plus the
helpers that map a flat parameter vector to (betas, gammas), add measurements for a Sampler, and
count circuit resources.

    matrix -> qiskit_operator.build_cost_hamiltonian_model   (CostHamiltonian, preferred)
           or qiskit_operator.build_cost_hamiltonian         (bare SparsePauliOp, still accepted)
           -> build_qaoa_circuit                             (estimator circuit, scale)
           -> measured_circuit                               (sampler circuit)

The state (p = reps layers; `reps` is Qiskit's name for the depth p):

    |gamma, beta> = prod_{l=1..p} U_B(beta_l) U_C(gamma_l) |+>^n
    U_C(gamma) = exp(-i gamma H_C / s)      ->  RZ(2 gamma h_i / s), RZZ(2 gamma J_ij / s)
    U_B(beta)  = exp(-i beta sum_q X_q)     ->  RX(2 beta) on every qubit

built by qiskit.circuit.library.qaoa_ansatz: one H per qubit, then per layer the cost terms
followed by the mixer. The identity term E0 I of H_C becomes only the global phase
exp(-i gamma E0 / s); no expectation value or measurement can see it.

Input: build_qaoa_ansatz / build_qaoa_circuit take either a qiskit_operator.CostHamiltonian
(recommended: its `operator` and `scale` are used as they are) or a bare SparsePauliOp (whose
scale is computed with the same rule). Both give the identical circuit.

Scaling: the circuit is built from H_C / s with s = qiskit_operator.hamiltonian_scale(H_C), the
largest |coefficient| of the non-identity terms (the one authoritative rule; 24.25 for the toy at
lambda = 20, 88.2045 for the real matrix at lambda = 36.764375). It is computed from each
operator, never reused, and only sets the angle convention:

    cost layer = exp(-i gamma H_C / s) = exp(-i gamma_physical H_C),  gamma_physical = gamma / s

Energies are NOT scaled: estimators evaluate the UNSCALED H_C (offset included once), so the
optimizer's objective stays in real cost units. normalized energy = <H_C> / s is only reported.

Parameter order: a parameter vector follows circuit.parameters, which Qiskit sorts by vector
name and then by NUMERIC index: [beta_0, ..., beta_{p-1}, gamma_0, ..., gamma_{p-1}] (beta first;
beta[10] follows beta[9]). split_params / join_params / bind_params convert by parameter kind,
never by position, and every optimizer, gradient and saved history uses this same order.

Estimator vs Sampler: build_qaoa_circuit returns the ESTIMATOR circuit (no classical bits, no
measurements). measured_circuit(circuit) returns a new SAMPLER copy with measure_all (one
classical bit per qubit, so bitstrings keep qubit 0 as the rightmost character); the estimator
circuit is never modified.

Resources: resource_counts(circuit, source) labels each count with where it comes from
(LOGICAL ansatz, TRANSPILED estimator circuit or MEASURED sampler circuit); qaoa_resource_report
gives all three for one Hamiltonian and depth. Transpilation always uses BASIS_GATES with
TRANSPILE_OPTIMIZATION_LEVEL and TRANSPILE_SEED, so counts are reproducible. They are circuit
sizes only: no simulator time is reported as hardware time.
"""

from collections.abc import Sequence
from numbers import Integral
from typing import Any

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Parameter
from qiskit.circuit.library import qaoa_ansatz
from qiskit.quantum_info import SparsePauliOp

from atsp.eval import metrics
from atsp.qaoa.qiskit_operator import CostHamiltonian, hamiltonian_scale

BASIS_GATES = ["cx", "rz", "sx", "x"]
TRANSPILE_OPTIMIZATION_LEVEL = 1
TRANSPILE_SEED = (
    0  # level 1 without a coupling map is deterministic; the seed makes it explicit
)
# Names qaoa_ansatz gives its two ParameterVectors (Qiskit-defined, hence the Greek letters).
BETA_NAME = "β"
GAMMA_NAME = "γ"

# Where a resource count comes from (resource_counts / qaoa_resource_report).
LOGICAL = "logical"  # qaoa_ansatz before transpilation: h, rz, rzz, rx
TRANSPILED = "transpiled"  # BASIS_GATES, no measurements: the estimator circuit
MEASURED = "measured"  # the transpiled circuit plus measure_all: the sampler circuit
RESOURCE_SOURCES = (LOGICAL, TRANSPILED, MEASURED)

HamiltonianInput = CostHamiltonian | SparsePauliOp


# ---------------------------------------------------------------------- Hamiltonian


def cost_operator(hamiltonian: HamiltonianInput) -> SparsePauliOp:
    """The UNSCALED cost operator H_C (identity offset included) to give an estimator.

    For a CostHamiltonian this is its `operator`; a SparsePauliOp is returned unchanged.
    """
    if isinstance(hamiltonian, CostHamiltonian):
        return hamiltonian.operator
    if isinstance(hamiltonian, SparsePauliOp):
        return hamiltonian
    raise TypeError(
        f"Expected a CostHamiltonian or SparsePauliOp, got {type(hamiltonian).__name__}."
    )


def _operator_and_scale(hamiltonian: HamiltonianInput) -> tuple[SparsePauliOp, float]:
    """(unscaled operator, scale s), both from qiskit_operator's one scaling rule."""
    if isinstance(hamiltonian, CostHamiltonian):
        return hamiltonian.operator, hamiltonian.scale
    operator = cost_operator(hamiltonian)
    return operator, hamiltonian_scale(operator)


def check_reps(reps: int) -> int:
    """reps (the QAOA depth p) as an int; raises ValueError unless it is an integer >= 1."""
    if isinstance(reps, bool) or not isinstance(reps, Integral) or reps < 1:
        raise ValueError(f"reps must be an integer >= 1, got {reps!r}.")
    return int(reps)


# ---------------------------------------------------------------------- circuit


def build_qaoa_ansatz(
    hamiltonian: HamiltonianInput, reps: int
) -> tuple[QuantumCircuit, float]:
    """Logical QAOA ansatz (h, rz, rzz, rx) for H_C / scale with `reps` layers, and scale.

    No measurements; 2 * reps parameters. The input Hamiltonian is not modified.
    """
    reps = check_reps(reps)
    operator, scale = _operator_and_scale(hamiltonian)
    return qaoa_ansatz(operator / scale, reps=reps), scale


def transpile_to_basis(circuit: QuantumCircuit) -> QuantumCircuit:
    """Transpile a circuit to BASIS_GATES with the project's fixed, reproducible settings."""
    return transpile(
        circuit,
        basis_gates=BASIS_GATES,
        optimization_level=TRANSPILE_OPTIMIZATION_LEVEL,
        seed_transpiler=TRANSPILE_SEED,
    )


def build_qaoa_circuit(
    hamiltonian: HamiltonianInput, reps: int
) -> tuple[QuantumCircuit, float]:
    """build_qaoa_ansatz transpiled to BASIS_GATES: the ESTIMATOR circuit.

    Returns (circuit, scale). The circuit has num_qubits qubits, no classical bits or
    measurements, and 2 * reps parameters in [betas..., gammas...] order. Evaluate it with the
    UNSCALED operator (cost_operator(hamiltonian)) to get energies in real cost units.
    """
    ansatz, scale = build_qaoa_ansatz(hamiltonian, reps)
    return transpile_to_basis(ansatz), scale


# ------------------------------------------------------------------ measurements


def has_measurements(circuit: QuantumCircuit) -> bool:
    """True if the circuit contains a measure instruction or any classical bit."""
    return circuit.num_clbits > 0 or "measure" in circuit.count_ops()


def measured_circuit(circuit: QuantumCircuit) -> QuantumCircuit:
    """The SAMPLER circuit: a copy of an estimator circuit with every qubit measured.

    measure_all adds one classical register "meas" with clbit k = qubit k, so a Qiskit
    bitstring shows qubit 0 as its rightmost character (solver.decode_counts reverses it).
    The input is not modified. Raises ValueError if it already has measurements or clbits.
    """
    if has_measurements(circuit):
        raise ValueError(
            "The circuit already has measurements or classical bits; pass the estimator "
            "circuit from build_qaoa_circuit."
        )
    return circuit.measure_all(inplace=False)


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


def bind_params(circuit: QuantumCircuit, params: np.ndarray) -> QuantumCircuit:
    """A copy of circuit with params (circuit.parameters order) assigned; input unchanged."""
    return circuit.assign_parameters(check_params(circuit, params))


# -------------------------------------------------------------------- resources


def circuit_resources_with_gate_counts(circuit: QuantumCircuit) -> dict[str, Any]:
    """atsp.eval.metrics.circuit_resources (qubits, depth, gates) plus per-gate counts.

    Kept unchanged because run results, the API and the benchmark records use these keys
    (solver.QAOARunResult.resources describes the TRANSPILED estimator circuit).
    """
    resources = metrics.circuit_resources(circuit)
    resources["gate_counts"] = dict(circuit.count_ops())
    return resources


def two_qubit_gate_count(circuit: QuantumCircuit) -> int:
    """Instructions acting on exactly two qubits (barriers and other directives excluded)."""
    return sum(
        1
        for instruction in circuit.data
        if len(instruction.qubits) == 2
        and not getattr(instruction.operation, "_directive", False)
    )


def resource_counts(circuit: QuantumCircuit, source: str) -> dict[str, Any]:
    """Labelled resource counts of one circuit.

    source names what was measured: LOGICAL, TRANSPILED or MEASURED. "gates" is
    circuit.size() (directives such as barriers excluded, measure instructions included);
    "measurements" counts the measure instructions separately; "depth" is circuit.depth().
    """
    if source not in RESOURCE_SOURCES:
        raise ValueError(f"source must be one of {RESOURCE_SOURCES}, got {source!r}.")
    counts = dict(circuit.count_ops())
    counts.pop("barrier", None)
    return {
        "source": source,
        "qubits": circuit.num_qubits,
        "clbits": circuit.num_clbits,
        "depth": circuit.depth(),
        "gates": circuit.size(),
        "two_qubit_gates": two_qubit_gate_count(circuit),
        "measurements": counts.get("measure", 0),
        "parameters": circuit.num_parameters,
        "gate_counts": counts,
    }


def qaoa_resource_report(hamiltonian: HamiltonianInput, reps: int) -> dict[str, Any]:
    """Resources of the logical, transpiled (estimator) and measured (sampler) circuits.

    All three come from one build, with the fixed transpilation settings recorded alongside.
    """
    logical, scale = build_qaoa_ansatz(hamiltonian, reps)
    transpiled = transpile_to_basis(logical)
    return {
        "reps": check_reps(reps),
        "scale": scale,
        "transpilation": {
            "basis_gates": list(BASIS_GATES),
            "optimization_level": TRANSPILE_OPTIMIZATION_LEVEL,
            "seed_transpiler": TRANSPILE_SEED,
        },
        LOGICAL: resource_counts(logical, LOGICAL),
        TRANSPILED: resource_counts(transpiled, TRANSPILED),
        MEASURED: resource_counts(measured_circuit(transpiled), MEASURED),
    }
