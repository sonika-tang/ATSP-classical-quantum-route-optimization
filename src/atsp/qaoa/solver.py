"""QAOA solver: build the circuit, tune its angles with COBYLA, sample it on the simulator,
decode the samples into tours and score them against the brute-force optimum.

Pipeline:
    matrix -> build_qubo -> qubo_to_ising -> ising_to_sparse_pauli_op   (= cost_op, real units)
           -> build_qaoa_circuit -> optimize -> sample -> decode_counts -> compute_metrics
    (run_qaoa does all of it)

Scaling: the circuit is built from cost_op / scale, where scale is the largest |coefficient| of
the non-identity terms. It is computed from each cost_op, never reused: 24.25 for the toy at
lambda = 20, 88.2045 for the real matrix at lambda = 36.764375. The gamma angles therefore stay
in a convenient range, and

    cost layer  = exp(-i gamma H_C / scale) = exp(-i gamma_physical H_C)
    gamma_physical    = gamma / scale
    normalized energy = <H_C> / scale

The optimizer minimizes the physical <H_C> (UNSCALED cost_op, identity offset included).
Because scale > 0 is constant, this has the same minimizer as the normalized energy.

Parameter order: Qiskit sorts circuit parameters by name, so a parameter vector is
[beta_0, ..., beta_{p-1}, gamma_0, ..., gamma_{p-1}] (beta first). Check circuit.parameters.

Bit order: Qiskit displays qubit 0 as the RIGHTMOST character of a measured bitstring, so
decode_counts reverses each string before passing it to encoding.py (bits[k] = variable k).
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Parameter
from qiskit.circuit.library import qaoa_ansatz
from qiskit.primitives import StatevectorEstimator, StatevectorSampler
from qiskit.quantum_info import SparsePauliOp
from scipy.optimize import OptimizeResult, minimize

from atsp.bruteforce import solve_brute_force
from atsp.core import Tour, check_matrix, tour_cost
from atsp.eval import metrics
from atsp.qaoa.encoding import decode_assignment, is_valid_assignment, num_variables
from atsp.qaoa.hamiltonian import build_qubo
from atsp.qaoa.ising import qubo_to_ising
from atsp.qaoa.qiskit_operator import ising_to_sparse_pauli_op

BASIS_GATES = ["cx", "rz", "sx", "x"]
BETA_RANGE = (0.0, np.pi)  # the RX(2 beta) mixer repeats every pi in beta
GAMMA_RANGE = (0.0, 2 * np.pi)
OPTIMIZER = "COBYLA"

# How an optimizer run ended (OptimizerRun.termination).
CONVERGED = "converged"
MAX_EVALUATIONS = "max_evaluations"
OTHER_TERMINATION = "other"


# ------------------------------------------------------ Hamiltonian and circuit


def build_cost_hamiltonian(
    matrix: np.ndarray, penalty_weight: float | None = None
) -> SparsePauliOp:
    """Cost Hamiltonian H_C (real cost units) for this matrix and penalty weight.

    penalty_weight may be omitted only for a 4-location (toy) matrix; build_qubo raises
    ValueError for any other size.
    """
    return ising_to_sparse_pauli_op(qubo_to_ising(build_qubo(matrix, penalty_weight)))


def _scale_factor(cost_op: SparsePauliOp) -> float:
    """Largest |coefficient| over the non-identity terms."""
    non_identity = [
        abs(coeff)
        for pauli, coeff in zip(cost_op.paulis, cost_op.coeffs)
        if pauli.z.any() or pauli.x.any()
    ]
    scale = max(non_identity, default=0.0)
    if scale == 0:
        raise ValueError(
            "cost_op has no non-zero non-identity terms; nothing to optimize."
        )
    return float(scale)


def build_qaoa_ansatz(
    cost_op: SparsePauliOp, reps: int
) -> tuple[QuantumCircuit, float]:
    """Logical QAOA ansatz (h, rz, rzz, rx) for cost_op / scale with `reps` layers, and scale."""
    if reps < 1:
        raise ValueError(f"reps must be at least 1, got {reps}.")
    scale = _scale_factor(cost_op)
    return qaoa_ansatz(cost_op / scale, reps=reps), scale


def build_qaoa_circuit(
    cost_op: SparsePauliOp, reps: int
) -> tuple[QuantumCircuit, float]:
    """build_qaoa_ansatz transpiled to BASIS_GATES.

    Returns (circuit, scale). The circuit has cost_op.num_qubits qubits, no measurements and
    2 * reps parameters. cost_op itself is not modified.
    """
    ansatz, scale = build_qaoa_ansatz(cost_op, reps)
    circuit = transpile(ansatz, basis_gates=BASIS_GATES, optimization_level=1)
    return circuit, scale


def _parameter_kind(parameter: Parameter) -> str:
    """Vector name of a circuit parameter, "β" or "γ"."""
    name = parameter.vector.name if hasattr(parameter, "vector") else parameter.name
    if name not in ("β", "γ"):
        raise ValueError(f"Unexpected circuit parameter {parameter}; expected β or γ.")
    return name


def split_params(
    circuit: QuantumCircuit, params: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """(betas, gammas), each in layer order, from a vector in circuit.parameters order."""
    params = _check_params(circuit, params)
    kinds = np.array([_parameter_kind(parameter) for parameter in circuit.parameters])
    return params[kinds == "β"], params[kinds == "γ"]


def join_params(
    circuit: QuantumCircuit, betas: Sequence[float], gammas: Sequence[float]
) -> np.ndarray:
    """Inverse of split_params: a vector in circuit.parameters order."""
    layers = circuit.num_parameters // 2
    if len(betas) != layers or len(gammas) != layers:
        raise ValueError(
            f"Expected {layers} betas and gammas, got {len(betas)} and {len(gammas)}."
        )
    values = {"β": iter(betas), "γ": iter(gammas)}
    return np.array(
        [
            float(next(values[_parameter_kind(parameter)]))
            for parameter in circuit.parameters
        ]
    )


def _check_params(circuit: QuantumCircuit, params: np.ndarray) -> np.ndarray:
    params = np.asarray(params, dtype=float)
    if params.shape != (circuit.num_parameters,):
        raise ValueError(
            f"Expected {circuit.num_parameters} parameters, got shape {params.shape}."
        )
    return params


# ------------------------------------------------------- energy and optimizer


def expected_energy(
    circuit: QuantumCircuit,
    params: np.ndarray,
    cost_op: SparsePauliOp,
    estimator: StatevectorEstimator | None = None,
) -> float:
    """<psi(params)| cost_op |psi(params)>. Pass the UNSCALED cost_op to get real cost units.

    params follow circuit.parameters order ([betas..., gammas...]).
    """
    params = _check_params(circuit, params)
    estimator = estimator or StatevectorEstimator()
    result = estimator.run([(circuit, cost_op, params)]).result()
    return float(result[0].data.evs)


@dataclass
class OptimizerRun:
    """One COBYLA run (one restart). Returning parameters does NOT mean it converged."""

    initial_params: np.ndarray  # circuit.parameters order
    params: np.ndarray  # circuit.parameters order
    initial_energy: float
    energy: float  # final objective value (physical units)
    nfev: int
    success: bool  # as reported by scipy
    status: int
    message: str
    termination: str  # CONVERGED, MAX_EVALUATIONS or OTHER_TERMINATION


def classify_termination(
    result: OptimizeResult, maxiter: int, history: Sequence[float]
) -> str:
    """CONVERGED only if scipy reports success and every evaluated energy was finite."""
    if result.success and np.isfinite(history).all():
        return CONVERGED
    if not result.success and result.nfev >= maxiter:
        return MAX_EVALUATIONS
    return OTHER_TERMINATION


@dataclass
class QAOAOptimizationResult:
    best_params: np.ndarray  # circuit.parameters order
    best_energy: float
    num_evaluations: int  # total over all restarts
    energy_history: list[list[float]] = field(
        default_factory=list
    )  # per restart, per evaluation
    restart_energies: list[float] = field(
        default_factory=list
    )  # final energy of each restart
    restart_evaluations: list[int] = field(default_factory=list)
    runs: list[OptimizerRun] = field(default_factory=list)  # one per restart

    @property
    def best_run(self) -> OptimizerRun:
        """The restart that produced best_params."""
        return self.runs[int(np.argmin(self.restart_energies))]


def _random_initial_point(
    circuit: QuantumCircuit, rng: np.random.Generator
) -> np.ndarray:
    """beta from BETA_RANGE, gamma from GAMMA_RANGE, in circuit.parameters order."""
    point = []
    for parameter in circuit.parameters:
        low, high = BETA_RANGE if _parameter_kind(parameter) == "β" else GAMMA_RANGE
        point.append(rng.uniform(low, high))
    return np.array(point)


def optimize(
    circuit: QuantumCircuit,
    cost_op: SparsePauliOp,
    *,
    restarts: int = 5,
    maxiter: int = 200,
    seed: int | None = None,
    estimator: StatevectorEstimator | None = None,
    initial_betas: Sequence[float] | None = None,
    initial_gammas: Sequence[float] | None = None,
) -> QAOAOptimizationResult:
    """Minimize expected_energy with COBYLA from `restarts` seeded random starts; keep the best.

    Pass the UNSCALED cost_op so energies are in real cost units. maxiter is COBYLA's limit on
    objective evaluations per restart. With initial_betas and initial_gammas (one per layer,
    normalized gammas) the first restart starts there; later restarts are random.
    """
    if restarts < 1:
        raise ValueError(f"restarts must be at least 1, got {restarts}.")
    if (initial_betas is None) != (initial_gammas is None):
        raise ValueError("Pass both initial_betas and initial_gammas, or neither.")
    start = None
    if initial_betas is not None and initial_gammas is not None:
        start = join_params(circuit, initial_betas, initial_gammas)
    rng = np.random.default_rng(seed)
    estimator = estimator or StatevectorEstimator()

    best_params: np.ndarray | None = None
    best_energy = np.inf
    histories: list[list[float]] = []
    restart_energies: list[float] = []
    restart_evaluations: list[int] = []
    runs: list[OptimizerRun] = []

    for restart in range(restarts):
        history: list[float] = []

        def objective(params: np.ndarray, history: list[float] = history) -> float:
            energy = expected_energy(circuit, params, cost_op, estimator)
            history.append(energy)
            return energy

        if restart == 0 and start is not None:
            x0 = start
        else:
            x0 = _random_initial_point(circuit, rng)
        result = minimize(objective, x0, method=OPTIMIZER, options={"maxiter": maxiter})

        energy = float(result.fun)
        histories.append(history)
        restart_energies.append(energy)
        restart_evaluations.append(len(history))
        runs.append(
            OptimizerRun(
                initial_params=np.array(x0, dtype=float),
                params=np.array(result.x, dtype=float),
                initial_energy=history[0],
                energy=energy,
                nfev=int(result.nfev),
                success=bool(result.success),
                status=int(result.status),
                message=str(result.message),
                termination=classify_termination(result, maxiter, history),
            )
        )
        if energy < best_energy:
            best_energy, best_params = energy, np.array(result.x, dtype=float)

    return QAOAOptimizationResult(
        best_params=best_params,
        best_energy=best_energy,
        num_evaluations=sum(restart_evaluations),
        energy_history=histories,
        restart_energies=restart_energies,
        restart_evaluations=restart_evaluations,
        runs=runs,
    )


# ------------------------------------------------------- sampling and decoding


def sample(
    circuit: QuantumCircuit, params: np.ndarray, shots: int, seed: int | None = None
) -> dict[str, int]:
    """Measure every qubit `shots` times with StatevectorSampler.

    Returns Qiskit counts: bitstrings with qubit 0 as the RIGHTMOST character.
    The input circuit is not modified.
    """
    if shots < 1:
        raise ValueError(f"shots must be at least 1, got {shots}.")
    params = _check_params(circuit, params)
    measured = circuit.measure_all(inplace=False)
    sampler = StatevectorSampler(seed=seed)
    result = sampler.run([(measured, params)], shots=shots).result()
    return dict(result[0].data.meas.get_counts())


@dataclass
class DecodedSample:
    bitstring: str  # as Qiskit displays it (qubit 0 rightmost)
    count: int
    bits: tuple[int, ...]  # reversed: bits[k] = qubit k = variable k
    valid: bool
    tour: Tour | None  # None if invalid
    cost: (
        float | None
    )  # core.tour_cost; None if invalid (invalid samples are never scored)


def decode_counts(
    counts: dict[str, int], n_cities: int, matrix: np.ndarray
) -> list[DecodedSample]:
    """Decode every measured bitstring. Sorted by count (highest first), then bitstring.

    Each string is reversed (qubit 0 is rightmost in Qiskit), checked with
    encoding.is_valid_assignment, and only valid tours are decoded and costed with
    core.tour_cost; invalid ones get tour = cost = None.
    """
    if len(matrix) != n_cities:
        raise ValueError(
            f"matrix has {len(matrix)} locations but n_cities = {n_cities}."
        )
    expected_length = num_variables(n_cities)
    decoded = []
    for bitstring, count in counts.items():
        if len(bitstring) != expected_length or set(bitstring) - {"0", "1"}:
            raise ValueError(
                f"Bitstring {bitstring!r} must be {expected_length} characters of 0/1."
            )
        bits = tuple(int(char) for char in reversed(bitstring))
        valid = is_valid_assignment(bits, n_cities)
        tour = decode_assignment(bits, n_cities) if valid else None
        cost = tour_cost(tour, matrix) if valid else None
        decoded.append(DecodedSample(bitstring, int(count), bits, valid, tour, cost))
    decoded.sort(key=lambda s: (-s.count, s.bitstring))
    return decoded


# ------------------------------------------------------------------- metrics


def compute_metrics(decoded: list[DecodedSample], matrix: np.ndarray) -> dict[str, Any]:
    """Score decoded samples against the brute-force optimum of matrix.

    - valid_rate, gap: percentages (atsp.eval.metrics.valid_tour_rate / optimality_gap)
    - best_tour / best_cost: lowest-cost valid tour seen in the samples
    - approximation_ratio: mean_valid_cost / optimal_cost (>= 1, 1 = perfect)
    - p_optimum: optimal-tour shots / ALL shots (every tour tied for the optimum counts)
    - optimum_rank: rank of the optimal bitstring when distinct sampled bitstrings are sorted
      by count (1 = most frequent; ties share the better rank); None if never sampled
    - mean_valid_cost: shot-weighted mean cost over valid shots

    If no shot is valid, best_tour, best_cost, gap, approximation_ratio and mean_valid_cost
    are None.
    """
    shots = sum(s.count for s in decoded)
    if shots <= 0:
        raise ValueError("No samples to score.")
    optimal_tour, optimal_cost, all_results = solve_brute_force(matrix)
    optimal_tours = {
        tour for tour, cost in all_results if np.isclose(cost, optimal_cost)
    }

    valid = [s for s in decoded if s.valid]  # invalid samples are never scored
    valid_shots = sum(s.count for s in valid)

    best_tour = best_cost = gap = ratio = mean_valid_cost = None
    if valid:
        best = min(valid, key=lambda s: (s.cost, s.tour))
        best_tour, best_cost = best.tour, best.cost
        gap = metrics.optimality_gap(best_cost, optimal_cost)
        mean_valid_cost = sum(s.count * s.cost for s in valid) / valid_shots
        ratio = mean_valid_cost / optimal_cost

    optimal_counts = [s.count for s in valid if s.tour in optimal_tours]
    optimum_rank = None
    if optimal_counts:
        top = max(optimal_counts)
        optimum_rank = 1 + sum(1 for s in decoded if s.count > top)

    return {
        "shots": shots,
        "valid_shots": valid_shots,
        "valid_rate": metrics.valid_tour_rate(valid_shots, shots),
        "best_tour": best_tour,
        "best_cost": best_cost,
        "optimal_tour": tuple(optimal_tour),
        "optimal_cost": float(optimal_cost),
        "gap": gap,
        "approximation_ratio": ratio,
        "p_optimum": sum(optimal_counts) / shots,
        "optimum_rank": optimum_rank,
        "mean_valid_cost": mean_valid_cost,
    }


def circuit_resources(circuit: QuantumCircuit) -> dict[str, Any]:
    """atsp.eval.metrics.circuit_resources (qubits, depth, gates) plus per-gate counts."""
    resources = metrics.circuit_resources(circuit)
    resources["gate_counts"] = dict(circuit.count_ops())
    return resources


# -------------------------------------------------------------- full pipeline


@dataclass
class QAOARunResult:
    cost_op: SparsePauliOp
    circuit: QuantumCircuit
    scale: float
    optimization: QAOAOptimizationResult
    counts: dict[str, int]
    decoded: list[DecodedSample]
    metrics: dict[str, Any]
    resources: dict[str, Any]
    penalty_weight: float
    reps: int

    @property
    def betas(self) -> np.ndarray:
        return split_params(self.circuit, self.optimization.best_params)[0]

    @property
    def gammas(self) -> np.ndarray:
        """Normalized gammas, as used by the circuit (cost_op / scale)."""
        return split_params(self.circuit, self.optimization.best_params)[1]

    def report(self) -> dict[str, Any]:
        """Optimizer outcome, angles, scaling and energies (JSON-friendly values)."""
        run = self.optimization.best_run
        return {
            "qubits": self.circuit.num_qubits,
            "p": self.reps,
            "circuit_depth": self.resources["depth"],
            "penalty_weight": self.penalty_weight,
            "scale": self.scale,
            "optimizer": OPTIMIZER,
            "success": run.success,
            "status": run.status,
            "message": run.message,
            "termination": run.termination,
            "nfev": run.nfev,  # of the best restart
            "total_evaluations": self.optimization.num_evaluations,  # all restarts
            "betas": self.betas.tolist(),
            "gammas": self.gammas.tolist(),
            "physical_gammas": (self.gammas / self.scale).tolist(),
            "initial_energy": run.initial_energy,
            "final_energy": run.energy,
            "normalized_final_energy": run.energy / self.scale,
        }


def run_qaoa(
    matrix: np.ndarray,
    penalty_weight: float,
    reps: int,
    restarts: int,
    shots: int,
    seed: int | None = None,
    maxiter: int = 200,
    initial_betas: Sequence[float] | None = None,
    initial_gammas: Sequence[float] | None = None,
) -> QAOARunResult:
    """Cost Hamiltonian -> circuit -> optimize -> sample the best angles -> decode -> metrics."""
    if penalty_weight is None:
        raise ValueError("run_qaoa needs an explicit penalty_weight.")
    matrix = np.asarray(matrix, dtype=float)
    check_matrix(matrix)
    n_cities = len(matrix)
    cost_op = build_cost_hamiltonian(matrix, penalty_weight)
    circuit, scale = build_qaoa_circuit(cost_op, reps)
    optimization = optimize(
        circuit,
        cost_op,
        restarts=restarts,
        maxiter=maxiter,
        seed=seed,
        initial_betas=initial_betas,
        initial_gammas=initial_gammas,
    )
    counts = sample(circuit, optimization.best_params, shots, seed)
    decoded = decode_counts(counts, n_cities, matrix)
    return QAOARunResult(
        cost_op=cost_op,
        circuit=circuit,
        scale=scale,
        optimization=optimization,
        counts=counts,
        decoded=decoded,
        metrics=compute_metrics(decoded, matrix),
        resources=circuit_resources(circuit),
        penalty_weight=float(penalty_weight),
        reps=reps,
    )
