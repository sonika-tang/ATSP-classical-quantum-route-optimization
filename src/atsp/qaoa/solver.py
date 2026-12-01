"""QAOA solver: run the whole pipeline, then sample, decode and score the result.

Pipeline (run_qaoa does all of it):
    circuit.build_cost_hamiltonian -> circuit.build_qaoa_circuit -> optimizer.optimize
        -> sample_counts -> decode_counts -> compute_metrics

Bit order: Qiskit displays qubit 0 as the RIGHTMOST character of a measured bitstring, so
decode_counts reverses each string before passing it to encoding.py (bits[k] = variable k).

Simulator: measurements use Qiskit Aer's SamplerV2 (statevector method, noise-free), the same
simulator family as the optimizer's estimator.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp
from qiskit_aer.primitives import SamplerV2 as AerSampler

from atsp.bruteforce import solve_brute_force
from atsp.core import Tour, check_matrix, tour_cost
from atsp.eval import metrics
from atsp.qaoa.circuit import (
    build_cost_hamiltonian,
    build_qaoa_circuit,
    check_params,
    split_params,
)
from atsp.qaoa.encoding import decode_assignment, is_valid_assignment, num_variables
from atsp.qaoa.optimizer import (
    INITIALIZATIONS,
    LAYERWISE_INIT,
    OPTIMIZER,
    RANDOM_INIT,
    SIMULATOR_METHOD,
    LayerwiseStep,
    QAOAOptimizationResult,
    optimize,
    optimize_layerwise,
)


# ------------------------------------------------------- sampling and decoding


def sample_counts(
    circuit: QuantumCircuit, params: np.ndarray, shots: int, seed: int | None = None
) -> dict[str, int]:
    """Measure every qubit `shots` times with Aer's SamplerV2 (same seed -> same counts).

    Returns Qiskit counts: bitstrings with qubit 0 as the RIGHTMOST character.
    The input circuit is not modified.
    """
    if shots < 1:
        raise ValueError(f"shots must be at least 1, got {shots}.")
    params = check_params(circuit, params)
    measured = circuit.measure_all(inplace=False)
    sampler = AerSampler(
        seed=seed, options={"backend_options": {"method": SIMULATOR_METHOD}}
    )
    result = sampler.run([(measured, params)], shots=shots).result()
    return dict(result[0].data.meas.get_counts())


@dataclass
class DecodedSample:
    bitstring: str  # as Qiskit displays it (qubit 0 rightmost)
    count: int
    bits: tuple[int, ...]  # reversed: bits[k] = qubit k = variable k
    valid: bool
    tour: Tour | None  # None if invalid
    cost: float | None  # core.tour_cost; None if invalid (invalid samples are never scored)


def decode_counts(counts: dict[str, int], matrix: np.ndarray) -> list[DecodedSample]:
    """Decode every measured bitstring. Sorted by count (highest first), then bitstring.

    The number of locations is len(matrix). Each string is reversed (qubit 0 is rightmost in
    Qiskit), checked with encoding.is_valid_assignment, and only valid tours are decoded and
    costed with core.tour_cost; invalid ones get tour = cost = None.
    """
    num_cities = len(matrix)
    expected_length = num_variables(num_cities)
    decoded = []
    for bitstring, count in counts.items():
        if len(bitstring) != expected_length or set(bitstring) - {"0", "1"}:
            raise ValueError(
                f"Bitstring {bitstring!r} must be {expected_length} characters of 0/1."
            )
        bits = tuple(int(char) for char in reversed(bitstring))
        valid = is_valid_assignment(bits, num_cities)
        tour = decode_assignment(bits, num_cities) if valid else None
        cost = tour_cost(tour, matrix) if valid else None
        decoded.append(DecodedSample(bitstring, int(count), bits, valid, tour, cost))
    decoded.sort(key=lambda s: (-s.count, s.bitstring))
    return decoded


# ------------------------------------------------------------------- metrics


def compute_metrics(decoded: list[DecodedSample], matrix: np.ndarray) -> dict[str, Any]:
    """Score decoded samples against the brute-force optimum of matrix.

    - valid_rate_percent, optimality_gap_percent: percentages
      (atsp.eval.metrics.valid_tour_rate / optimality_gap)
    - best_tour / best_cost: lowest-cost valid tour seen in the samples
    - valid_mean_cost_ratio: mean_valid_cost / optimal_cost (>= 1, 1 = perfect). Only valid
      shots count, so this is NOT the usual QAOA approximation ratio <H_C> / E_min.
    - optimal_frequency: optimal-tour shots / ALL shots (every tour tied for the optimum counts)
    - optimum_rank: rank of the optimal bitstring when distinct sampled bitstrings are sorted
      by count (1 = most frequent; ties share the better rank); None if never sampled
    - mean_valid_cost: shot-weighted mean cost over valid shots

    If no shot is valid, best_tour, best_cost, optimality_gap_percent, valid_mean_cost_ratio
    and mean_valid_cost are None.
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
        "valid_rate_percent": metrics.valid_tour_rate(valid_shots, shots),
        "best_tour": best_tour,
        "best_cost": best_cost,
        "optimal_tour": tuple(optimal_tour),
        "optimal_cost": float(optimal_cost),
        "optimality_gap_percent": gap,
        "valid_mean_cost_ratio": ratio,
        "optimal_frequency": sum(optimal_counts) / shots,
        "optimum_rank": optimum_rank,
        "mean_valid_cost": mean_valid_cost,
    }


def circuit_resources_with_gate_counts(circuit: QuantumCircuit) -> dict[str, Any]:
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
    initialization: str = RANDOM_INIT
    layers: list[LayerwiseStep] = field(default_factory=list)  # layerwise only: p = 1 .. reps

    @property
    def chain_evaluations(self) -> int:
        """Objective evaluations of the whole run: every depth for layerwise, else this one."""
        if self.layers:
            return sum(step.optimization.num_evaluations for step in self.layers)
        return self.optimization.num_evaluations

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
            "initialization": self.initialization,
            "success": run.success,
            "status": run.status,
            "message": run.message,
            "termination": run.termination,
            "nfev": run.nfev,  # of the best restart
            "total_evaluations": self.optimization.num_evaluations,  # all restarts, this p
            "chain_evaluations": self.chain_evaluations,  # including shallower layerwise depths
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
    initialization: str = RANDOM_INIT,
) -> QAOARunResult:
    """Cost Hamiltonian -> circuit -> optimize -> sample the best angles -> decode -> metrics.

    `reps` is the QAOA depth p. penalty_weight is required (no toy default here).
    initialization: RANDOM_INIT optimizes depth p from seeded random starts (or from
    initial_betas / initial_gammas); LAYERWISE_INIT runs optimizer.optimize_layerwise up to p
    and keeps every depth in `layers`. Explicit initial angles only work with RANDOM_INIT.
    """
    if penalty_weight is None:
        raise ValueError("run_qaoa needs an explicit penalty_weight.")
    if initialization not in INITIALIZATIONS:
        raise ValueError(
            f"initialization must be one of {INITIALIZATIONS}, got {initialization!r}."
        )
    if initialization == LAYERWISE_INIT and (
        initial_betas is not None or initial_gammas is not None
    ):
        raise ValueError("initial_betas / initial_gammas cannot be combined with layerwise.")
    matrix = np.asarray(matrix, dtype=float)
    check_matrix(matrix)
    cost_op = build_cost_hamiltonian(matrix, penalty_weight)
    layers: list[LayerwiseStep] = []
    if initialization == LAYERWISE_INIT:
        layers = optimize_layerwise(
            cost_op, reps, restarts=restarts, maxiter=maxiter, seed=seed
        )
        circuit, scale, optimization = (
            layers[-1].circuit,
            layers[-1].scale,
            layers[-1].optimization,
        )
    else:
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
    counts = sample_counts(circuit, optimization.best_params, shots, seed)
    decoded = decode_counts(counts, matrix)
    return QAOARunResult(
        cost_op=cost_op,
        circuit=circuit,
        scale=scale,
        optimization=optimization,
        counts=counts,
        decoded=decoded,
        metrics=compute_metrics(decoded, matrix),
        resources=circuit_resources_with_gate_counts(circuit),
        penalty_weight=float(penalty_weight),
        reps=reps,
        initialization=initialization,
        layers=layers,
    )
