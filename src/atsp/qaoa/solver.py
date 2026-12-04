"""QAOA solver: run the whole pipeline, then sample, decode and score the result.

Pipeline (run_qaoa does all of it):
    qiskit_operator.build_cost_hamiltonian -> circuit.build_qaoa_circuit -> optimizer.optimize
        -> sample_counts -> decode_counts -> compute_metrics

Bit order: Qiskit displays qubit 0 as the RIGHTMOST character of a measured bitstring, so
decode_counts reverses each string before passing it to encoding.py (bits[k] = variable k).

Simulator: run_qaoa takes either a simulator name (primitives.AER, the default, or
primitives.REFERENCE, which reproduces the historical results) or explicit V2 estimator /
sampler objects, never both. primitives.resolve_primitives turns that choice into ONE
SimulatorPrimitives object: its estimator goes to the optimizer (which only sees a
BaseEstimatorV2), its sampler to sample_counts (which only sees a BaseSamplerV2), and its
metadata() is recorded in QAOARunResult.simulator. Decoding never depends on the simulator.

Moved names: solver used to define everything; the old names still resolve here with a
DeprecationWarning (see _MOVED and docs/qaoa_api_migration.md).
"""

import importlib
import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from qiskit import QuantumCircuit
from qiskit.primitives import BaseEstimatorV2, BaseSamplerV2
from qiskit.quantum_info import SparsePauliOp

from atsp.bruteforce import solve_brute_force
from atsp.core import Tour, check_matrix, format_route, tour_cost
from atsp.eval import metrics
from atsp.qaoa.circuit import (
    build_qaoa_circuit,
    check_params,
    circuit_resources_with_gate_counts,
    measured_circuit,
    split_params,
)
from atsp.qaoa.encoding import decode_assignment, is_valid_assignment, num_variables
from atsp.qaoa.optimizer import (
    INITIALIZATIONS,
    LAYERWISE_INIT,
    RANDOM_INIT,
    LayerwiseStep,
    QAOAOptimizationResult,
    optimize,
    optimize_layerwise,
)
from atsp.qaoa.optimizers import CONFIG_TYPES, OptimizerConfig
from atsp.qaoa.primitives import (
    check_shots,
    make_sampler,
    resolve_primitives,
    resolve_simulator,
)
from atsp.qaoa.qiskit_operator import (
    CostHamiltonian,
    build_cost_hamiltonian,  # noqa: F401  re-exported: solver.build_cost_hamiltonian
    build_cost_hamiltonian_model,
)

# ------------------------------------------------------- sampling and decoding


def sample_counts(
    circuit: QuantumCircuit,
    params: np.ndarray,
    shots: int,
    seed: int | None = None,
    *,
    sampler: BaseSamplerV2 | None = None,
    simulator: str | None = None,
) -> dict[str, int]:
    """Measure every qubit `shots` times (same simulator and seed -> same counts).

    The sampler is built from `simulator` (default Aer) and `seed`, or passed in already
    configured; an injected sampler keeps its own seed, so seed and simulator must then be
    omitted. Returns Qiskit counts: bitstrings with qubit 0 as the RIGHTMOST character.
    `circuit` is the estimator circuit (no measurements); circuit.measured_circuit adds them to
    a copy, so the input circuit is not modified.
    """
    shots = check_shots(shots)
    if sampler is not None and seed is not None:
        raise ValueError(
            "seed cannot be applied to an injected sampler; seed the sampler itself."
        )
    name = resolve_simulator(simulator, sampler=sampler)
    params = check_params(circuit, params)
    measured = measured_circuit(circuit)  # the sampler copy; raises if already measured
    sampler = make_sampler(name, seed) if sampler is None else sampler
    result = sampler.run([(measured, params)], shots=shots).result()
    return dict(result[0].data.meas.get_counts())


@dataclass(frozen=True)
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
    counts: dict[str, int],
    matrix: np.ndarray | int,
    legacy_matrix: np.ndarray | None = None,
) -> list[DecodedSample]:
    """Decode every measured bitstring. Sorted by count (highest first), then bitstring.

    The number of locations is len(matrix). Each string is reversed (qubit 0 is rightmost in
    Qiskit), checked with encoding.is_valid_assignment, and only valid tours are decoded and
    costed with core.tour_cost; invalid ones get tour = cost = None.

    The old call form decode_counts(counts, n_cities, matrix) still works but is deprecated;
    it raises ValueError if n_cities != len(matrix).
    """
    if legacy_matrix is not None or np.ndim(matrix) == 0:
        if legacy_matrix is None:
            raise TypeError("decode_counts(counts, n_cities, matrix) needs the matrix.")
        warnings.warn(
            "decode_counts(counts, n_cities, matrix) is deprecated; "
            "use decode_counts(counts, matrix).",
            DeprecationWarning,
            stacklevel=2,
        )
        n_cities, matrix = int(matrix), legacy_matrix
        if len(matrix) != n_cities:
            raise ValueError(
                f"matrix has {len(matrix)} locations but n_cities = {n_cities}."
            )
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
    layers: list[LayerwiseStep] = field(
        default_factory=list
    )  # layerwise only: p = 1 .. reps
    seed: int | None = None  # optimizer random starts, and the sampler unless injected
    simulator: dict[str, Any] = field(
        default_factory=dict
    )  # primitives.simulator_metadata
    # The full model (QUBO, Ising, operator); cost_op is hamiltonian.operator. None only for
    # results built by hand.
    hamiltonian: CostHamiltonian | None = None
    # Wall clock of run_qaoa (Hamiltonian, circuit, optimization, sampling, decoding, metrics);
    # simulator time on this computer, NOT quantum hardware time. None for hand-built results.
    execution_time_s: float | None = None
    # Wall-clock seconds per phase of run_qaoa (same caveat): "build_s" (Hamiltonian, circuit
    # and transpilation; None for layerwise, where building happens inside the optimization),
    # "optimize_s", "sample_s" (final sampler call) and "score_s" (decoding and metrics,
    # including the brute-force reference). Empty for hand-built results.
    timings: dict[str, float | None] = field(default_factory=dict)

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
        """Optimizer outcome, angles, scaling, energies and route summary (JSON-friendly).

        Keys up to "normalized_final_energy" are the original ones (unchanged). The rest
        summarise the parameters, circuit and sampled route in one place; a value that does
        not exist is None (no valid route sampled -> best_route, best_route_distance_km and
        optimality_gap_percent are None and route_found is False), never invented.
        """
        run = self.optimization.best_run
        initial_betas, initial_gammas = split_params(self.circuit, run.initial_params)
        return {
            "qubits": self.circuit.num_qubits,
            "p": self.reps,
            "circuit_depth": self.resources["depth"],
            "penalty_weight": self.penalty_weight,
            "scale": self.scale,
            "seed": self.seed,
            "simulator": self.simulator.get("simulator"),
            "optimizer": run.optimizer,
            "optimizer_config": run.config,
            "initialization": self.initialization,
            "success": run.success,
            "status": run.status,
            "message": run.message,
            "termination": run.termination,
            "nfev": run.nfev,  # objective evaluations of the best restart
            "iterations": run.iterations,
            "gradient_evaluations": run.gradient_evaluations,
            "gradient_circuit_executions": run.gradient_circuit_executions,
            "circuit_executions": run.circuit_executions,  # charged against the budget
            "primitive_calls": run.primitive_calls,
            "evaluation_budget": run.budget,
            "energy_source": run.energy_source,
            "optimizer_seed": run.optimizer_seed,
            "optimizer_time_s": run.execution_time_s,
            "total_evaluations": self.optimization.num_evaluations,  # all restarts, this p
            "chain_evaluations": self.chain_evaluations,  # including shallower layerwise depths
            "betas": self.betas.tolist(),
            "gammas": self.gammas.tolist(),
            "physical_gammas": (self.gammas / self.scale).tolist(),
            "initial_energy": run.initial_energy,
            "final_energy": run.energy,
            "normalized_final_energy": run.energy / self.scale,
            # --- added: one place for every quantity a QAOA run is compared on
            "initial_betas": initial_betas.tolist(),
            "initial_gammas": initial_gammas.tolist(),
            "objective_evaluations": run.objective_evaluations,  # = nfev
            "gate_count": self.resources["gates"],  # transpiled estimator circuit
            "cx_count": self.resources["gate_counts"].get("cx", 0),
            "route_found": self.metrics["best_tour"] is not None,
            "best_route": format_route(self.metrics["best_tour"]),
            "best_route_distance_km": self.metrics["best_cost"],
            "optimality_gap_percent": self.metrics["optimality_gap_percent"],
            "valid_rate_percent": self.metrics["valid_rate_percent"],
            "optimal_route_hit_rate": self.metrics["optimal_frequency"],
            "shots": self.metrics["shots"],
            "execution_time_s": self.execution_time_s,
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
    *,
    simulator: str | None = None,
    estimator: BaseEstimatorV2 | None = None,
    sampler: BaseSamplerV2 | None = None,
    optimizer: OptimizerConfig | None = None,
) -> QAOARunResult:
    """Cost Hamiltonian -> circuit -> optimize -> sample the best angles -> decode -> metrics.

    optimizer: an optimizers.<Name>Config; default COBYLA (the original behaviour). maxiter is
    the per-restart budget of circuit executions shared by every optimizer.

    `reps` is the QAOA depth p. penalty_weight is required (no toy default here); None raises
    ValueError. initialization: RANDOM_INIT optimizes depth p from seeded random starts (or
    from initial_betas / initial_gammas); LAYERWISE_INIT runs optimizer.optimize_layerwise up
    to p and keeps every depth in `layers`. Explicit initial angles only work with RANDOM_INIT.

    Primitives: either a simulator name (primitives.SIMULATORS; default Aer) or explicit
    estimator / sampler objects, not both. A missing primitive is built from the default
    simulator. `seed` seeds the optimizer's random starts and any sampler built here; an
    injected sampler keeps its own seed.
    """
    started = time.perf_counter()
    # Everything that can be rejected is rejected here, before any circuit is simulated.
    if penalty_weight is None:
        raise ValueError("run_qaoa needs an explicit penalty_weight.")
    if optimizer is not None and not isinstance(
        optimizer, tuple(CONFIG_TYPES.values())
    ):
        raise TypeError(
            "optimizer must be a CobylaConfig, SpsaConfig or AdamConfig "
            f"(optimizers.make_optimizer_config), got {type(optimizer).__name__}."
        )
    if initialization not in INITIALIZATIONS:
        raise ValueError(
            f"initialization must be one of {INITIALIZATIONS}, got {initialization!r}."
        )
    if initialization == LAYERWISE_INIT and (
        initial_betas is not None or initial_gammas is not None
    ):
        raise ValueError(
            "initial_betas / initial_gammas cannot be combined with layerwise."
        )
    # One place decides the primitives: SimulatorConfig(simulator, shots, seed).build() for a
    # named simulator, or the injected objects (labelled CUSTOM). Raises before any work for a
    # contradictory configuration, an unknown simulator, bad shots or a bad seed.
    primitives = resolve_primitives(
        simulator, estimator, sampler, seed=seed, shots=shots
    )

    matrix = np.asarray(matrix, dtype=float)
    check_matrix(matrix)
    clock = time.perf_counter()
    hamiltonian = build_cost_hamiltonian_model(matrix, penalty_weight)
    cost_op = (
        hamiltonian.operator
    )  # unscaled, offset included; = build_cost_hamiltonian
    layers: list[LayerwiseStep] = []
    timings: dict[str, float | None] = {}
    if initialization == LAYERWISE_INIT:
        timings["build_s"] = (
            None  # each depth's circuit is built inside the optimization
        )
        clock = time.perf_counter()
        layers = optimize_layerwise(
            hamiltonian,
            reps,
            restarts=restarts,
            maxiter=maxiter,
            seed=seed,
            estimator=primitives.estimator,
            optimizer=optimizer,
        )
        circuit, scale, optimization = (
            layers[-1].circuit,
            layers[-1].scale,
            layers[-1].optimization,
        )
    else:
        circuit, scale = build_qaoa_circuit(hamiltonian, reps)
        timings["build_s"] = time.perf_counter() - clock
        clock = time.perf_counter()
        optimization = optimize(
            circuit,
            hamiltonian,
            restarts=restarts,
            maxiter=maxiter,
            seed=seed,
            estimator=primitives.estimator,
            initial_betas=initial_betas,
            initial_gammas=initial_gammas,
            optimizer=optimizer,
        )
    # best_params raises NonFiniteEnergyError if no restart reached a finite energy, so a
    # failed optimization never reaches sampling or produces a route.
    timings["optimize_s"] = time.perf_counter() - clock
    best_params = optimization.best_params
    clock = time.perf_counter()
    counts = sample_counts(circuit, best_params, shots, sampler=primitives.sampler)
    timings["sample_s"] = time.perf_counter() - clock
    clock = time.perf_counter()
    decoded = decode_counts(counts, matrix)
    scores = compute_metrics(decoded, matrix)
    timings["score_s"] = time.perf_counter() - clock
    return QAOARunResult(
        cost_op=cost_op,
        circuit=circuit,
        scale=scale,
        optimization=optimization,
        counts=counts,
        decoded=decoded,
        metrics=scores,
        resources=circuit_resources_with_gate_counts(circuit),
        penalty_weight=float(penalty_weight),
        reps=reps,
        initialization=initialization,
        layers=layers,
        seed=seed,
        simulator=primitives.metadata(),
        hamiltonian=hamiltonian,
        execution_time_s=time.perf_counter() - started,
        timings=timings,
    )


# ---------------------------------------------------------- deprecated aliases

# Old solver names (feature/qaoa-real-hamiltonian) -> (module, name) of the one implementation.
# build_cost_hamiltonian, build_qaoa_circuit, optimize and split_params are imported above and
# still resolve directly.
_MOVED = {
    "BASIS_GATES": ("atsp.qaoa.circuit", "BASIS_GATES"),
    "build_qaoa_ansatz": ("atsp.qaoa.circuit", "build_qaoa_ansatz"),
    "join_params": ("atsp.qaoa.circuit", "join_params"),
    "circuit_resources": ("atsp.qaoa.circuit", "circuit_resources_with_gate_counts"),
    "BETA_RANGE": ("atsp.qaoa.optimizer", "BETA_RANGE"),
    "GAMMA_RANGE": ("atsp.qaoa.optimizer", "GAMMA_RANGE"),
    "CONVERGED": ("atsp.qaoa.optimizer", "CONVERGED"),
    "MAX_EVALUATIONS": ("atsp.qaoa.optimizer", "MAX_EVALUATIONS"),
    "OTHER_TERMINATION": ("atsp.qaoa.optimizer", "OTHER_TERMINATION"),
    "OptimizerRun": ("atsp.qaoa.optimizer", "OptimizerRun"),
    "classify_termination": ("atsp.qaoa.optimizer", "classify_termination"),
    "expected_energy": ("atsp.qaoa.optimizer", "expected_energy"),
    "sample": ("atsp.qaoa.solver", "sample_counts"),
}


def __getattr__(name: str) -> Any:
    """Resolve a moved name with a DeprecationWarning (PEP 562)."""
    if name in _MOVED:
        module, attribute = _MOVED[name]
        warnings.warn(
            f"atsp.qaoa.solver.{name} is deprecated; use {module}.{attribute}.",
            DeprecationWarning,
            stacklevel=2,
        )
        return getattr(importlib.import_module(module), attribute)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
