"""Adapters from the REST API to the existing solvers. Each takes the km matrix of one snapshot
(index 0 = start) and returns a JSON-friendly dict. No algorithm is re-implemented here.

Shared result fields (None where a field does not apply to the algorithm):
    algorithm, route (matrix indices, starting and ending at 0), distance_km, is_valid,
    is_exact, optimality_gap_percent, execution_time_s, timing_note

Then algorithm-specific blocks: Brute Force lists every tour; QAOA reports its sampled
statistics, the PENALIZED energy (never a distance), the penalty analysis, optimizer outcome and
simulator provenance; Grover reports threshold-search measurements.
"""

import importlib
import secrets
import time
from typing import Any

import numpy as np

from atsp.api import qaoa_profile
from atsp.api.errors import ApiError
from atsp.api.schemas import GroverConfig, QaoaConfig
from atsp.bruteforce import solve_brute_force
from atsp.core import START, Tour, all_tours, tour_cost
from atsp.qaoa.penalty import analyze_penalty
from atsp.qaoa.qiskit_operator import identity_offset
from atsp.qaoa.solver import run_qaoa
from atsp.qaoa.validation import QAOA_NUM_LOCATIONS, validate_distance_matrix

TOP_SAMPLES = 10


def route_indices(tour: Tour | None) -> list[int] | None:
    """(2, 4, 3, 1) -> [0, 2, 4, 3, 1, 0]."""
    return None if tour is None else [START, *map(int, tour), START]


# ---------------------------------------------------------------- Brute Force


def run_brute_force(matrix: np.ndarray, config: Any = None) -> dict:
    started = time.perf_counter()
    best_tour, best_cost, all_results = solve_brute_force(matrix)
    elapsed = time.perf_counter() - started
    ranked = sorted(all_results, key=lambda item: (item[1], item[0]))
    return {
        "algorithm": "brute_force",
        "route": route_indices(best_tour),
        "distance_km": float(best_cost),
        "is_valid": True,
        "is_exact": True,
        "optimality_gap_percent": 0.0,
        "execution_time_s": elapsed,
        "timing_note": "Wall-clock time of bruteforce.solve_brute_force in the Python "
        "backend (enumerate every tour and sum its distances). Excludes the HTTP request "
        "and matrix generation.",
        "tours_evaluated": len(all_results),
        "optimal_ties": sum(
            bool(np.isclose(cost, best_cost)) for _, cost in all_results
        ),
        "all_tours": [
            {"route": route_indices(tour), "distance_km": float(cost)}
            for tour, cost in ranked
        ],
    }


# ----------------------------------------------------------------------- QAOA


def run_qaoa_adapter(matrix: np.ndarray, config: QaoaConfig) -> dict:
    # Strict check (exactly 5 locations, finite, non-negative, zero diagonal) BEFORE the
    # penalty and the QUBO are built; raises DistanceMatrixError, reported as a failed step.
    matrix = validate_distance_matrix(matrix, num_locations=QAOA_NUM_LOCATIONS)
    started = time.perf_counter()
    analysis = analyze_penalty(matrix)
    analysis_s = time.perf_counter() - started
    if config.penalty.mode == "suggested":
        penalty_weight = analysis.suggested_penalty_weight
    else:
        penalty_weight = float(config.penalty.value)
    seed, seed_source = (
        (config.seed, "user")
        if config.seed is not None
        else (secrets.randbelow(2**31), "generated")
    )

    solve_started = time.perf_counter()
    run = run_qaoa(
        matrix,
        penalty_weight=penalty_weight,
        reps=config.p,
        restarts=config.restarts,
        shots=config.shots,
        seed=seed,
        maxiter=config.maxiter,
        initialization=qaoa_profile.INITIALIZATION,
        simulator=qaoa_profile.SIMULATOR,
        optimizer=qaoa_profile.optimizer_config(),
    )
    solve_s = time.perf_counter() - solve_started
    metrics, report, optimization = run.metrics, run.report(), run.optimization
    best_route = route_indices(metrics["best_tour"])
    shots = metrics["shots"]

    return {
        "algorithm": "qaoa",
        "route": best_route,
        "distance_km": metrics["best_cost"],
        "is_valid": best_route is not None,
        "is_exact": False,
        "optimality_gap_percent": metrics["optimality_gap_percent"],
        "execution_time_s": solve_s,
        "timing_note": "Wall-clock time of solver.run_qaoa: circuit construction, "
        f"{report['optimizer']} optimization on the {qaoa_profile.SIMULATOR} simulator, "
        "sampling and decoding. The penalty analysis is timed separately "
        "(timing.penalty_analysis_s).",
        "timing": {"penalty_analysis_s": analysis_s, "run_qaoa_s": solve_s},
        "route_source": "Lowest-distance VALID tour among the measured samples "
        "(distance from the matrix, not the penalized energy).",
        # sampled statistics
        "shots": shots,
        "valid_shots": metrics["valid_shots"],
        "valid_rate_percent": metrics["valid_rate_percent"],
        "optimal_shots": round(metrics["optimal_frequency"] * shots),
        "optimal_frequency_percent": metrics["optimal_frequency"] * 100,
        "optimum_rank": metrics["optimum_rank"],
        "mean_valid_distance_km": metrics["mean_valid_cost"],
        "valid_mean_cost_ratio": metrics["valid_mean_cost_ratio"],
        "reference_optimum_km": metrics["optimal_cost"],
        "reference_optimum_route": route_indices(metrics["optimal_tour"]),
        # circuit
        "p": run.reps,
        "qubits": run.circuit.num_qubits,
        "circuit_depth": report["circuit_depth"],
        "gate_count": run.resources["gates"],
        "cx_count": run.resources["gate_counts"].get("cx", 0),
        # penalty and energy
        "penalty": {
            "mode": config.penalty.mode,
            "weight": penalty_weight,
            "sufficient_bound": analysis.penalty_weight_bound,
            "suggested_weight": analysis.suggested_penalty_weight,
            "margin": analysis.margin,
            "above_sufficient_bound": penalty_weight > analysis.penalty_weight_bound,
            "min_invalid_penalty": analysis.min_invalid_penalty,
        },
        "energy": {
            "units": "penalized QUBO/Ising energy (km + penalty terms), not a route distance",
            "initial": report["initial_energy"],
            "final": report["final_energy"],
            "normalized_final": report["normalized_final_energy"],
            "uniform_superposition": identity_offset(run.cost_op),
            # Every valid tour's energy equals its distance, so this is the lowest energy of
            # a VALID state; it is the ground state only if the penalty exceeds the bound.
            "min_valid_state": analysis.min_valid_cost,
            "scale": run.scale,
        },
        "optimizer": {
            "name": report["optimizer"],
            "config": report["optimizer_config"],
            "uses_gradient": report["optimizer"] in ("ADAM", "SPSA"),
            "gradient_kind": {
                "ADAM": report["optimizer_config"].get("gradient"),
                "SPSA": "stochastic estimate (2-point simultaneous perturbation)",
            }.get(report["optimizer"]),
            "initialization": report["initialization"],
            "success": report["success"],
            "status": report["status"],
            "message": report["message"],
            "termination": report["termination"],
            "iterations": report["iterations"],
            "nfev_best_restart": report["nfev"],  # objective evaluations E(theta)
            "gradient_evaluations": report["gradient_evaluations"],
            "gradient_circuit_executions": report["gradient_circuit_executions"],
            "circuit_executions": report["circuit_executions"],
            "primitive_calls": report["primitive_calls"],
            "evaluation_budget": report["evaluation_budget"],
            "energy_source": report["energy_source"],
            "optimizer_seed": report["optimizer_seed"],
            "time_s": report["optimizer_time_s"],
            "total_evaluations": report["total_evaluations"],
            "chain_evaluations": report["chain_evaluations"],
            "convergence": [
                float(e) for e in optimization.energy_history[optimization.best_index]
            ],
        },
        "angles": {
            "betas": report["betas"],
            "gammas": report["gammas"],
            "physical_gammas": report["physical_gammas"],
        },
        "seed": seed,
        "seed_source": seed_source,
        "simulator": run.simulator,
        "configuration": qaoa_profile.describe(),
        "top_samples": [
            {
                "bitstring": sample.bitstring,
                "count": sample.count,
                "valid": sample.valid,
                "route": route_indices(sample.tour),
                "distance_km": sample.cost,
            }
            for sample in run.decoded[:TOP_SAMPLES]
        ],
    }


# --------------------------------------------------------------------- Grover

# Functions the Grover adapter needs. They exist on the teammate's branch
# feature/grover-oracle (Stage A); this branch only has the encoding and the diffuser.
GROVER_API = {
    "atsp.grover.solver": (
        "grover_circuit",
        "run_circuit",
        "optimal_iterations",
        "theory_success",
        "found_tours",
        "success_probability",
        "transpiled_resources",
    ),
    "atsp.grover.oracle": ("good_tours", "lookup_oracle"),
}


def _load_grover() -> dict[str, Any] | None:
    """The Grover functions, or None if this checkout does not implement them yet."""
    functions = {}
    for module_name, names in GROVER_API.items():
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            return None
        for name in names:
            if not callable(getattr(module, name, None)):
                return None
            functions[name] = getattr(module, name)
    return functions


def grover_status() -> dict:
    available = _load_grover() is not None
    return {
        "available": available,
        "reason": None
        if available
        else "Grover's solver and oracle are not implemented on this branch "
        "(atsp.grover.solver is empty). They exist on the unmerged branch "
        "feature/grover-oracle; this adapter enables Grover once that is merged.",
        "stage": "A" if available else None,
        "encoding": "2 bits per tour position: 2(n-1) = 8 qubits for 5 locations",
    }


def default_threshold_km(matrix: np.ndarray) -> float:
    """Auto K: the distance of the tour at the 25th percentile (rounded up to 0.1 km)."""
    costs = sorted(tour_cost(tour, matrix) for tour in all_tours(len(matrix)))
    return float(np.ceil(costs[len(costs) // 4] * 10) / 10)


def run_grover_adapter(matrix: np.ndarray, config: GroverConfig) -> dict:
    grover = _load_grover()
    if grover is None:
        raise ApiError(409, "algorithm_unavailable", grover_status()["reason"])
    n, m = len(matrix), 2 * (len(matrix) - 1)
    threshold = (
        config.threshold_km
        if config.threshold_km is not None
        else default_threshold_km(matrix)
    )
    seed = config.seed if config.seed is not None else secrets.randbelow(2**31)

    started = time.perf_counter()
    good = list(grover["good_tours"](matrix, threshold))
    if not good:
        return {
            "algorithm": "grover",
            "route": None,
            "distance_km": None,
            "is_valid": None,
            "is_exact": False,
            "optimality_gap_percent": None,
            "execution_time_s": time.perf_counter() - started,
            "timing_note": "No circuit was run: no tour meets K.",
            "threshold_km": threshold,
            "marked_tours": 0,
            "total_tours": len(all_tours(n)),
            "stage": "A",
            "qubits": m,
            "shots": 0,
            "seed": seed,
        }
    iterations = (
        config.iterations
        if config.iterations is not None
        else grover["optimal_iterations"](len(good), m)
    )
    circuit = grover["grover_circuit"](grover["lookup_oracle"](good, n), m, iterations)
    counts = grover["run_circuit"](circuit, config.shots, seed)
    found = grover["found_tours"](counts, n)  # valid tours, most frequent first
    success = grover["success_probability"](counts, good, n)
    elapsed = time.perf_counter() - started
    resources = grover["transpiled_resources"](
        circuit.remove_final_measurements(inplace=False)
    )

    top_tour = next(iter(found), None)
    distance = None if top_tour is None else tour_cost(top_tour, matrix)
    shots = sum(counts.values())
    return {
        "algorithm": "grover",
        "route": route_indices(top_tour),
        "distance_km": distance,
        "is_valid": top_tour is not None,
        "is_exact": False,
        "optimality_gap_percent": None,  # filled in only against a Brute Force run
        "execution_time_s": elapsed,
        "timing_note": "Wall-clock time of oracle construction, circuit construction and "
        "simulation in the Python backend.",
        "route_source": "Most frequently measured valid tour.",
        "threshold_km": threshold,
        "threshold_source": "user" if config.threshold_km is not None else "auto",
        "marked_tours": len(good),
        "total_tours": len(all_tours(n)),
        "meets_threshold": None if distance is None else distance <= threshold + 1e-9,
        "iterations": iterations,
        "iterations_source": "user" if config.iterations is not None else "optimal",
        "success_probability_percent": success * 100,
        "theory_success_percent": grover["theory_success"](len(good), m, iterations)
        * 100,
        "valid_rate_percent": sum(found.values()) / shots * 100,
        "shots": shots,
        "seed": seed,
        "qubits": m,
        "circuit_depth": resources.get("depth"),
        "gate_count": resources.get("gates"),
        "cx_count": resources.get("cx"),
        "stage": "A",
        "oracle_note": "Stage A oracle: the tours with distance <= K are found classically "
        "and phase-marked, so this demonstrates amplitude amplification, not an "
        "independent search.",
    }


ADAPTERS = {
    "brute_force": run_brute_force,
    "qaoa": run_qaoa_adapter,
    "grover": run_grover_adapter,
}
