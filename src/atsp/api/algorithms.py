"""Adapters from the REST API to the existing solvers. Each takes the km matrix of one snapshot
(index 0 = start) and returns a JSON-friendly dict. No algorithm is re-implemented here.

Shared result fields (None where a field does not apply to the algorithm):
    algorithm, route (matrix indices, starting and ending at 0), distance_km, is_valid,
    is_exact, optimality_gap_percent, execution_time_s, timing_note

Then algorithm-specific blocks: Brute Force lists every tour; QAOA reports its sampled
statistics, the PENALIZED energy (never a distance), the penalty analysis, optimizer outcome and
simulator provenance; Grover reports its threshold search (real oracle over the valid tours),
the classical preprocessing it needed, its measurements and its circuit resources.
"""

import importlib
import secrets
import time
from math import factorial
from typing import Any

import numpy as np

from atsp.api import qaoa_profile
from atsp.api.errors import ApiError
from atsp.api.schemas import GroverConfig, QaoaConfig
from atsp.bruteforce import solve_brute_force
from atsp.core import START, Tour, tour_cost
from atsp.eval.metrics import optimality_gap, valid_tour_rate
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
        # sampled statistics: ONE final measurement of `shots` shots at the optimizer's
        # returned point (run_qaoa samples optimization.best_params), not charged to the budget
        "measurement_point": qaoa_profile.MEASUREMENT_POINT,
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

# What the adapter uses from the merged Grover implementation (atsp.grover). The same pieces as
# grover.solver.threshold_search(valid_only=True): the real threshold oracle, the valid-tour
# start state and its diffuser, then the Aer simulator method chosen by fastest_method. Loaded
# lazily: if any name is missing, Grover is reported unavailable (HTTP 409) instead of failing
# at import. lookup_oracle (the test-only oracle that is TOLD the good tours) is never used.
GROVER_API = {
    "atsp.grover.solver": (
        "grover_circuit",
        "run_circuit",
        "fastest_method",
        "optimal_iterations",
        "theory_success",
        "found_tours",
        "success_probability",
        "transpiled_resources",
    ),
    "atsp.grover.oracle": ("threshold_oracle",),
    "atsp.grover.start_state": ("tour_state", "tour_diffuser"),
}
# Constants the adapter needs (numbers, not functions).
GROVER_CONSTANTS = {
    "atsp.grover.oracle": (
        "COST_TOLERANCE",
    ),  # same tolerance as grover.oracle.good_tours
    "atsp.grover.solver": ("BASIS_GATES",),
}
GROVER_VALID_ONLY = (
    True  # search the (n-1)! valid tours, as threshold_search does by default
)
GROVER_SIMULATOR = "aer"
GROVER_ORACLE = "threshold_oracle"
GROVER_SEARCH_SPACE = "valid_tours"
GROVER_STAGE = "B"  # the real oracle (Stage A was the lookup oracle)
TOP_TOURS = 10


def _load_grover() -> dict[str, Any] | None:
    """The Grover functions and constants, or None if this checkout lacks any of them."""
    loaded: dict[str, Any] = {}
    for table, accept in (
        (GROVER_API, callable),
        (GROVER_CONSTANTS, lambda value: value is not None),
    ):
        for module_name, names in table.items():
            try:
                module = importlib.import_module(module_name)
            except ImportError:
                return None
            for name in names:
                value = getattr(module, name, None)
                if not accept(value):
                    return None
                loaded[name] = value
    return loaded


def grover_status() -> dict:
    grover = _load_grover()
    available = grover is not None
    method = grover["fastest_method"](GROVER_VALID_ONLY) if available else None
    return {
        "available": available,
        "reason": None
        if available
        else "The Grover implementation could not be loaded in this backend (atsp.grover "
        "is missing threshold_oracle, the valid-tour start state or the solver helpers).",
        "stage": GROVER_STAGE if available else None,
        "oracle": f"{GROVER_ORACLE}: marks every valid tour with distance <= K, built from "
        "the distance matrix and K only",
        "search_space": "the (n-1)! valid tours (24 for 5 locations)",
        "simulator": {"name": GROVER_SIMULATOR, "method": method},
        "default_threshold": "the shortest tour (brute force); a user threshold_km is accepted",
        "encoding": "2 bits per tour position: 2(n-1) = 8 route qubits for 5 locations, plus "
        "the oracle's cost and valid qubits",
    }


def _route_entry(
    tour: Tour, count: int, matrix: np.ndarray, threshold: float, tol: float
):
    distance = tour_cost(tour, matrix)
    return {
        "route": route_indices(tour),
        "count": int(count),
        "distance_km": distance,
        "meets_threshold": distance <= threshold + tol,
    }


def run_grover_adapter(matrix: np.ndarray, config: GroverConfig) -> dict:
    """Grover threshold search with the real oracle over the valid tours.

    1. Classical preprocessing, ONE brute-force pass (solve_brute_force): the optimum (the
       default K and the reference for the gap) and every tour's distance, from which the
       marked tours (distance <= K + COST_TOLERANCE, the rule of grover.oracle.good_tours)
       give M, hence the automatic iteration count. The oracle circuit never sees this list.
    2. Circuit: grover_circuit(threshold_oracle(matrix, K), 2(n-1), r, start=tour_state(n),
       reflect=tour_diffuser(n)), i.e. grover.solver.threshold_search(valid_only=True) without
       its second brute-force pass. r = optimal_iterations(M, (n-1)!) unless set by the user.
    3. Aer, method fastest_method(True) (matrix product state), `shots` shots, `seed`.
    4. Decode (found_tours), score against K and the optimum, transpiled resources.
    """
    grover = _load_grover()
    if grover is None:
        raise ApiError(409, "algorithm_unavailable", grover_status()["reason"])
    matrix = np.asarray(matrix, dtype=float)
    n = len(matrix)
    route_qubits = 2 * (n - 1)  # the measured route register (threshold_search's m)
    num_tours = factorial(n - 1)  # the valid search space: N = (n-1)!, never 2^qubits
    tolerance = float(grover["COST_TOLERANCE"])
    seed, seed_source = (
        (config.seed, "user")
        if config.seed is not None
        else (secrets.randbelow(2**31), "generated")
    )

    started = time.perf_counter()
    _, optimum, all_results = solve_brute_force(matrix)
    optimum = float(optimum)
    if config.threshold_km is not None:
        threshold, threshold_source = float(config.threshold_km), "user"
        threshold_rule = "threshold_km from the request"
    else:  # = grover.solver.threshold(matrix, rank=1), from the same brute-force pass
        threshold, threshold_source = optimum, "auto"
        threshold_rule = (
            "shortest tour: the brute-force optimum, so the optimal tour(s) are marked"
        )
    marked = [
        tour
        for tour, cost in sorted(all_results, key=lambda r: r[1])
        if cost <= threshold + tolerance
    ]
    preprocessing_s = time.perf_counter() - started
    preprocessing = {
        "method": "brute force (atsp.bruteforce.solve_brute_force), one pass per request",
        "tours_evaluated": len(all_results),
        "optimum_km": optimum,
        "used_for": [
            *(
                ["the default threshold K (shortest tour)"]
                if threshold_source == "auto"
                else []
            ),
            (
                "the number of marked tours M (for the automatic iteration count and the theory "
                "success)"
            ),
            "the optimality gap and the success check of the measured tours",
        ],
        "oracle_input": "the oracle circuit receives only the distance matrix and K, never "
        "the list of tours",
        "seconds": preprocessing_s,
    }
    common = {
        "algorithm": "grover",
        "is_exact": False,
        "threshold_km": threshold,
        "threshold_source": threshold_source,
        "threshold_rule": threshold_rule,
        "marked_tours": len(marked),
        "total_tours": num_tours,
        "search_space": GROVER_SEARCH_SPACE,
        "oracle": GROVER_ORACLE,
        "reference_optimum_km": optimum,
        "seed": seed,
        "seed_source": seed_source,
        "route_qubits": route_qubits,
        "classical_preprocessing": preprocessing,
        "stage": GROVER_STAGE,
    }
    if not marked:  # K below the optimum: nothing to search for, no circuit is run
        return {
            **common,
            "route": None,
            "distance_km": None,
            "is_valid": None,
            "optimality_gap_percent": None,
            "meets_threshold": None,
            "execution_time_s": time.perf_counter() - started,
            "timing_note": "No circuit was run: no tour has distance <= K.",
            "iterations": None,
            "iterations_source": None,
            "oracle_calls_per_shot": 0,
            "shots": 0,
        }

    if config.iterations is not None:
        iterations, iterations_source = config.iterations, "manual"
    else:
        iterations = grover["optimal_iterations"](len(marked), num_tours)
        iterations_source = "automatic"

    clock = time.perf_counter()
    circuit = grover["grover_circuit"](
        grover["threshold_oracle"](matrix, threshold),
        route_qubits,
        iterations,
        start=grover["tour_state"](n),
        reflect=grover["tour_diffuser"](n),
    )
    build_s = time.perf_counter() - clock
    method = grover["fastest_method"](GROVER_VALID_ONLY)
    clock = time.perf_counter()
    counts = grover["run_circuit"](
        circuit, shots=config.shots, seed=seed, method=method
    )
    simulate_s = time.perf_counter() - clock
    found = grover["found_tours"](counts, n)  # valid tours, most frequent first
    success = grover["success_probability"](counts, marked, n)
    elapsed = time.perf_counter() - started
    clock = time.perf_counter()
    resources = grover["transpiled_resources"](
        circuit.remove_final_measurements(inplace=False)
    )
    resources_s = time.perf_counter() - clock

    shots = sum(counts.values())
    valid_shots = sum(found.values())
    top_tour = next(iter(found), None)
    distance = None if top_tour is None else tour_cost(top_tour, matrix)
    return {
        **common,
        "route": route_indices(top_tour),
        "distance_km": distance,
        "is_valid": top_tour is not None,
        # distance and optimum come from the same matrix; max() only absorbs float rounding
        "optimality_gap_percent": None
        if distance is None
        else optimality_gap(max(distance, optimum), optimum),
        "meets_threshold": None
        if distance is None
        else distance <= threshold + tolerance,
        "route_source": "Most frequently measured valid tour.",
        "execution_time_s": elapsed,
        "timing_note": "Wall-clock time of the brute-force preprocessing, circuit "
        "construction and Aer simulation in the Python backend; the transpiled-resource "
        "count is timed separately (timing.resources_s).",
        "timing": {
            "preprocessing_s": preprocessing_s,
            "circuit_build_s": build_s,
            "simulation_s": simulate_s,
            "resources_s": resources_s,
        },
        "iterations": iterations,
        "iterations_source": iterations_source,
        "oracle_calls_per_shot": iterations,
        "success_probability_percent": success * 100,
        "theory_success_percent": grover["theory_success"](
            len(marked), num_tours, iterations
        )
        * 100,
        "valid_rate_percent": valid_tour_rate(valid_shots, shots),
        "valid_shots": valid_shots,
        "shots": shots,
        "simulator": {
            "name": GROVER_SIMULATOR,
            "method": method,
            "backend": "qiskit_aer.AerSimulator",
        },
        "qubits": resources.get("qubits", circuit.num_qubits),
        "circuit_depth": resources.get("depth"),
        "gate_count": resources.get("gates"),
        "cx_count": resources.get("cx"),
        "resources_note": "Transpiled Grover circuit without measurements "
        f"(basis {list(grover['BASIS_GATES'])}, optimization level 3).",
        "oracle_note": "Real threshold oracle: it adds each tour's road distances inside the "
        "circuit and flips the sign of every valid tour with distance <= K. It is built "
        "from the distance matrix and K only; brute force is used classically for the "
        "default K, the iteration count and the checks (classical_preprocessing).",
        "top_tours": [
            _route_entry(tour, count, matrix, threshold, tolerance)
            for tour, count in list(found.items())[:TOP_TOURS]
        ],
    }


ADAPTERS = {
    "brute_force": run_brute_force,
    "qaoa": run_qaoa_adapter,
    "grover": run_grover_adapter,
}
