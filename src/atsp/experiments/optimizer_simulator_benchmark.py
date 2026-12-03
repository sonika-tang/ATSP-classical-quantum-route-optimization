"""Controlled QAOA benchmark: 3 optimizers x 2 simulators x 2 depths x 3 seeds = 36 runs.

Run (one computer, one run at a time):

    python -m atsp.experiments.optimizer_simulator_benchmark              new benchmark directory
    python -m atsp.experiments.optimizer_simulator_benchmark --resume     continue the latest one
    python -m atsp.experiments.optimizer_simulator_benchmark --resume DIR continue DIR
    python -m atsp.experiments.optimizer_simulator_benchmark --analyze DIR  (re)write the analysis
                                                                            and the charts

A new benchmark gets its own directory results/qaoa_optimizer_simulator_benchmark/
benchmark_YYYYMMDD_HHMMSS/ and is never overwritten. The published benchmark that selected the
web app's configuration is archived, unchanged, in results/archive/old_benchmark_v1/ (formerly
results/QAOA_Benchmark/; REPORT.md, charts/, supporting_data/; see
Layout for both folder layouts). --resume without DIR picks the most recently created one of
all of these. Before the first run the whole
configuration is frozen (experiment_config.json): dataset hash, penalty weight, shared initial
angles per (seed, p), optimizer and simulator settings, budget, shots, seeds and library
versions. --resume recomputes that configuration from the current code and data and refuses to
continue if anything differs.

Fairness (per (p, seed)): every optimizer and both simulators get the same Hamiltonian, the
same penalty weight, the SAME initial (beta, gamma), the same budget of CIRCUIT EXECUTIONS
(atsp.qaoa.optimizers.ObjectiveEvaluator refuses to exceed it), the same shot count and the
same sampler seed. Each optimizer uses its existing default settings (not tuned here).

Adam's gradient. The exact parameter-shift gradient (gradients.PARAMETER_SHIFT) costs 2 G
circuit executions with G = 116 gates at p = 1 (232) and 232 at p = 2 (464): more than the
whole 100-execution budget, so Adam could not take a single step. Adam therefore uses the
existing central finite-difference gradient (2P = 4 / 8 executions per gradient). Both
simulators evaluate <H_C> exactly, so its error is O(h^2); validate_gradients() checks it on
this matrix through the real evaluator path before any run and aborts if it is off.

Files are written atomically (temporary file + os.replace) right after each run, so a crash
loses at most the run in progress. A completed run is never overwritten; a corrupt file is
moved to runs/corrupt/ and the run is repeated; a failed run is kept in runs/failed/ and
retried on --resume.
"""

import argparse
import contextlib
import csv
import hashlib
import io
import json
import math
import os
import platform
import shutil
import socket
import subprocess
import sys
import time
import traceback
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from qiskit.quantum_info import Statevector

from atsp.bruteforce import solve_brute_force
from atsp.core import (
    PHNOM_PENH_MATRIX_PATH,
    PROJECT_ROOT,
    RESULTS_DIR,
    all_tours,
    format_route,
    load_matrix,
    tour_cost,
)
from atsp.eval.metrics import optimality_gap, valid_tour_rate
from atsp.qaoa.circuit import build_qaoa_circuit, split_params
from atsp.qaoa.encoding import encode_tour
from atsp.qaoa.gradients import FINITE_DIFFERENCE, gate_parameter_map
from atsp.qaoa.optimizer import (
    BETA_RANGE,
    GAMMA_RANGE,
    RANDOM_INIT,
    random_initial_point,
)
from atsp.qaoa.optimizers import (
    CONVERGED,
    AdamConfig,
    CobylaConfig,
    ObjectiveEvaluator,
    SpsaConfig,
)
from atsp.qaoa.penalty import analyze_penalty
from atsp.qaoa.primitives import (
    AER,
    AER_METHOD,
    REFERENCE,
    library_versions,
    make_estimator,
)
from atsp.qaoa.qiskit_operator import (
    bits_to_basis_index,
    build_cost_hamiltonian,
    identity_offset,
)
from atsp.qaoa.solver import QAOARunResult, run_qaoa

SCHEMA = "atsp.qaoa.optimizer_simulator_benchmark/1"
OUTPUT_ROOT = (
    RESULTS_DIR / "qaoa_optimizer_simulator_benchmark"
)  # new benchmarks go here
CURRENT_BENCHMARK = (
    RESULTS_DIR / "archive" / "old_benchmark_v1"
)  # the published v1 benchmark, archived when v2 started (see Layout)
DIR_PREFIX = "benchmark_"
DATA_DIR = "supporting_data"
DETAILS_DIR = "experiment_details"
CONFIG_FILE = "experiment_config.json"

OPTIMIZERS = ("COBYLA", "SPSA", "ADAM")
SIMULATORS = (AER, REFERENCE)
DEPTHS = (1, 2)
SEEDS = (0, 1, 2)
BUDGET = 100  # circuit executions per run
SHOTS = 4096
RESTARTS = 1
LARGE = 100_000  # SPSA / Adam iteration cap: the shared budget stops them first
FD_STEP = 1e-4
EXPECTED_OPTIMUM_KM = 44.085  # stated in the task; verified against Brute Force below
EXPECTED_OPTIMUM_ROUTE = "0-2-4-3-1-0"


# ------------------------------------------------------------------ seeds


def optimizer_seed(seed: int) -> int:
    """SPSA's perturbation stream: a child of SeedSequence(seed), never the start stream."""
    return int(np.random.SeedSequence([seed, 1]).generate_state(1)[0])


def sampling_seed(seed: int) -> int:
    """Seed of the measurement sampler (the same for every optimizer and simulator)."""
    return seed


def optimizer_config(name: str, seed: int):
    if name == "COBYLA":
        return CobylaConfig()  # scipy defaults; maxiter = the budget
    if name == "SPSA":
        return SpsaConfig(maxiter=LARGE, seed=optimizer_seed(seed))
    if name == "ADAM":
        return AdamConfig(
            maxiter=LARGE, gradient=FINITE_DIFFERENCE, finite_difference_step=FD_STEP
        )
    raise ValueError(f"Optimizer {name!r} is not part of this benchmark.")


def initial_point(matrix: np.ndarray, penalty_weight: float, reps: int, seed: int):
    """The start optimize(seed=seed) would draw for restart 0: (betas, gammas).

    Drawn once per (seed, p) and shared by every optimizer and simulator.
    """
    circuit, _ = build_qaoa_circuit(
        build_cost_hamiltonian(matrix, penalty_weight), reps
    )
    point = random_initial_point(circuit, np.random.default_rng(seed))
    return split_params(circuit, point)


# ------------------------------------------------------------------ files


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating | float):
        value = float(obj)
        return value if math.isfinite(value) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def atomic_write_text(path: Path, text: str) -> None:
    """Write via a temporary file in the same directory, fsync, then os.replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as file:
        file.write(text)
        file.flush()
        os.fsync(file.fileno())
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write_text(
        path, json.dumps(_jsonable(obj), indent=2, ensure_ascii=False) + "\n"
    )


def write_new_json(path: Path, obj: Any) -> None:
    """Write a file that must not exist yet (frozen configuration files)."""
    if Path(path).exists():
        raise FileExistsError(f"Refusing to overwrite {path}.")
    atomic_write_json(path, obj)


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


@contextlib.contextmanager
def benchmark_lock(directory: Path):
    """Refuse a second runner on the same benchmark (runs must be sequential)."""
    lock = Layout.of(directory).data / "benchmark.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        pid = lock.read_text(encoding="utf-8").strip()
        if pid.isdigit() and _pid_alive(int(pid)):
            raise RuntimeError(
                f"Another benchmark process (PID {pid}) holds {lock}; runs must be sequential."
            ) from None
        lock.unlink()  # stale lock of a process that no longer exists
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    try:
        yield
    finally:
        with contextlib.suppress(FileNotFoundError):
            lock.unlink()


def _pid_alive(pid: int) -> bool:
    try:
        import psutil

        return psutil.pid_exists(pid)
    except ImportError:  # pragma: no cover - psutil is optional
        return True  # cannot tell: be safe


# ------------------------------------------------------------- environment


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args],
            check=False,
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=20,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def dependency_versions() -> dict[str, str | None]:
    from importlib.metadata import PackageNotFoundError, version

    versions: dict[str, str | None] = dict(library_versions())
    for package in ("pandas", "fastapi", "pydantic", "psutil"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


def environment_info() -> dict[str, Any]:
    """The computer the timings were measured on."""
    info: dict[str, Any] = {
        "hostname_sha256": sha256_bytes(socket.gethostname().encode())[:16],
        "platform": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "python": sys.version,
        "python_executable": sys.executable,
        "versions": dependency_versions(),
        "thread_environment": {
            key: os.environ.get(key)
            for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        },
        "git_commit": _git("rev-parse", "HEAD"),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty_files": (_git("status", "--porcelain") or "").splitlines(),
        "execution": "sequential, one process, one run at a time",
    }
    try:
        import psutil

        info["physical_cpus"] = psutil.cpu_count(logical=False)
        info["total_memory_gb"] = round(psutil.virtual_memory().total / 2**30, 2)
        freq = psutil.cpu_freq()
        info["cpu_max_mhz"] = None if freq is None else freq.max
    except ImportError:  # pragma: no cover
        pass
    return info


# ------------------------------------------------------------ configuration


def location_names(matrix_path: Path) -> list[str]:
    with open(matrix_path, encoding="utf-8") as file:
        return next(csv.reader(file))[1:]


def build_configuration(matrix_path: Path = PHNOM_PENH_MATRIX_PATH) -> dict[str, Any]:
    """Everything that defines the experiment. Deterministic: same code + data -> same dict."""
    matrix = load_matrix(matrix_path)
    analysis = analyze_penalty(matrix)
    weight = analysis.suggested_penalty_weight
    tour, cost, all_results = solve_brute_force(matrix)
    cost_op = build_cost_hamiltonian(matrix, weight)

    starts = {}
    for seed in SEEDS:
        for p in DEPTHS:
            circuit, scale = build_qaoa_circuit(cost_op, p)
            betas, gammas = initial_point(matrix, weight, p, seed)
            starts[f"seed{seed}_p{p}"] = {
                "seed": seed,
                "p": p,
                "betas": [float(b) for b in betas],
                "gammas": [float(g) for g in gammas],
                "physical_gammas": [float(g) / scale for g in gammas],
                "circuit_scale": scale,
                "num_parameters": circuit.num_parameters,
            }

    optimizers = {name: optimizer_config(name, 0).to_dict() for name in OPTIMIZERS}
    optimizers["SPSA"]["seed"] = "per run: optimizer_seed(seed)"
    plan = run_plan()
    return {
        "schema": SCHEMA,
        "dataset": {
            "path": matrix_path.relative_to(PROJECT_ROOT).as_posix(),
            "sha256": sha256_file(matrix_path),
            "locations": len(matrix),
            "location_order": location_names(matrix_path),
            "start_location_index": 0,
            "units": "km",
        },
        "problem": {
            "qubits": len(matrix) ** 2 - 2 * len(matrix) + 1,
            "binary_assignments": 2 ** ((len(matrix) - 1) ** 2),
            "valid_tours": len(all_results),
            "brute_force_optimal_route": format_route(tour),
            "brute_force_optimal_distance_km": float(cost),
            "brute_force_verified": bool(
                format_route(tour) == EXPECTED_OPTIMUM_ROUTE
                and np.isclose(cost, EXPECTED_OPTIMUM_KM)
            ),
        },
        "hamiltonian": {
            "formulation": "QUBO Q(x) = C(x) + lambda * (P_position(x) + P_city(x)) on "
            "(n-1)^2 one-hot variables x[city, position] (city 0 fixed), mapped to an Ising "
            "SparsePauliOp (atsp.qaoa.qiskit_operator.build_cost_hamiltonian). The "
            "optimizers minimize the exact, UNSCALED <H_C> (identity offset included); the "
            "circuit uses H_C / scale.",
            "pauli_terms": len(cost_op),
            "uniform_superposition_energy": identity_offset(cost_op),
        },
        "penalty": {
            "method": "atsp.qaoa.penalty.analyze_penalty(matrix).suggested_penalty_weight "
            "(margin x sufficient bound C_max / P_min), computed once and frozen for all runs",
            "penalty_weight": weight,
            "penalty_weight_bound": analysis.penalty_weight_bound,
            "margin": analysis.margin,
        },
        "design": {
            "optimizers": list(OPTIMIZERS),
            "simulators": list(SIMULATORS),
            "depths": list(DEPTHS),
            "seeds": list(SEEDS),
            "initialization": RANDOM_INIT,
            "restarts": RESTARTS,
            "total_runs": len(plan),
            "execution": "sequential on one computer; one run at a time",
        },
        "budget": {
            "max_circuit_executions_per_run": BUDGET,
            "unit": "circuit execution = one exact expectation value of one circuit at one "
            "parameter point (objective evaluations incl. SPSA / finite-difference "
            "perturbations, plus parameter-shift circuits if any). Enforced by "
            "atsp.qaoa.optimizers.ObjectiveEvaluator (raises BudgetExhausted, never "
            "exceeded). Not charged: one verification of the final energy when the optimizer "
            "never evaluated its own answer (energy_source = 'verified'), and the final "
            "sampling.",
            "spsa_and_adam_iteration_cap": LARGE,
            "adam_gradient_adjustment": "Adam uses central finite differences (2P = 4 / 8 "
            "executions per gradient at p = 1 / 2). The exact parameter-shift gradient costs "
            "232 (p = 1) / 464 (p = 2) executions, more than the whole budget, so Adam could "
            "not take a single step with it. Finite differences are validated in "
            "gradient_validation.json.",
        },
        "shots": SHOTS,
        "initial_parameters": {
            "method": "atsp.qaoa.optimizer.random_initial_point(circuit, "
            "np.random.default_rng(seed)): beta ~ U"
            f"{list(BETA_RANGE)}, normalized gamma ~ U[0, 2 pi], drawn once per (seed, p) "
            "and shared by every optimizer and simulator",
            "beta_range": list(BETA_RANGE),
            "gamma_range": list(GAMMA_RANGE),
            "gamma_convention": "normalized (circuit uses H_C / scale); physical = gamma / scale",
            "vectors": starts,
        },
        "seeds": {
            "parameter_initialization": "np.random.default_rng(seed) -> initial_parameters",
            "optimizer_randomness": "SPSA perturbations: "
            "int(np.random.SeedSequence([seed, 1]).generate_state(1)[0]); COBYLA and "
            "Adam (finite differences on an exact objective) are deterministic",
            "measurement_sampling": "sampler seed = seed (same for every optimizer and "
            "simulator; Aer and Reference use different random generators, so equal seeds "
            "do not give equal counts across simulators)",
            "per_seed": {
                str(seed): {
                    "parameter_initialization": seed,
                    "optimizer": optimizer_seed(seed),
                    "measurement_sampling": sampling_seed(seed),
                }
                for seed in SEEDS
            },
        },
        "optimizers": optimizers,
        "simulators": {
            AER: {
                "estimator": "qiskit_aer.primitives.EstimatorV2",
                "sampler": "qiskit_aer.primitives.SamplerV2",
                "backend_method": AER_METHOD,
                "expectation": "exact statevector expectation (precision 0, no shot noise)",
                "sampling": f"{SHOTS} shots, seeded (seed_simulator)",
            },
            REFERENCE: {
                "estimator": "qiskit.primitives.StatevectorEstimator",
                "sampler": "qiskit.primitives.StatevectorSampler",
                "backend_method": "qiskit.quantum_info.Statevector",
                "expectation": "exact statevector expectation (precision 0, no shot noise)",
                "sampling": f"{SHOTS} shots, seeded (numpy default_rng)",
            },
            "comparability": "Both estimators are exact, so the optimization objective is "
            "identical up to ~1e-11 floating-point differences; both samplers draw the "
            "same number of shots from the exact output distribution but with different "
            "random generators. Differences between simulators therefore come from "
            "floating-point divergence of the optimizer path, sampling noise and speed - "
            "not from shot noise in the objective.",
        },
        "dependency_versions": dependency_versions(),
        "runs": plan,
    }


def run_plan() -> list[dict[str, Any]]:
    plan = []
    for optimizer in OPTIMIZERS:
        for simulator in SIMULATORS:
            for p in DEPTHS:
                for seed in SEEDS:
                    plan.append(
                        {
                            "run_id": f"run_{len(plan) + 1:03d}",
                            "optimizer": optimizer,
                            "simulator": simulator,
                            "p": p,
                            "seed": seed,
                        }
                    )
    return plan


def fingerprint(config: dict[str, Any]) -> str:
    return sha256_bytes(canonical(_jsonable(config)).encode())


# -------------------------------------------------------- gradient validation


def validate_gradients(config: dict[str, Any], matrix: np.ndarray) -> dict[str, Any]:
    """Adam's finite-difference gradient through the REAL evaluator path vs an independent
    Statevector central difference (h = 1e-5), both simulators, p = 1 and 2, seed-0 starts.
    Also checks Aer's exact parameter-shift gradient at p = 1."""
    from qiskit.quantum_info import Statevector

    from atsp.qaoa.gradients import PARAMETER_SHIFT

    weight = config["penalty"]["penalty_weight"]
    op = build_cost_hamiltonian(matrix, weight)

    def exact(circuit, x):
        return Statevector(circuit.assign_parameters(x)).expectation_value(op).real

    checks = []
    for p in DEPTHS:
        circuit, _ = build_qaoa_circuit(op, p)
        start = config["initial_parameters"]["vectors"][f"seed0_p{p}"]
        x = np.array(start["betas"] + start["gammas"])
        h = 1e-5
        eye = np.eye(len(x))
        reference = np.array(
            [
                (exact(circuit, x + h * e) - exact(circuit, x - h * e)) / (2 * h)
                for e in eye
            ]
        )
        methods = [(sim, FINITE_DIFFERENCE) for sim in SIMULATORS]
        if p == 1:
            methods.append((AER, PARAMETER_SHIFT))
        for simulator, method in methods:
            evaluator = ObjectiveEvaluator(
                circuit, op, make_estimator(simulator), 10_000
            )
            grad = evaluator.gradient(x, method, FD_STEP)
            error = float(np.abs(grad - reference).max())
            scale = float(max(1.0, np.abs(reference).max()))
            checks.append(
                {
                    "p": p,
                    "simulator": simulator,
                    "method": method,
                    "gradient": grad.tolist(),
                    "independent_reference": reference.tolist(),
                    "max_abs_error": error,
                    "relative_error": error / scale,
                    "circuit_executions": evaluator.circuit_executions,
                    "passed": error / scale <= 1e-4,
                }
            )
    return {
        "reference": "qiskit.quantum_info.Statevector central difference, h = 1e-5 "
        "(no estimator, no gate unrolling)",
        "tolerance": "relative error <= 1e-4 of the largest gradient component",
        "parameter_shift_gate_count_p1": gate_parameter_map(
            build_qaoa_circuit(op, 1)[0]
        ).num_gates,
        "checks": checks,
        "all_passed": all(check["passed"] for check in checks),
    }


# --------------------------------------------------------------------- run


def exact_probabilities(run: QAOARunResult, matrix: np.ndarray) -> dict[str, float]:
    """Noise-free P(valid), P(optimal) and mean valid cost of the optimized state.

    Read from the final statevector (no shots), over the (n-1)! valid assignments.
    """
    n = len(matrix)
    bound = run.circuit.assign_parameters(run.optimization.best_params)
    probabilities = Statevector(bound).probabilities()
    tours = all_tours(n)
    p = np.array(
        [probabilities[bits_to_basis_index(encode_tour(tour, n))] for tour in tours]
    )
    costs = np.array([tour_cost(tour, matrix) for tour in tours])
    return {
        "exact_p_valid": float(p.sum()),
        "exact_p_optimal": float(p[np.isclose(costs, costs.min())].sum()),
        "exact_mean_valid_distance": float(p @ costs / p.sum()),
    }


def run_one(spec: dict, config: dict, matrix: np.ndarray) -> tuple[dict, dict]:
    """Execute one planned run. Returns (record, raw counts)."""
    p, seed = spec["p"], spec["seed"]
    start = config["initial_parameters"]["vectors"][f"seed{seed}_p{p}"]
    opt_config = optimizer_config(spec["optimizer"], seed)
    optimum = config["problem"]["brute_force_optimal_distance_km"]

    started = time.perf_counter()
    run = run_qaoa(
        matrix,
        penalty_weight=config["penalty"]["penalty_weight"],
        reps=p,
        restarts=RESTARTS,
        shots=SHOTS,
        seed=sampling_seed(seed),
        maxiter=BUDGET,
        initial_betas=start["betas"],
        initial_gammas=start["gammas"],
        initialization=RANDOM_INIT,
        simulator=spec["simulator"],
        optimizer=opt_config,
    )
    elapsed = time.perf_counter() - started

    best = run.optimization.best_run
    report = run.report()
    valid_costs = np.concatenate(
        [np.full(s.count, s.cost) for s in run.decoded if s.valid] or [np.array([])]
    )
    total_shots = int(sum(s.count for s in run.decoded))
    valid_shots = int(valid_costs.size)
    best_cost = run.metrics["best_cost"]
    offset = identity_offset(run.cost_op)
    record = {
        **spec,
        "status": "completed",
        "initialization": RANDOM_INIT,
        "initial_betas": start["betas"],
        "initial_gammas": start["gammas"],
        "final_betas": report["betas"],
        "final_gammas": report["gammas"],
        "final_physical_gammas": report["physical_gammas"],
        "penalty_weight": run.penalty_weight,
        "shots": SHOTS,
        "initial_expected_energy": best.initial_energy,
        "final_expected_energy": best.energy,
        "energy_source": best.energy_source,
        "uniform_superposition_energy": offset,
        "energy_progress": (offset - best.energy) / (offset - optimum),
        "best_valid_distance_km": best_cost,
        "best_route": format_route(run.metrics["best_tour"]),
        "mean_valid_distance_km": float(valid_costs.mean()) if valid_shots else None,
        "median_valid_distance_km": float(np.median(valid_costs))
        if valid_shots
        else None,
        "valid_measurements": valid_shots,
        "invalid_measurements": total_shots - valid_shots,
        "total_measurements": total_shots,
        "valid_solution_rate_percent": valid_tour_rate(valid_shots, total_shots),
        "optimality_gap_percent": None
        if best_cost is None
        else optimality_gap(best_cost, optimum),
        "reference_optimum_km": optimum,
        "found_optimum": best_cost is not None and bool(np.isclose(best_cost, optimum)),
        "optimal_measurements": round(run.metrics["optimal_frequency"] * total_shots),
        "distinct_bitstrings": len(run.counts),
        **exact_probabilities(run, matrix),
        "counters": {
            "budget_circuit_executions": BUDGET,
            "optimizer_iterations": best.iterations,
            "objective_evaluations": best.nfev,
            "gradient_evaluations": best.gradient_evaluations,
            "gradient_circuit_executions": best.gradient_circuit_executions,
            "circuit_executions_charged": best.circuit_executions,
            "estimator_primitive_calls": best.primitive_calls,
            "uncharged_verification_evaluations": int(best.energy_source == "verified"),
            "sampler_primitive_calls": 1,
            "sampled_shots": total_shots,
        },
        "termination": best.termination,
        "budget_reached": best.termination == "max_evaluations",
        "converged": best.termination == CONVERGED,
        "optimizer_success": best.success,
        "optimizer_status": best.status,
        "optimizer_message": best.message,
        "optimizer_settings": best.config,
        "optimizer_seed": best.optimizer_seed,
        "sampling_seed": sampling_seed(seed),
        "parameter_initialization_seed": seed,
        "simulator_settings": run.simulator,
        "circuit": {
            "qubits": run.circuit.num_qubits,
            "depth": run.resources["depth"],
            "gates": run.resources["gates"],
            "cx": run.resources["gate_counts"].get("cx", 0),
            "scale": run.scale,
        },
        "energy_history": run.optimization.energy_history[run.optimization.best_index],
        "timing": {
            "execution_time_s": elapsed,
            "optimizer_time_s": best.execution_time_s,
            "note": "execution_time_s = wall clock of solver.run_qaoa (circuit build, "
            "optimization, sampling, decoding, metrics); optimizer_time_s = the optimizer "
            "loop only",
        },
        "software_versions": dependency_versions(),
        "error": None,
    }
    return record, dict(sorted(run.counts.items()))


# ----------------------------------------------------------------- state


@dataclass(frozen=True)
class Layout:
    """Where each file of a benchmark lives.

    STRUCTURED (every new benchmark, and results/QAOA_Benchmark/):
        REPORT.md                      the written report (by hand, never generated)
        charts/                        PNG charts (generated by analyze)
        supporting_data/               `data`: summary.csv / .json, optimizer_comparison.md,
                                       simulator_comparison.md, runs/, raw_counts/
            experiment_details/        `details`: frozen configuration files and the manifest
    FLAT (benchmarks written before the reorganization): everything in one directory.

    Run records store raw_counts_file relative to `data` (the folder holding runs/ and
    raw_counts/), so records read the same in both layouts and never need rewriting.
    """

    root: Path
    data: Path
    details: Path

    @classmethod
    def of(cls, root: Path) -> "Layout":
        root = Path(root)
        flat = (root / CONFIG_FILE).exists() and not (root / DATA_DIR).is_dir()
        if flat:
            return cls(root, root, root)
        return cls(root, root / DATA_DIR, root / DATA_DIR / DETAILS_DIR)

    @property
    def runs(self) -> Path:
        return self.data / "runs"

    @property
    def raw_counts(self) -> Path:
        return self.data / "raw_counts"

    @property
    def charts(self) -> Path:
        return self.root / "charts"

    @property
    def report(self) -> Path:
        return self.root / "REPORT.md"

    def detail(self, name: str) -> Path:
        return self.details / name


def run_path(directory: Path, run_id: str) -> Path:
    return Layout.of(directory).runs / f"{run_id}.json"


def counts_path(directory: Path, run_id: str) -> Path:
    return Layout.of(directory).raw_counts / f"{run_id}.json"


def seal(record: dict) -> dict:
    """Add record_sha256 over the canonical JSON of everything else."""
    record = _jsonable({k: v for k, v in record.items() if k != "record_sha256"})
    record["record_sha256"] = sha256_bytes(canonical(record).encode())
    return record


def load_run(directory: Path, run_id: str, config_fp: str) -> tuple[str, dict | None]:
    """('missing' | 'completed' | 'failed' | 'corrupt', record)."""
    path = run_path(directory, run_id)
    if not path.exists():
        return "missing", None
    try:
        record = read_json(path)
        body = {k: v for k, v in record.items() if k != "record_sha256"}
        if record.get("record_sha256") != sha256_bytes(canonical(body).encode()):
            return "corrupt", None
        if record.get("config_fingerprint") != config_fp:
            return "corrupt", None
        if record.get("status") == "completed":
            counts = counts_path(directory, run_id)
            if not counts.exists() or sha256_file(counts) != record.get(
                "raw_counts_sha256"
            ):
                return "corrupt", None
            return "completed", record
        if record.get("status") == "failed":
            return "failed", record
    except (OSError, ValueError, AttributeError):
        pass
    return "corrupt", None


def _move_aside(path: Path, folder: str) -> Path:
    target_dir = path.parent / folder
    target_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    target = target_dir / f"{path.stem}.{stamp}{path.suffix}"
    shutil.move(str(path), target)
    return target


MANIFEST_FIELDS = (
    "run_id",
    "optimizer",
    "simulator",
    "p",
    "seed",
    "status",
    "attempts",
    "termination",
    "valid_solution_rate_percent",
    "best_valid_distance_km",
    "optimality_gap_percent",
    "final_expected_energy",
    "circuit_executions_charged",
    "execution_time_s",
    "finished_at",
    "result_file",
    "error",
)


def write_manifest(directory: Path, config: dict, config_fp: str) -> list[dict]:
    rows = []
    for spec in config["runs"]:
        state, record = load_run(directory, spec["run_id"], config_fp)
        failed_dir = Layout.of(directory).runs / "failed"
        attempts = (
            len(list(failed_dir.glob(f"{spec['run_id']}.*.json")))
            if failed_dir.exists()
            else 0
        )
        row = {
            **{k: spec[k] for k in ("run_id", "optimizer", "simulator", "p", "seed")}
        }
        row["status"] = "pending" if state == "missing" else state
        row["attempts"] = attempts + (state in ("completed", "failed"))
        if record:
            row.update(
                {
                    "termination": record.get("termination"),
                    "valid_solution_rate_percent": record.get(
                        "valid_solution_rate_percent"
                    ),
                    "best_valid_distance_km": record.get("best_valid_distance_km"),
                    "optimality_gap_percent": record.get("optimality_gap_percent"),
                    "final_expected_energy": record.get("final_expected_energy"),
                    "circuit_executions_charged": (record.get("counters") or {}).get(
                        "circuit_executions_charged"
                    ),
                    "execution_time_s": (record.get("timing") or {}).get(
                        "execution_time_s"
                    ),
                    "finished_at": record.get("finished_at"),
                    "result_file": f"runs/{spec['run_id']}.json",
                    "error": (record.get("error") or {}).get("message")
                    if record.get("error")
                    else None,
                }
            )
        rows.append(row)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=MANIFEST_FIELDS, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: row.get(k) for k in MANIFEST_FIELDS})
    atomic_write_text(
        Layout.of(directory).detail("run_manifest.csv"), buffer.getvalue()
    )
    return rows


# --------------------------------------------------------------- driver


def create_benchmark(root: Path = OUTPUT_ROOT) -> Path:
    """Freeze the configuration into a new benchmark directory (no run yet)."""
    config = build_configuration()
    if not config["problem"]["brute_force_verified"]:
        raise RuntimeError(
            "Brute Force optimum differs from the stated 44.085 km / 0-2-4-3-1-0: "
            f"{config['problem']}. Stopping."
        )
    matrix = load_matrix(PHNOM_PENH_MATRIX_PATH)
    validation = validate_gradients(config, matrix)
    if not validation["all_passed"]:
        raise RuntimeError(
            "Adam's gradient failed validation; not running the benchmark. "
            + json.dumps(
                [
                    c | {"gradient": None, "independent_reference": None}
                    for c in validation["checks"]
                ]
            )
        )
    root.mkdir(parents=True, exist_ok=True)
    created = datetime.now().astimezone().replace(microsecond=0)
    directory = root / f"{DIR_PREFIX}{created.strftime('%Y%m%d_%H%M%S')}"
    directory.mkdir()  # raises if it exists: never reuse a directory
    layout = Layout.of(directory)  # empty directory -> structured layout
    layout.details.mkdir(parents=True)
    config_fp = fingerprint(config)
    config_file = {
        **config,
        "config_fingerprint": config_fp,
        "created_at": created.isoformat(),  # benchmark_id() derives the name from it
    }
    write_new_json(layout.detail(CONFIG_FILE), config_file)
    write_new_json(layout.detail("environment.json"), environment_info())
    shutil.copyfile(PHNOM_PENH_MATRIX_PATH, layout.detail("matrix_snapshot.csv"))
    write_new_json(
        layout.detail("initial_parameters.json"),
        {
            "method": config["initial_parameters"]["method"],
            "parameter_order": "betas (layer 1..p), then normalized gammas (layer 1..p)",
            "shared_by": "every optimizer and simulator with the same (seed, p)",
            "vectors": config["initial_parameters"]["vectors"],
        },
    )
    analysis = analyze_penalty(matrix)
    write_new_json(
        layout.detail("penalty_analysis.json"),
        {
            "analysis": analysis.to_dict(legacy_aliases=False),
            "selected_penalty_weight": config["penalty"]["penalty_weight"],
            "rule": config["penalty"]["method"],
            "above_sufficient_bound": config["penalty"]["penalty_weight"]
            > analysis.penalty_weight_bound,
        },
    )
    write_new_json(layout.detail("gradient_validation.json"), validation)
    layout.runs.mkdir()
    layout.raw_counts.mkdir()
    write_manifest(directory, config_file, config_fp)
    return directory


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def verify_configuration(directory: Path) -> tuple[dict, str]:
    """The stored configuration, after checking that current code + data reproduce it."""
    layout = Layout.of(directory)
    stored = read_json(layout.detail(CONFIG_FILE))
    stored_fp = stored.get("config_fingerprint")
    body = {
        k: v for k, v in stored.items() if k not in ("config_fingerprint", "created_at")
    }
    if fingerprint(body) != stored_fp:
        raise RuntimeError(f"{layout.detail(CONFIG_FILE)} was modified after creation.")
    current = build_configuration()
    if fingerprint(current) != stored_fp:
        diffs = [
            k
            for k in current
            if canonical(_jsonable(current[k])) != canonical(body.get(k))
        ]
        raise RuntimeError(
            "The current code / data / library versions no longer reproduce the frozen "
            f"configuration (differences in: {diffs}). Refusing to resume."
        )
    if sha256_file(layout.detail("matrix_snapshot.csv")) != stored["dataset"]["sha256"]:
        raise RuntimeError(
            "matrix_snapshot.csv does not match the configured dataset hash."
        )
    return stored, stored_fp


def execute(directory: Path) -> dict[str, int]:
    """Run every missing / failed / corrupt run of `directory`, one at a time."""
    config, config_fp = verify_configuration(directory)
    matrix = np.loadtxt(
        Layout.of(directory).detail("matrix_snapshot.csv"),
        delimiter=",",
        skiprows=1,
        usecols=range(1, config["dataset"]["locations"] + 1),
    )
    if not np.array_equal(matrix, load_matrix(PHNOM_PENH_MATRIX_PATH)):
        raise RuntimeError("matrix_snapshot.csv does not parse to the dataset matrix.")
    tally = {"completed_before": 0, "completed_now": 0, "failed_now": 0}
    with benchmark_lock(directory):
        for index, spec in enumerate(config["runs"], start=1):
            run_id = spec["run_id"]
            state, _ = load_run(directory, run_id, config_fp)
            label = (
                f"[{index:2d}/{len(config['runs'])}] {run_id} {spec['optimizer']:<6} "
                f"{spec['simulator']:<9} p={spec['p']} seed={spec['seed']}"
            )
            if state == "completed":
                tally["completed_before"] += 1
                print(f"{label}  already completed - skipped", flush=True)
                continue
            if state == "corrupt":
                moved = _move_aside(run_path(directory, run_id), "corrupt")
                print(f"{label}  corrupt result moved to {moved.name}", flush=True)
            elif state == "failed":
                moved = _move_aside(run_path(directory, run_id), "failed")
                print(
                    f"{label}  retrying failed run (previous kept as {moved.name})",
                    flush=True,
                )
            counts_file = counts_path(directory, run_id)
            if counts_file.exists():  # orphan counts of an interrupted or corrupt run
                _move_aside(counts_file, "orphaned")

            started_at = _now()
            try:
                record, counts = run_one(spec, config, matrix)
                atomic_write_json(
                    counts_file,
                    {
                        "run_id": run_id,
                        "shots": SHOTS,
                        "bit_order": "Qiskit (qubit 0 rightmost)",
                        "counts": counts,
                    },
                )
                record["raw_counts_file"] = f"raw_counts/{run_id}.json"
                record["raw_counts_sha256"] = sha256_file(counts_file)
                tally["completed_now"] += 1
                summary = (
                    f"E={record['final_expected_energy']:.2f} {record['termination']:<15} "
                    f"exec={record['counters']['circuit_executions_charged']:<3} "
                    f"valid={record['valid_solution_rate_percent']:.3f}% "
                    f"best={record['best_valid_distance_km']} "
                    f"({record['timing']['execution_time_s']:.1f} s)"
                )
            except Exception as error:  # noqa: BLE001 - record it, never fabricate a result
                record = {
                    **spec,
                    "status": "failed",
                    "error": {
                        "type": type(error).__name__,
                        "message": str(error),
                        "traceback": traceback.format_exc(),
                    },
                    "software_versions": dependency_versions(),
                }
                tally["failed_now"] += 1
                summary = f"FAILED: {type(error).__name__}: {error}"
            record.update(
                {
                    "config_fingerprint": config_fp,
                    "started_at": started_at,
                    "finished_at": _now(),
                }
            )
            atomic_write_json(run_path(directory, run_id), seal(record))
            write_manifest(directory, config, config_fp)
            print(f"{label}  {summary}", flush=True)
    rows = write_manifest(directory, config, config_fp)
    tally["completed_total"] = sum(r["status"] == "completed" for r in rows)
    tally["failed_total"] = sum(r["status"] == "failed" for r in rows)
    tally["planned"] = len(rows)
    return tally


def benchmark_id(config: dict) -> str:
    """benchmark_YYYYMMDD_HHMMSS from the frozen creation time. Independent of the folder
    name, so a benchmark keeps its identity when its folder is moved or renamed."""
    created = datetime.fromisoformat(config["created_at"])
    return f"{DIR_PREFIX}{created.strftime('%Y%m%d_%H%M%S')}"


def latest_benchmark(
    root: Path = OUTPUT_ROOT, current: Path = CURRENT_BENCHMARK
) -> Path:
    """The most recently created benchmark: benchmark_* folders under `root`, plus the
    published current benchmark (results/QAOA_Benchmark), ordered by their frozen created_at."""
    candidates = [p for p in Path(root).glob(f"{DIR_PREFIX}*") if p.is_dir()]
    if Path(current).is_dir():
        candidates.append(Path(current))
    dated = []
    for path in candidates:
        config_file = Layout.of(path).detail(CONFIG_FILE)
        if config_file.exists():
            created = datetime.fromisoformat(read_json(config_file)["created_at"])
            dated.append((created, str(path), path))
    if not dated:
        raise FileNotFoundError(f"No benchmark under {root} or {current} to resume.")
    return max(dated)[2]


# ---------------------------------------------------------------- analysis


def _values(rows: Iterable[dict], key: str) -> list[float]:
    return [r[key] for r in rows if r.get(key) is not None]


def _mean(values: Sequence[float]) -> float | None:
    return float(np.mean(values)) if values else None


def _std(values: Sequence[float]) -> float | None:
    """Sample standard deviation (ddof = 1) over seeds; None for fewer than 2 values."""
    return float(np.std(values, ddof=1)) if len(values) > 1 else None


def group_stats(rows: Sequence[dict]) -> dict[str, Any]:
    done = [r for r in rows if r["status"] == "completed"]
    counter = lambda key: [
        r["counters"][key] for r in done if r["counters"].get(key) is not None
    ]
    rates = _values(done, "valid_solution_rate_percent")
    energies = _values(done, "final_expected_energy")
    best = _values(done, "best_valid_distance_km")
    gaps = _values(done, "optimality_gap_percent")
    return {
        "runs": len(rows),
        "completed": len(done),
        "failed": sum(r["status"] == "failed" for r in rows),
        "runs_with_valid_samples": sum(r["valid_measurements"] > 0 for r in done),
        "runs_finding_optimum": sum(bool(r["found_optimum"]) for r in done),
        "mean_valid_rate_percent": _mean(rates),
        "std_valid_rate_percent": _std(rates),
        "min_valid_rate_percent": min(rates) if rates else None,
        "best_valid_distance_km": min(best) if best else None,
        "mean_best_valid_distance_km": _mean(best),
        "std_best_valid_distance_km": _std(best),
        "mean_valid_distance_km": _mean(_values(done, "mean_valid_distance_km")),
        "median_valid_distance_km": _mean(_values(done, "median_valid_distance_km")),
        "best_optimality_gap_percent": min(gaps) if gaps else None,
        "mean_optimality_gap_percent": _mean(gaps),
        "mean_final_energy": _mean(energies),
        "std_final_energy": _std(energies),
        "mean_energy_progress": _mean(_values(done, "energy_progress")),
        "mean_exact_p_valid_percent": None
        if not done
        else _mean([100 * r["exact_p_valid"] for r in done]),
        "mean_exact_p_optimal_percent": None
        if not done
        else _mean([100 * r["exact_p_optimal"] for r in done]),
        "mean_execution_time_s": _mean([r["timing"]["execution_time_s"] for r in done]),
        "mean_optimizer_time_s": _mean([r["timing"]["optimizer_time_s"] for r in done]),
        "mean_objective_evaluations": _mean(counter("objective_evaluations")),
        "mean_gradient_evaluations": _mean(counter("gradient_evaluations")),
        "mean_circuit_executions": _mean(counter("circuit_executions_charged")),
        "mean_primitive_calls": _mean(counter("estimator_primitive_calls")),
        "mean_iterations": _mean(counter("optimizer_iterations")),
        "convergence_rate": None
        if not done
        else sum(r["converged"] for r in done) / len(done),
        "budget_reached_runs": sum(r["budget_reached"] for r in done),
        "terminations": {
            t: sum(r["termination"] == t for r in done)
            for t in dict.fromkeys(r["termination"] for r in done)
        },
    }


def load_records(directory: Path) -> tuple[dict, list[dict]]:
    config, config_fp = read_json(Layout.of(directory).detail(CONFIG_FILE)), None
    config_fp = config["config_fingerprint"]
    records = []
    for spec in config["runs"]:
        state, record = load_run(directory, spec["run_id"], config_fp)
        records.append(record if record else {**spec, "status": state})
    return config, records


def analyze(directory: Path) -> dict[str, Any]:
    """summary.csv / summary.json / optimizer_comparison.md / simulator_comparison.md, and the
    PNG charts (benchmark_charts.write_charts), all computed from the run records."""
    config, records = load_records(directory)

    def select(**keys):
        return [r for r in records if all(r[k] == v for k, v in keys.items())]

    groups = [
        {
            "optimizer": o,
            "simulator": s,
            "p": p,
            **group_stats(select(optimizer=o, simulator=s, p=p)),
        }
        for o in OPTIMIZERS
        for s in SIMULATORS
        for p in DEPTHS
    ]
    by_optimizer = [
        {"optimizer": o, "p": p, **group_stats(select(optimizer=o, p=p))}
        for p in DEPTHS
        for o in OPTIMIZERS
    ]
    by_simulator = [
        {"simulator": s, "p": p, **group_stats(select(simulator=s, p=p))}
        for p in DEPTHS
        for s in SIMULATORS
    ]
    by_depth = [
        {"optimizer": o, "p": p, **group_stats(select(optimizer=o, p=p))}
        for o in OPTIMIZERS
        for p in DEPTHS
    ]
    paired = []
    for o in OPTIMIZERS:
        for p in DEPTHS:
            for seed in SEEDS:
                a = select(optimizer=o, simulator=AER, p=p, seed=seed)[0]
                r = select(optimizer=o, simulator=REFERENCE, p=p, seed=seed)[0]
                if a["status"] == r["status"] == "completed":
                    paired.append(
                        {
                            "optimizer": o,
                            "p": p,
                            "seed": seed,
                            "aer_energy": a["final_expected_energy"],
                            "reference_energy": r["final_expected_energy"],
                            "abs_energy_difference": abs(
                                a["final_expected_energy"] - r["final_expected_energy"]
                            ),
                            "max_abs_angle_difference": float(
                                np.max(
                                    np.abs(
                                        np.array(a["final_betas"] + a["final_gammas"])
                                        - np.array(r["final_betas"] + r["final_gammas"])
                                    )
                                )
                            ),
                            "same_circuit_executions": a["counters"][
                                "circuit_executions_charged"
                            ]
                            == r["counters"]["circuit_executions_charged"],
                            "aer_valid_rate_percent": a["valid_solution_rate_percent"],
                            "reference_valid_rate_percent": r[
                                "valid_solution_rate_percent"
                            ],
                            "aer_exact_p_valid": a["exact_p_valid"],
                            "reference_exact_p_valid": r["exact_p_valid"],
                            "aer_best_km": a["best_valid_distance_km"],
                            "reference_best_km": r["best_valid_distance_km"],
                            "aer_time_s": a["timing"]["execution_time_s"],
                            "reference_time_s": r["timing"]["execution_time_s"],
                        }
                    )
    per_run = [
        {
            k: r.get(k)
            for k in (
                "run_id",
                "optimizer",
                "simulator",
                "p",
                "seed",
                "status",
                "termination",
                "valid_solution_rate_percent",
                "valid_measurements",
                "best_valid_distance_km",
                "best_route",
                "mean_valid_distance_km",
                "median_valid_distance_km",
                "optimality_gap_percent",
                "initial_expected_energy",
                "final_expected_energy",
                "exact_p_valid",
                "exact_p_optimal",
            )
        }
        | (
            {
                "circuit_executions": r["counters"]["circuit_executions_charged"],
                "objective_evaluations": r["counters"]["objective_evaluations"],
                "gradient_evaluations": r["counters"]["gradient_evaluations"],
                "iterations": r["counters"]["optimizer_iterations"],
                "execution_time_s": r["timing"]["execution_time_s"],
            }
            if r["status"] == "completed"
            else {}
        )
        for r in records
    ]
    summary = {
        "schema": SCHEMA,
        "benchmark_directory": benchmark_id(config),
        "config_fingerprint": config["config_fingerprint"],
        "planned_runs": len(records),
        "completed_runs": sum(r["status"] == "completed" for r in records),
        "failed_runs": sum(r["status"] == "failed" for r in records),
        "missing_runs": [
            r["run_id"] for r in records if r["status"] not in ("completed", "failed")
        ],
        "reference_optimum_km": config["problem"]["brute_force_optimal_distance_km"],
        "penalty_weight": config["penalty"]["penalty_weight"],
        "budget": BUDGET,
        "shots": SHOTS,
        "std_convention": "sample standard deviation over seeds (ddof = 1)",
        "by_optimizer_simulator_depth": groups,
        "by_optimizer_and_depth": by_optimizer,
        "by_simulator_and_depth": by_simulator,
        "by_depth_per_optimizer": by_depth,
        "simulator_pairs": paired,
        "runs": per_run,
    }
    layout = Layout.of(directory)
    atomic_write_json(layout.data / "summary.json", summary)

    fields = (
        ["optimizer", "simulator", "p"]
        + [
            k
            for k in groups[0]
            if k not in ("optimizer", "simulator", "p", "terminations")
        ]
        + ["terminations"]
    )
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for g in groups:
        writer.writerow({**g, "terminations": json.dumps(g["terminations"])})
    atomic_write_text(layout.data / "summary.csv", buffer.getvalue())

    atomic_write_text(
        layout.data / "optimizer_comparison.md", optimizer_markdown(config, summary)
    )
    atomic_write_text(
        layout.data / "simulator_comparison.md", simulator_markdown(config, summary)
    )
    from atsp.experiments.benchmark_charts import (
        write_charts,
    )  # matplotlib: lazy import

    write_charts(layout.charts, config, records)
    return summary


def _n(value, digits=3) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return str(value)
    return f"{value:.{digits}f}"


def _header(config: dict, summary: dict) -> list[str]:
    return [
        (
            f"Benchmark `{summary['benchmark_directory']}` - {summary['completed_runs']} of "
            f"{summary['planned_runs']} runs completed, {summary['failed_runs']} failed. "
            f"Penalty weight {summary['penalty_weight']:.6f}, budget {BUDGET} circuit executions "
            f"per run, {SHOTS} shots, random initialization shared per (seed, p), seeds "
            f"{list(SEEDS)}. Brute Force optimum "
            f"{config['problem']['brute_force_optimal_route']} = "
            f"{summary['reference_optimum_km']:.3f} km."
        ),
        "",
        (
            "Valid-solution rate = valid samples / all samples x 100. Gap = (best valid distance "
            "- optimum) / optimum x 100, only for runs with at least one valid sample. Std is "
            "the sample standard deviation over seeds. Three seeds are an initial benchmark, "
            "not statistical proof. A lower penalized energy is not a shorter route."
        ),
        "",
    ]


GROUP_HEADER = (
    "| {key} | runs w/ valid | valid % mean (std) | min valid % | best km | mean best km "
    "| mean valid km | median valid km | gap % mean | optimum found | E final mean (std) "
    "| exact P(valid) % | obj. evals | grad. evals | circuit exec. | iterations "
    "| converged | time s |"
)
GROUP_RULE = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"


def _group_row(label: str, g: dict) -> str:
    return (
        f"| {label} | {g['runs_with_valid_samples']}/{g['completed']} "
        f"| {_n(g['mean_valid_rate_percent'])} ({_n(g['std_valid_rate_percent'])}) "
        f"| {_n(g['min_valid_rate_percent'])} | {_n(g['best_valid_distance_km'])} "
        f"| {_n(g['mean_best_valid_distance_km'])} | {_n(g['mean_valid_distance_km'])} "
        f"| {_n(g['median_valid_distance_km'])} | {_n(g['mean_optimality_gap_percent'], 2)} "
        f"| {g['runs_finding_optimum']}/{g['completed']} "
        f"| {_n(g['mean_final_energy'], 1)} ({_n(g['std_final_energy'], 1)}) "
        f"| {_n(g['mean_exact_p_valid_percent'])} | {_n(g['mean_objective_evaluations'], 1)} "
        f"| {_n(g['mean_gradient_evaluations'], 1)} | {_n(g['mean_circuit_executions'], 1)} "
        f"| {_n(g['mean_iterations'], 1)} | {_n(g['convergence_rate'], 2)} "
        f"| {_n(g['mean_execution_time_s'], 1)} |"
    )


def _run_table(runs: list[dict]) -> list[str]:
    lines = [
        (
            "| run | optimizer | simulator | p | seed | status | termination | valid % | valid n "
            "| best km | route | median km | gap % | E init | E final | exec | time s |"
        ),
        "|---|---|---|---:|---:|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in runs:
        lines.append(
            f"| {r['run_id']} | {r['optimizer']} | {r['simulator']} | {r['p']} | {r['seed']} "
            f"| {r['status']} | {r.get('termination') or '—'} "
            f"| {_n(r.get('valid_solution_rate_percent'))} | {r.get('valid_measurements', '—')} "
            f"| {_n(r.get('best_valid_distance_km'))} | {r.get('best_route') or '—'} "
            f"| {_n(r.get('median_valid_distance_km'))} | {_n(r.get('optimality_gap_percent'), 2)} "
            f"| {_n(r.get('initial_expected_energy'), 1)} | {_n(r.get('final_expected_energy'), 1)} "
            f"| {r.get('circuit_executions', '—')} | {_n(r.get('execution_time_s'), 1)} |"
        )
    return lines


def optimizer_markdown(config: dict, summary: dict) -> str:
    lines = [
        "# QAOA optimizer comparison (COBYLA, SPSA, Adam)",
        "",
        *_header(config, summary),
    ]
    lines += [
        (
            "Adam uses the finite-difference gradient (see experiment_config.json, "
            "budget.adam_gradient_adjustment). SPSA spends 1 + 10 executions on its baseline and "
            "learning-rate calibration, then 2 per step."
        ),
        "",
    ]
    for p in DEPTHS:
        lines += [
            f"## p = {p}: optimizers (both simulators pooled, 6 runs each)",
            "",
            GROUP_HEADER.format(key="optimizer"),
            GROUP_RULE,
        ]
        lines += [
            _group_row(g["optimizer"], g)
            for g in summary["by_optimizer_and_depth"]
            if g["p"] == p
        ]
        lines += [""]
    lines += [
        "## Optimizer x simulator x depth (3 seeds each)",
        "",
        GROUP_HEADER.format(key="optimizer / simulator / p"),
        GROUP_RULE,
    ]
    lines += [
        _group_row(f"{g['optimizer']} / {g['simulator']} / {g['p']}", g)
        for g in summary["by_optimizer_simulator_depth"]
    ]
    lines += [
        "",
        "## p = 1 versus p = 2 per optimizer",
        "",
        GROUP_HEADER.format(key="optimizer / p"),
        GROUP_RULE,
    ]
    lines += [
        _group_row(f"{g['optimizer']} / p={g['p']}", g)
        for g in summary["by_depth_per_optimizer"]
    ]
    lines += ["", "## All runs", "", *_run_table(summary["runs"]), ""]
    return "\n".join(lines)


def simulator_markdown(config: dict, summary: dict) -> str:
    lines = ["# Simulator comparison (Aer vs Reference)", "", *_header(config, summary)]
    lines += [
        "Semantics: " + config["simulators"]["comparability"],
        "",
        (
            f"- Aer: {config['simulators'][AER]['estimator']} / {config['simulators'][AER]['sampler']}, "
            f"method {config['simulators'][AER]['backend_method']}."
        ),
        (
            f"- Reference: {config['simulators'][REFERENCE]['estimator']} / "
            f"{config['simulators'][REFERENCE]['sampler']}."
        ),
        "",
    ]
    for p in DEPTHS:
        lines += [
            f"## p = {p}: simulators (all optimizers pooled, 9 runs each)",
            "",
            GROUP_HEADER.format(key="simulator"),
            GROUP_RULE,
        ]
        lines += [
            _group_row(g["simulator"], g)
            for g in summary["by_simulator_and_depth"]
            if g["p"] == p
        ]
        lines += [""]
    lines += [
        "## Paired runs (same optimizer, p, seed and start; only the simulator differs)",
        "",
        (
            "| optimizer | p | seed | E Aer | E Reference | abs dE | max abs d(angle) | same exec. "
            "| valid % Aer | valid % Ref | exact P(valid) Aer % | exact P(valid) Ref % | best km Aer "
            "| best km Ref | time Aer s | time Ref s |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary["simulator_pairs"]:
        lines.append(
            f"| {r['optimizer']} | {r['p']} | {r['seed']} | {_n(r['aer_energy'], 4)} "
            f"| {_n(r['reference_energy'], 4)} | {r['abs_energy_difference']:.2e} "
            f"| {r['max_abs_angle_difference']:.2e} | {r['same_circuit_executions']} "
            f"| {_n(r['aer_valid_rate_percent'])} | {_n(r['reference_valid_rate_percent'])} "
            f"| {_n(100 * r['aer_exact_p_valid'])} | {_n(100 * r['reference_exact_p_valid'])} "
            f"| {_n(r['aer_best_km'])} | {_n(r['reference_best_km'])} "
            f"| {_n(r['aer_time_s'], 1)} | {_n(r['reference_time_s'], 1)} |"
        )
    pairs = summary["simulator_pairs"]
    if pairs:
        ratio = [
            r["reference_time_s"] / r["aer_time_s"] for r in pairs if r["aer_time_s"]
        ]
        lines += [
            "",
            (
                f"Largest final-energy difference between simulators: "
                f"{max(r['abs_energy_difference'] for r in pairs):.3e}. "
                f"Reference / Aer wall-clock ratio: median {np.median(ratio):.1f}x "
                f"(min {min(ratio):.1f}x, max {max(ratio):.1f}x)."
            ),
        ]
    lines += [""]
    return "\n".join(lines)


# ------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--resume",
        nargs="?",
        const="latest",
        metavar="DIR",
        help="continue the latest (or the given) benchmark directory",
    )
    mode.add_argument(
        "--analyze", metavar="DIR", help="only (re)write the analysis files"
    )
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args(argv)

    if args.analyze:
        directory = Path(args.analyze)
    elif args.resume:
        directory = (
            latest_benchmark(args.output_root)
            if args.resume == "latest"
            else Path(args.resume)
        )
        print(f"Resuming {directory}", flush=True)
    else:
        directory = create_benchmark(args.output_root)
        print(f"Created {directory}", flush=True)

    if not args.analyze:
        tally = execute(directory)
        print(json.dumps(tally), flush=True)
    summary = analyze(directory)
    print(
        f"Analysis written to {directory}: {summary['completed_runs']}/{summary['planned_runs']} "
        f"completed, {summary['failed_runs']} failed.",
        flush=True,
    )


if __name__ == "__main__":
    main()
