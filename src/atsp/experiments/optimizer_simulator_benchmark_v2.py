"""QAOA optimizer x simulator benchmark, version 2 (Phase 6.2).

Nothing in this module runs on import; you start every step yourself (docs/qaoa_benchmark_v2.md):

    python -m atsp.experiments.optimizer_simulator_benchmark_v2 instances status
    python -m atsp.experiments.optimizer_simulator_benchmark_v2 create
    python -m atsp.experiments.optimizer_simulator_benchmark_v2 run DIR --stage A|B|D|all
    python -m atsp.experiments.optimizer_simulator_benchmark_v2 checkpoint-check DIR
    python -m atsp.experiments.optimizer_simulator_benchmark_v2 status DIR
    python -m atsp.experiments.optimizer_simulator_benchmark_v2 analyze DIR

DIR may be `latest` (the most recently created benchmark_* directory). The pilot has already
been run and cannot be re-run from this CLI; its directory pilot_* is kept for reference
(`pilot-summary` prints its stored check, read-only) and is never part of a benchmark
directory, its plan or its analysis.

Design (final Phase 6.2 revision; frozen in experiment_config.json before the first run). One
instance only: I1, the Phnom Penh OSRM matrix (data/phnom_penh_matrix.csv). The conclusions
apply to this five-location instance; they do not establish generalization to other road
networks.

    Stage A  simulator equivalence, no optimization: Aer vs Reference estimator values at 20
             parameter points per p; sampled counts vs the exact distribution (Monte Carlo
             calibrated tests, see sampler_consistency); timing of single
             / batched estimator calls and of the sampler; peak memory in a fresh process per
             simulator.
    Stage B  the main comparison: I1 x {COBYLA, SPSA, ADAM} x {Aer, Reference} x p in {1, 2}
             x seeds 0-9 = 120 runs (60 Aer, 60 Reference).
    Stage D  Adam gradient equivalence: I1 x Aer x p in {1, 2} x seeds 0-1 x {exact
             parameter shift, finite differences}, 20 Adam steps each = 8 runs (a check, not
             part of the 120).

Every Stage B run: budget 1,000 circuit executions (ObjectiveEvaluator; objective evaluations,
including gradient probes, plus parameter-shift circuits), 8,192 shots, 1 restart, default
optimizer settings, Adam with the central finite-difference gradient (h = 1e-4; validated at
creation), SPSA with evaluate_iterates (each new iterate measured once, charged: 1 + 10
calibration + 3 per step). Not charged to the budget, and recorded separately: the
final-energy verification (energy_source = "verified"), the two final samplings and the
exact statevector analysis.

Which point is compared (record["exact"], record["sampled"]):
    best_candidate  PRIMARY. The actually evaluated candidate point with the lowest measured
                    energy within the budget (see candidate_points): COBYLA every evaluated
                    point; Adam its start and every iterate (never the finite-difference
                    probes); SPSA its start and every iterate theta_k (never the probe or
                    calibration pairs). Its parameters, measured energy, exact distribution,
                    final 8,192-shot sampling and decoded route all refer to this one point.
    returned        secondary: the optimizer's native answer (COBYLA's x, the last SPSA / Adam
                    iterate): exact distribution and a second sampling (sampled_returned).
    best_evaluated  for transparency only: the lowest energy among ALL evaluated points,
                    gradient probes included.
The same best-candidate rule gives the checkpoints (100, 250, 500, 1,000 executions); the
checkpoint-check command verifies on I1 that the first evaluations do not depend on the budget.

Matched comparisons: for a given (p, seed) every optimizer and simulator starts from the same
angles, random_initial_point(circuit, default_rng(seed)) (the draw depends only on the
parameter layout, so seeds 0-2 reproduce the v1 starts). SPSA's stream is SeedSequence([seed, 1])
and the sampler seed is SeedSequence([seed, 2]); both are recorded per run.

Results: results/qaoa_benchmark_v2/benchmark_YYYYMMDD_HHMMSS/. Records are written atomically and
sealed with a SHA-256; resuming verifies that the current code, data and library versions still
reproduce the frozen configuration. Nothing from the archived v1 benchmark or from the pilot is
read or reused.

Time is wall-clock time on the computer that runs the benchmark (a simulator), never quantum
hardware time.
"""

import argparse
import contextlib
import csv
import io
import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from qiskit.quantum_info import Statevector

from atsp.core import RESULTS_DIR, format_route, load_matrix
from atsp.experiments import benchmark_instances as registry
from atsp.experiments.optimizer_simulator_benchmark import (
    _jsonable,
    _pid_alive,
    atomic_write_json,
    atomic_write_text,
    canonical,
    dependency_versions,
    environment_info,
    read_json,
    sha256_bytes,
    sha256_file,
    write_new_json,
)
from atsp.qaoa.circuit import (
    build_qaoa_circuit,
    join_params,
    measured_circuit,
    qaoa_resource_report,
    split_params,
)
from atsp.qaoa.exact_distribution import exact_distribution, from_probabilities
from atsp.qaoa.gradients import FINITE_DIFFERENCE, PARAMETER_SHIFT, gate_parameter_map
from atsp.qaoa.optimizer import (
    BETA_RANGE,
    GAMMA_RANGE,
    RANDOM_INIT,
    optimize,
    random_initial_point,
)
from atsp.qaoa.optimizers import (
    CALIBRATION,
    CANDIDATE,
    CONVERGED,
    MAX_EVALUATIONS,
    PROBE,
    AdamConfig,
    CobylaConfig,
    ObjectiveEvaluator,
    SpsaConfig,
)
from atsp.qaoa.primitives import AER, REFERENCE, make_estimator, make_sampler
from atsp.qaoa.qiskit_operator import build_cost_hamiltonian_model, identity_offset
from atsp.qaoa.solver import compute_metrics, decode_counts, run_qaoa, sample_counts

MODULE = "atsp.experiments.optimizer_simulator_benchmark_v2"
SCHEMA = "atsp.qaoa.optimizer_simulator_benchmark/2"
OUTPUT_ROOT = RESULTS_DIR / "qaoa_benchmark_v2"
BENCHMARK_PREFIX = "benchmark_"
PILOT_PREFIX = "pilot_"
BENCHMARK, PILOT = "benchmark", "pilot"
CONFIG_FILE = "experiment_config.json"

# ------------------------------------------------------------------ design

OPTIMIZERS = ("COBYLA", "SPSA", "ADAM")
SIMULATORS = (AER, REFERENCE)
DEPTHS = (1, 2)  # p = 2 primary, p = 1 comparison; no p = 3
BUDGET = 1_000  # circuit executions per run (Stage B and the pilot)
SHOTS = 8_192
RESTARTS = 1
CHECKPOINTS = (100, 250, 500, 1_000)  # budget checkpoints read from each run's history
PRIMARY_SEEDS = tuple(range(10))
SHOT_BUDGETS = (
    1_024,
    4_096,
    8_192,
)  # S of the exact S-shot numbers (1,024 = app default)
LARGE = 100_000  # SPSA / Adam iteration cap: the execution budget stops them first
FD_STEP = 1e-4
FD_CHECK_TOLERANCE = 1e-4  # relative error of the FD gradient accepted at creation
ADAM_EQUIVALENCE_STEPS = 20
ADAM_EQUIVALENCE_SEEDS = (0, 1)
PILOT_SEED = 1_000  # never used by the benchmark itself
PILOT_SHORT_BUDGET = 100  # COBYLA path-independence check (pilot)
ORDER_SEED = 20_261_203  # seeded shuffle of the run order within each stage

STAGE_A_EXTRA_POINTS = 10  # plus the 10 seeds' starts = 20 points per p
STAGE_A_EXTRA_SEED_BASE = 10_000
STAGE_A_SAMPLER_POINTS = 2
STAGE_A_TIMING_REPEATS = 5
STAGE_A_BATCH = 100
ESTIMATOR_RTOL = 1e-8  # |dE| <= RTOL * max(1, |E|)
SAMPLER_TEST_ALPHA = 1e-3
# Monte Carlo replicates per sampler test: the smallest attainable p is 1 / (M + 1) = 1e-4,
# an order of magnitude below alpha, so a pass / fail at alpha is resolvable.
SAMPLER_MC_REPLICATES = 9_999
SAMPLER_MC_SEED = 20_261_204

# The selection rule, frozen in the configuration BEFORE any run (final Phase 6.2 revision).
SELECTION_PROTOCOL = {
    "instance": "I1 (Phnom Penh OSRM matrix) only; no generalization claim",
    "primary_set": "Stage B, Aer, p = 2, seeds 0-9: 10 paired blocks (seeds) per optimizer",
    "primary_depth": 2,
    "primary_simulator": AER,
    "evaluation_point": "best_candidate (native returned point reported as secondary)",
    "primary_metric": "log10 enrichment of exact P(optimal) over the uniform-random baseline",
    "eligibility": "no failed run and no non-finite energy; P_1024(any valid tour) >= 0.99 "
    "in at least 90 % of the runs",
    "eligibility_shots": 1_024,
    "eligibility_p_any_valid": 0.99,
    "eligibility_fraction": 0.90,
    "tests": "Friedman across the eligible optimizers; pairwise two-sided Wilcoxon "
    "signed-rank tests (every pair), Holm-corrected; median paired differences with "
    "seeded bootstrap 95 % confidence intervals",
    "alpha": 0.05,
    "multiple_comparisons": "Holm",
    "equivalence_ratio": 1.10,
    "bootstrap_resamples": 10_000,
    "bootstrap_seed": ORDER_SEED,
    "log_floor": 1e-300,
    "decision": "An optimizer is SELECTED only if it beats every other eligible optimizer "
    "with Holm-adjusted p < alpha AND a median paired advantage larger than the equivalence "
    "margin, first on the primary metric, otherwise (among the optimizers not significantly "
    "worse than the best one) on exact P(valid) enrichment, then on E[d | valid] / optimum "
    "(margin 0.01). Otherwise NO winner is declared: the report states that the evidence "
    "does not distinguish them and lists the descriptive secondary metrics.",
    "secondary_statistical": ["exact P(valid) enrichment", "E[d | valid] / optimum"],
    "distance_ratio_margin": 0.01,
    "secondary_descriptive": [
        "consistency across seeds (wins per seed)",
        "worst seed and interquartile range of P(optimal)",
        "circuit executions used",
        "best-so-far P(optimal) at the checkpoints",
        "run time",
    ],
    "supporting": ["p = 1", "Reference simulator (p = 2)", "sampled route quality"],
    "simulator_estimator_rtol": ESTIMATOR_RTOL,
    "simulator_sampler_alpha": SAMPLER_TEST_ALPHA,
    "simulator_decision": "Stage A equivalence must pass; then the faster simulator by the "
    "median paired Reference/Aer run-time ratio over Stage B if its bootstrap 95 % interval "
    "excludes 1; otherwise lower peak memory (by > 10 %); otherwise Reference (fewer "
    "dependencies)",
}

STAGE_DESCRIPTIONS = {
    "A": "simulator equivalence (no optimization), I1, p = 1 and 2",
    "B": "main comparison: I1, 3 optimizers x 2 simulators x p = 1, 2 x seeds 0-9 = 120 runs",
    "D": "Adam gradient equivalence: parameter shift vs finite differences, 20 steps, I1, Aer",
    "P": "pilot: I1, Aer, seed 1000 (separate directory, already run, never used for selection)",
}


# ------------------------------------------------------------------ seeds


def spsa_seed(seed: int) -> int:
    """SPSA's perturbation stream (same derivation as v1)."""
    return int(np.random.SeedSequence([seed, 1]).generate_state(1)[0])


def sampler_seed(seed: int) -> int:
    """The measurement sampler's seed, its own stream."""
    return int(np.random.SeedSequence([seed, 2]).generate_state(1)[0])


def start_vector(circuit, seed: int) -> dict[str, list[float]]:
    """The shared start for (seed, p): what optimize(seed=seed) would draw for restart 0."""
    point = random_initial_point(circuit, np.random.default_rng(seed))
    betas, gammas = split_params(circuit, point)
    return {"betas": [float(b) for b in betas], "gammas": [float(g) for g in gammas]}


def optimizer_config(spec: dict):
    """The optimizer settings of one planned run."""
    name, seed = spec["optimizer"], spec["seed"]
    if name == "COBYLA":
        return CobylaConfig()
    if name == "SPSA":
        return SpsaConfig(maxiter=LARGE, seed=spsa_seed(seed), evaluate_iterates=True)
    if name == "ADAM":
        return AdamConfig(
            maxiter=spec.get("adam_steps") or LARGE,
            gradient=spec.get("gradient") or FINITE_DIFFERENCE,
            finite_difference_step=FD_STEP,
        )
    raise ValueError(f"Optimizer {name!r} is not part of this benchmark.")


# ------------------------------------------------------------------ layout


@dataclass(frozen=True)
class Layout:
    """Where every file of one v2 benchmark (or pilot) directory lives."""

    root: Path

    @property
    def config_dir(self) -> Path:
        return self.root / "config"

    @property
    def config_file(self) -> Path:
        return self.config_dir / CONFIG_FILE

    @property
    def instances(self) -> Path:
        return self.config_dir / "instances"

    @property
    def runs(self) -> Path:
        return self.root / "runs"

    @property
    def raw_counts(self) -> Path:
        return self.root / "raw_counts"

    @property
    def stage_a(self) -> Path:
        return self.root / "stage_a"

    @property
    def stage_a_file(self) -> Path:
        return self.stage_a / "simulator_equivalence.json"

    @property
    def analysis(self) -> Path:
        return self.root / "analysis"

    @property
    def figures(self) -> Path:
        return self.analysis / "figures"

    @property
    def manifest(self) -> Path:
        return self.root / "run_manifest.csv"

    @property
    def lock(self) -> Path:
        return self.root / "benchmark.lock"

    @property
    def checkpoint_check_file(self) -> Path:
        return self.root / "checkpoint_check.json"

    def run_file(self, run_id: str) -> Path:
        return self.runs / f"{run_id}.json"

    def counts_file(self, run_id: str) -> Path:
        return self.raw_counts / f"{run_id}.json"


@contextlib.contextmanager
def benchmark_lock(directory: Path):
    """Refuse a second runner on the same directory (runs must be sequential)."""
    lock = Layout(Path(directory)).lock
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        pid = lock.read_text(encoding="utf-8").strip()
        if pid.isdigit() and _pid_alive(int(pid)):
            raise RuntimeError(
                f"Another benchmark process (PID {pid}) holds {lock}; runs are sequential."
            ) from None
        lock.unlink()
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    try:
        yield
    finally:
        with contextlib.suppress(FileNotFoundError):
            lock.unlink()


def fingerprint(config: dict[str, Any]) -> str:
    return sha256_bytes(canonical(_jsonable(config)).encode())


def seal(record: dict) -> dict:
    record = _jsonable({k: v for k, v in record.items() if k != "record_sha256"})
    record["record_sha256"] = sha256_bytes(canonical(record).encode())
    return record


def is_sealed(record: dict) -> bool:
    body = {k: v for k, v in record.items() if k != "record_sha256"}
    return record.get("record_sha256") == sha256_bytes(canonical(body).encode())


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def process_memory() -> dict[str, Any]:
    """Resident memory of THIS process: current and peak since the process started."""
    rss = peak = None
    source = None
    try:
        import psutil

        info = psutil.Process().memory_info()
        rss = int(info.rss)
        peak = getattr(info, "peak_wset", None)  # Windows
        source = "psutil"
    except ImportError:
        pass
    if peak is None:
        try:
            import resource

            usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            peak = int(usage if sys.platform == "darwin" else usage * 1024)
            source = (source + "+resource") if source else "resource"
        except ImportError:
            pass
    return {
        "rss_bytes": rss,
        "peak_rss_bytes": None if peak is None else int(peak),
        "scope": "whole process since it started (not this run alone)",
        "source": source,
    }


# ------------------------------------------------------------------ plan


def _run_id(stage, instance, label, simulator, p, seed) -> str:
    return f"{stage}_{instance}_{label}_{simulator}_p{p}_s{seed:02d}"


def _spec(stage, instance, optimizer, simulator, p, seed, budget, **extra) -> dict:
    label = extra.pop("label", optimizer)
    return {
        "run_id": _run_id(stage, instance, label, simulator, p, seed),
        "stage": stage,
        "instance": instance,
        "optimizer": optimizer,
        "variant": label,
        "simulator": simulator,
        "p": p,
        "seed": seed,
        "budget": budget,
        "sampler_seed": sampler_seed(seed),
        "checkpoints": [c for c in CHECKPOINTS if c <= budget]
        if extra.get("gradient") != PARAMETER_SHIFT
        else [],
        "gradient": extra.get("gradient"),
        "adam_steps": extra.get("adam_steps"),
    }


def _shuffled(stage_index: int, specs: list[dict]) -> list[dict]:
    rng = np.random.default_rng(np.random.SeedSequence([ORDER_SEED, stage_index]))
    return [specs[k] for k in rng.permutation(len(specs))]


def benchmark_plan(stage_d_budgets: dict) -> list[dict]:
    """Stage B (120 runs) and Stage D (8 runs), each in its own seeded shuffled order."""
    primary = registry.PRIMARY_INSTANCE
    adam_fd = {"gradient": FINITE_DIFFERENCE}
    stage_b = [
        _spec("B", primary, o, s, p, seed, BUDGET, **(adam_fd if o == "ADAM" else {}))
        for p in DEPTHS
        for seed in PRIMARY_SEEDS
        for o in OPTIMIZERS
        for s in SIMULATORS
    ]
    stage_d = [
        _spec(
            "D",
            primary,
            "ADAM",
            AER,
            p,
            seed,
            stage_d_budgets[f"p{p}"][gradient],
            gradient=gradient,
            adam_steps=ADAM_EQUIVALENCE_STEPS,
            label="ADAM-PS" if gradient == PARAMETER_SHIFT else "ADAM-FD",
        )
        for p in DEPTHS
        for seed in ADAM_EQUIVALENCE_SEEDS
        for gradient in (PARAMETER_SHIFT, FINITE_DIFFERENCE)
    ]
    return _shuffled(1, stage_b) + _shuffled(2, stage_d)


def pilot_plan() -> list[dict]:
    primary = registry.PRIMARY_INSTANCE
    adam_fd = {"gradient": FINITE_DIFFERENCE}
    specs = [
        _spec(
            "P",
            primary,
            o,
            AER,
            p,
            PILOT_SEED,
            BUDGET,
            **(adam_fd if o == "ADAM" else {}),
        )
        for p in DEPTHS
        for o in OPTIMIZERS
    ]
    specs += [
        _spec(
            "P",
            primary,
            "COBYLA",
            AER,
            p,
            PILOT_SEED,
            PILOT_SHORT_BUDGET,
            label=f"COBYLA-B{PILOT_SHORT_BUDGET}",
        )
        for p in DEPTHS
    ]
    return specs


# ------------------------------------------------------------ configuration


def _problem(matrix: np.ndarray, weight: float, p: int):
    hamiltonian = build_cost_hamiltonian_model(matrix, weight)
    circuit, scale = build_qaoa_circuit(hamiltonian, p)
    return hamiltonian, circuit, scale


def stage_a_points(p_values=DEPTHS) -> dict[str, list[str]]:
    """Start keys used as Stage A parameter points, per depth."""
    seeds = list(PRIMARY_SEEDS) + [
        STAGE_A_EXTRA_SEED_BASE + k for k in range(STAGE_A_EXTRA_POINTS)
    ]
    return {str(p): [f"seed{s}_p{p}" for s in seeds] for p in p_values}


def build_configuration(kind: str = BENCHMARK, instances=None) -> dict[str, Any]:
    """Everything that defines the experiment. Deterministic: same code + data -> same dict.
    instances defaults to registry.INSTANCES (I1 only), read at call time."""
    if kind not in (BENCHMARK, PILOT):
        raise ValueError(f"kind must be {BENCHMARK!r} or {PILOT!r}.")
    instances = registry.INSTANCES if instances is None else instances
    if [spec.id for spec in instances] != [registry.PRIMARY_INSTANCE]:
        raise ValueError(
            f"The benchmark uses {registry.PRIMARY_INSTANCE} only; got "
            f"{[spec.id for spec in instances]}."
        )
    specs = list(instances)
    described: dict[str, Any] = {}
    reference_names: dict[int, list[str]] = {}
    for spec in specs:
        matrix = registry.check_instance(spec)
        info = registry.describe_instance(spec, matrix)
        weight = info["penalty"]["penalty_weight"]
        per_depth = {}
        for p in DEPTHS:
            hamiltonian, circuit, scale = _problem(matrix, weight, p)
            names = [param.name for param in circuit.parameters]
            if reference_names.setdefault(p, names) != names:
                raise RuntimeError(f"{spec.id}: parameter layout differs at p = {p}.")
            per_depth[f"p{p}"] = {
                "circuit_scale": scale,
                "num_parameters": circuit.num_parameters,
                "parameter_names": names,
                "parameter_shift_gates": gate_parameter_map(circuit).num_gates,
                "pauli_terms": len(hamiltonian.operator),
                "uniform_superposition_energy": identity_offset(hamiltonian.operator),
                "resources": qaoa_resource_report(hamiltonian, p),
            }
        info["depths"] = per_depth
        described[spec.id] = info

    primary = registry.PRIMARY_INSTANCE
    primary_spec = registry.instance_by_id(primary, instances)
    primary_matrix = registry.check_instance(primary_spec)
    weight = described[primary]["penalty"]["penalty_weight"]
    seeds = sorted(
        set(PRIMARY_SEEDS)
        | {PILOT_SEED}
        | {STAGE_A_EXTRA_SEED_BASE + k for k in range(STAGE_A_EXTRA_POINTS)}
    )
    starts = {}
    for p in DEPTHS:
        _, circuit, _ = _problem(primary_matrix, weight, p)
        for seed in seeds:
            starts[f"seed{seed}_p{p}"] = {
                "seed": seed,
                "p": p,
                **start_vector(circuit, seed),
            }

    stage_d_budgets = {}
    for p in DEPTHS:
        depth = described[primary]["depths"][f"p{p}"]
        gates, params = depth["parameter_shift_gates"], depth["num_parameters"]
        stage_d_budgets[f"p{p}"] = {
            PARAMETER_SHIFT: 1 + ADAM_EQUIVALENCE_STEPS * (2 * gates + 1),
            FINITE_DIFFERENCE: 1 + ADAM_EQUIVALENCE_STEPS * (2 * params + 1),
        }

    plan = pilot_plan() if kind == PILOT else benchmark_plan(stage_d_budgets)
    return {
        "schema": SCHEMA,
        "kind": kind,
        "instances": described,
        "instance_order": list(described),
        "design": {
            "optimizers": list(OPTIMIZERS),
            "simulators": list(SIMULATORS),
            "depths": list(DEPTHS),
            "primary_instance": primary,
            "seeds": list(PRIMARY_SEEDS),
            "restarts": RESTARTS,
            "initialization": RANDOM_INIT,
            "stages": STAGE_DESCRIPTIONS,
            "runs_per_stage": {
                stage: sum(r["stage"] == stage for r in plan) for stage in "BDP"
            },
            "scope": "one instance (I1, Phnom Penh OSRM matrix); results do not establish "
            "generalization to other road networks",
            "execution": "sequential, one process, one run at a time; seeded shuffled "
            "order within each stage; one warm-up call per simulator before the first run",
        },
        "budget": {
            "circuit_executions_per_run": BUDGET,
            "checkpoints": list(CHECKPOINTS),
            "unit": "one exact expectation value of one circuit at one parameter point: "
            "objective evaluations (incl. SPSA and finite-difference points) plus "
            "parameter-shift circuits; enforced by atsp.qaoa.optimizers.ObjectiveEvaluator",
            "not_charged": [
                (
                    "final-energy verification when the optimizer never evaluated its own "
                    "answer (energy_source = 'verified'; at most 1 per run)"
                ),
                "final sampling (1 sampler call, shots = SHOTS)",
                "exact statevector analysis (simulation only)",
            ],
            "cost_per_step": {
                "COBYLA": "1 per objective evaluation",
                "SPSA": "1 baseline + 10 calibration (learning_rate None) + 3 per step "
                "(2 probes + 1 evaluation of the new iterate); a step starts only if its "
                "3 executions fit: 329 steps, 998 executions at a budget of 1,000",
                "ADAM_finite_difference": "1 initial + (2P + 1) per step: 5 (p = 1), 9 (p = 2)",
                "ADAM_parameter_shift": "1 initial + (2G + 1) per step, G = "
                "instances[I1].depths[pX].parameter_shift_gates",
            },
            "stage_d_budgets": stage_d_budgets,
            "candidate_rule": {
                "COBYLA": "every evaluated point (all are candidates)",
                "ADAM": "the start and every iterate (role 'candidate'); the 2P "
                "finite-difference probes are excluded",
                "SPSA": "the start and every iterate theta_k, each measured at its actual "
                "parameter vector (SpsaConfig.evaluate_iterates, charged); the probe pairs "
                "theta_k +- c_k delta and the calibration pairs are excluded",
                "selection": "every candidate is an actually evaluated point; the one with "
                "the lowest measured energy (first on ties) is the best candidate; its "
                "parameters, its measured energy, its exact distribution and the final "
                "sampling all refer to that same point",
            },
            "checkpoint_rule": "checkpoint b = the best candidate among the points "
            "evaluated within the first b circuit executions of the run; candidates, "
            "gradient probes and calibration points all occupy executions (one each: "
            "COBYLA, SPSA and finite-difference Adam have no other charged circuits). "
            "Reading checkpoints from one 1,000-execution run assumes the first b "
            "evaluations do not depend on the budget: verified empirically for COBYLA by "
            "the pilot (first 100 evaluations, p = 1 and 2); for SPSA and Adam it follows "
            "from the code (fixed maxiter, budget-independent random stream, the budget "
            "only stops the run) and is checked on I1 by the `checkpoint-check` command "
            "(budgets 100 vs 250), which must pass before the checkpoints are interpreted",
        },
        "points_used": {
            "primary_comparison": "best_candidate",
            "exact_probabilities": "best_candidate (primary) and returned (secondary), "
            "each at its own parameter vector",
            "final_sampling": "best_candidate (primary, record['sampled']); a second "
            "sampling at the returned point is kept as secondary (record['sampled_returned'])",
            "route_decoding": "the counts of the best-candidate sampling",
        },
        "shots": SHOTS,
        "shot_budgets_for_exact_metrics": list(SHOT_BUDGETS),
        "restarts": RESTARTS,
        "optimizers": {
            "COBYLA": CobylaConfig().to_dict(),
            "SPSA": SpsaConfig(maxiter=LARGE, evaluate_iterates=True).to_dict()
            | {"seed": "per run: spsa_seed(seed)"},
            "ADAM": AdamConfig(
                maxiter=LARGE,
                gradient=FINITE_DIFFERENCE,
                finite_difference_step=FD_STEP,
            ).to_dict(),
            "ADAM_stage_d": {
                "steps": ADAM_EQUIVALENCE_STEPS,
                "gradients": [PARAMETER_SHIFT, FINITE_DIFFERENCE],
                "seeds": list(ADAM_EQUIVALENCE_SEEDS),
            },
            "note": "default settings, not tuned (pre-registered)",
        },
        "simulators": {
            AER: "qiskit_aer.primitives EstimatorV2 / SamplerV2, statevector method, "
            "precision 0 (exact expectation values)",
            REFERENCE: "qiskit.primitives StatevectorEstimator / StatevectorSampler "
            "(exact expectation values)",
        },
        "seeds": {
            "initial_parameters": "random_initial_point(circuit, default_rng(seed)); beta ~ "
            f"U{list(BETA_RANGE)}, normalized gamma ~ U[0, 2 pi]; shared by every "
            "optimizer, simulator and instance with the same (seed, p)",
            "spsa": "int(SeedSequence([seed, 1]).generate_state(1)[0])",
            "sampler": "int(SeedSequence([seed, 2]).generate_state(1)[0])",
            "run_order": f"SeedSequence([{ORDER_SEED}, stage index]).permutation",
            "gamma_range": list(GAMMA_RANGE),
        },
        "starts": starts,
        "stage_a": {
            "points": stage_a_points(),
            "sampler_points_per_case": STAGE_A_SAMPLER_POINTS,
            "timing_repeats": STAGE_A_TIMING_REPEATS,
            "batch_size": STAGE_A_BATCH,
            "estimator_rtol": ESTIMATOR_RTOL,
            "sampler_test": "three tests against the exact distribution, none relying on "
            "asymptotics with sparse expected counts: (1) total variation distance "
            "between the empirical and exact distributions over all 2^16 outcomes and "
            "(2) Pearson chi-square statistic on the 17 Hamming-weight classes (no bin "
            "merging), both Monte Carlo calibrated: p = (1 + #{T_sim >= T_obs}) / (M + 1) "
            "from M multinomial samples of the same size drawn from the exact "
            "distribution (seeded); (3) exact two-sided binomial test on the number of "
            "valid shots. A sampled outcome of exact probability 0 fails outright. Pass "
            "if every p >= alpha",
            "sampler_monte_carlo_replicates": SAMPLER_MC_REPLICATES,
            "sampler_alpha": SAMPLER_TEST_ALPHA,
            "memory": "peak resident memory of a fresh Python process per simulator "
            "(I1, p = 2: one batched estimator call and one sampler call)",
        },
        "selection_protocol": SELECTION_PROTOCOL,
        "dependency_versions": dependency_versions(),
        "runs": plan,
    }


def gradient_check(config: dict, matrices: dict[str, np.ndarray]) -> dict[str, Any]:
    """Adam's finite-difference gradient through the real evaluator vs an independent
    Statevector central difference (h = 1e-5), I1, seed-0 starts, both simulators."""
    instance = registry.PRIMARY_INSTANCE
    weight = config["instances"][instance]["penalty"]["penalty_weight"]
    checks = []
    for p in DEPTHS:
        hamiltonian, circuit, _ = _problem(matrices[instance], weight, p)
        start = config["starts"][f"seed0_p{p}"]
        x = join_params(circuit, start["betas"], start["gammas"])
        h = 1e-5

        def exact(point, circuit=circuit, op=hamiltonian.operator):
            return (
                Statevector(circuit.assign_parameters(point)).expectation_value(op).real
            )

        reference = np.array(
            [(exact(x + h * e) - exact(x - h * e)) / (2 * h) for e in np.eye(len(x))]
        )
        for simulator in SIMULATORS:
            evaluator = ObjectiveEvaluator(
                circuit, hamiltonian, make_estimator(simulator), 10_000
            )
            grad = evaluator.gradient(x, FINITE_DIFFERENCE, FD_STEP)
            error = float(np.abs(grad - reference).max())
            scale = float(max(1.0, np.abs(reference).max()))
            checks.append(
                {
                    "p": p,
                    "simulator": simulator,
                    "gradient": grad.tolist(),
                    "reference": reference.tolist(),
                    "relative_error": error / scale,
                    "passed": error / scale <= FD_CHECK_TOLERANCE,
                }
            )
    return {
        "reference": "qiskit.quantum_info.Statevector central difference, h = 1e-5",
        "tolerance": FD_CHECK_TOLERANCE,
        "checks": checks,
        "all_passed": all(c["passed"] for c in checks),
    }


# ------------------------------------------------------------------ create


def _new_directory(root: Path, prefix: str) -> tuple[Path, datetime]:
    created = datetime.now().astimezone().replace(microsecond=0)
    directory = Path(root) / f"{prefix}{created.strftime('%Y%m%d_%H%M%S')}"
    directory.mkdir(parents=True)  # raises if it exists: never reuse a directory
    return directory, created


def create(kind: str = BENCHMARK, root: Path = OUTPUT_ROOT) -> Path:
    """Freeze the configuration into a new directory. No run is executed."""
    config = build_configuration(kind)
    matrices = {
        i: load_matrix(_instance_path(config, i)) for i in config["instance_order"]
    }
    check = gradient_check(config, matrices)
    if not check["all_passed"]:
        raise RuntimeError(
            "Adam's finite-difference gradient failed validation; nothing was created. "
            + json.dumps(
                [
                    {k: c[k] for k in ("p", "simulator", "relative_error")}
                    for c in check["checks"]
                ]
            )
        )
    Path(root).mkdir(parents=True, exist_ok=True)
    directory, created = _new_directory(
        root, PILOT_PREFIX if kind == PILOT else BENCHMARK_PREFIX
    )
    layout = Layout(directory)
    layout.instances.mkdir(parents=True)
    config_fp = fingerprint(config)
    write_new_json(
        layout.config_file,
        {**config, "config_fingerprint": config_fp, "created_at": created.isoformat()},
    )
    write_new_json(layout.config_dir / "environment.json", environment_info())
    write_new_json(layout.config_dir / "gradient_check.json", check)
    for instance_id in config["instance_order"]:
        info = config["instances"][instance_id]
        shutil.copyfile(
            _instance_path(config, instance_id), layout.instances / f"{instance_id}.csv"
        )
        meta = registry.PROJECT_ROOT / info["meta_path"]
        if meta.exists():
            shutil.copyfile(meta, layout.instances / f"{instance_id}.meta.json")
    layout.runs.mkdir()
    layout.raw_counts.mkdir()
    write_manifest(directory)
    return directory


def _instance_path(config: dict, instance_id: str) -> Path:
    return registry.PROJECT_ROOT / config["instances"][instance_id]["matrix_path"]


def load_config(directory: Path) -> dict:
    return read_json(Layout(Path(directory)).config_file)


def verify_configuration(directory: Path) -> tuple[dict, str]:
    """The stored configuration, after checking that current code + data reproduce it."""
    layout = Layout(Path(directory))
    stored = read_json(layout.config_file)
    stored_fp = stored.get("config_fingerprint")
    body = {
        k: v for k, v in stored.items() if k not in ("config_fingerprint", "created_at")
    }
    if fingerprint(body) != stored_fp:
        raise RuntimeError(f"{layout.config_file} was modified after creation.")
    current = build_configuration(stored["kind"])
    if fingerprint(current) != stored_fp:
        diffs = [
            k
            for k in current
            if canonical(_jsonable(current[k])) != canonical(body.get(k))
        ]
        raise RuntimeError(
            "The current code / data / library versions no longer reproduce the frozen "
            f"configuration (differences in: {diffs}). Refusing to continue."
        )
    for instance_id in stored["instance_order"]:
        snapshot = layout.instances / f"{instance_id}.csv"
        if sha256_file(snapshot) != stored["instances"][instance_id]["sha256"]:
            raise RuntimeError(f"{snapshot} does not match the frozen instance hash.")
    return stored, stored_fp


def load_matrices(directory: Path, config: dict) -> dict[str, np.ndarray]:
    layout = Layout(Path(directory))
    return {
        i: load_matrix(layout.instances / f"{i}.csv") for i in config["instance_order"]
    }


# --------------------------------------------------------------------- run


def _best_index(history: np.ndarray, upto: int) -> int | None:
    """Lowest finite energy among the first `upto` evaluated points (probes included)."""
    window = history[:upto]
    finite = np.flatnonzero(np.isfinite(window))
    if finite.size == 0:
        return None
    return int(finite[np.argmin(window[finite])])


MEASURED = "measured"


def candidate_points(
    points: np.ndarray, values: np.ndarray, roles
) -> list[dict[str, Any]]:
    """The solution candidates of one run, in the order they were evaluated.

    A candidate is an evaluated point with role CANDIDATE: a parameter vector at which the
    optimizer's objective was actually measured (and charged). COBYLA: every point. Adam: the
    start and every iterate (never its finite-difference probes). SPSA: the start and every
    iterate theta_k (SpsaConfig.evaluate_iterates; never its probe or calibration pairs).

    Each entry: point, judged_energy (the measured energy at that same point), kind,
    sources (its index among the evaluated points) and paid_by (= index + 1: the number of
    evaluated points, hence circuit executions in Stage B, needed to know it).
    """
    points = np.asarray(points, dtype=float)
    values = np.asarray(values, dtype=float)
    roles = list(roles)
    if not (len(points) == len(values) == len(roles)):
        raise ValueError("points, values and roles must have the same length.")
    return [
        {
            "point": points[k],
            "judged_energy": float(values[k]),
            "kind": MEASURED,
            "sources": [k],
            "paid_by": k + 1,
        }
        for k, role in enumerate(roles)
        if role == CANDIDATE
    ]


def best_candidate(candidates: list[dict], upto: int | None = None) -> int | None:
    """Index (in `candidates`) of the lowest finite judged energy among the candidates paid
    for within the first `upto` evaluated points (all if None); the first one on ties."""
    best = None
    for index, candidate in enumerate(candidates):
        if upto is not None and candidate["paid_by"] > upto:
            continue
        energy = candidate["judged_energy"]
        if not np.isfinite(energy):
            continue
        if best is None or energy < candidates[best]["judged_energy"]:
            best = index
    return best


def _exact_energy(circuit, point, operator) -> float:
    """<H_C> of the exact statevector (simulation only, uncharged)."""
    state = Statevector(circuit.assign_parameters(point))
    return float(state.expectation_value(operator).real)


def _split(circuit, point) -> dict[str, list[float]]:
    betas, gammas = split_params(circuit, np.asarray(point, dtype=float))
    return {"betas": [float(b) for b in betas], "gammas": [float(g) for g in gammas]}


def _exact_short(dist) -> dict[str, Any]:
    return {
        "p_optimal": dist.p_optimal,
        "p_valid": dist.p_valid,
        "optimal_enrichment": dist.optimal_enrichment,
        "valid_enrichment": dist.valid_enrichment,
        "conditional_distance_ratio": dist.conditional_distance_ratio,
    }


def run_one(
    spec: dict, config: dict, matrices: dict[str, np.ndarray]
) -> tuple[dict, dict]:
    """Execute one planned run. Returns (record, raw counts)."""
    instance = config["instances"][spec["instance"]]
    matrix = matrices[spec["instance"]]
    p, seed = spec["p"], spec["seed"]
    start = config["starts"][f"seed{seed}_p{p}"]
    opt_config = optimizer_config(spec)
    optimum = instance["optimal_distance"]

    memory_before = process_memory()
    wall, cpu = time.perf_counter(), time.process_time()
    run = run_qaoa(
        matrix,
        penalty_weight=instance["penalty"]["penalty_weight"],
        reps=p,
        restarts=config["restarts"],
        shots=config["shots"],
        seed=spec["sampler_seed"],
        maxiter=spec["budget"],
        initial_betas=start["betas"],
        initial_gammas=start["gammas"],
        initialization=RANDOM_INIT,
        simulator=spec["simulator"],
        optimizer=opt_config,
    )
    qaoa_wall, qaoa_cpu = time.perf_counter() - wall, time.process_time() - cpu

    analysis_started = time.perf_counter()
    best = run.optimization.best_run
    history = np.asarray(run.optimization.best_history, dtype=float)
    points = np.asarray(best.evaluated_points, dtype=float)
    roles = list(best.evaluation_roles or ())
    operator = run.cost_op
    returned = exact_distribution(run.circuit, best.params, matrix)

    # Transparency only: the lowest energy among ALL evaluated points, probes included.
    best_k = _best_index(history, len(history))
    best_point = points[best_k] if best_k is not None else best.params
    best_evaluated = exact_distribution(run.circuit, best_point, matrix)

    # PRIMARY: the best solution candidate, an actually evaluated point with the lowest
    # measured energy within the budget.
    candidates = candidate_points(points, history, roles)
    chosen = best_candidate(candidates)
    if chosen is None:  # no finite candidate energy: fall back to the native answer
        candidate_point, candidate_info = best.params, None
    else:
        candidate_point, candidate_info = (
            candidates[chosen]["point"],
            candidates[chosen],
        )
    best_cand = exact_distribution(run.circuit, candidate_point, matrix)

    # Final sampling and route decoding at the SAME point as the primary exact metrics.
    # Same sampler seed as run_qaoa's own sampling (which stays, at the returned point, as
    # the secondary result). Not charged to the budget.
    sample_started = time.perf_counter()
    candidate_counts = sample_counts(
        run.circuit,
        candidate_point,
        config["shots"],
        seed=spec["sampler_seed"],
        simulator=spec["simulator"],
    )
    candidate_sample_s = time.perf_counter() - sample_started
    candidate_scores = compute_metrics(decode_counts(candidate_counts, matrix), matrix)

    cache: dict[int, Any] = {}
    checkpoints = []
    for budget in spec["checkpoints"]:
        c = best_candidate(candidates, budget)
        if c is None:
            checkpoints.append(
                {"budget": budget, "candidates_available": 0, "reached": False}
            )
            continue
        if c not in cache:
            cache[c] = exact_distribution(run.circuit, candidates[c]["point"], matrix)
        checkpoints.append(
            {
                "budget": budget,
                "candidates_available": sum(x["paid_by"] <= budget for x in candidates),
                # the run went on to this budget (SPSA stops at 998 of 1,000: a 3-execution
                # step no longer fits, which still counts as reaching the budget)
                "reached": bool(
                    len(history) >= budget or best.termination == MAX_EVALUATIONS
                ),
                "candidate_index": c,
                "candidate_kind": candidates[c]["kind"],
                "best_energy": candidates[c]["judged_energy"],
                **_exact_short(cache[c]),
            }
        )
    role_counts = {r: roles.count(r) for r in (CANDIDATE, PROBE, CALIBRATION)}
    candidate_exact_energy = _exact_energy(run.circuit, candidate_point, operator)
    analysis_s = time.perf_counter() - analysis_started

    offset = identity_offset(run.cost_op)
    split = run.report()

    def sampled(scores: dict, counts: dict, at: str) -> dict[str, Any]:
        cost = scores["best_cost"]
        return {
            "at": at,
            "valid_rate_percent": scores["valid_rate_percent"],
            "optimal_hit_rate": scores["optimal_frequency"],
            "best_route": format_route(scores["best_tour"]),
            "best_distance": cost,
            "optimality_gap_percent": scores["optimality_gap_percent"],
            "found_optimum": cost is not None and bool(np.isclose(cost, optimum)),
            "distinct_bitstrings": len(counts),
        }

    record = {
        **spec,
        "schema": SCHEMA,
        "status": "completed",
        "instance_sha256": instance["sha256"],
        "penalty_weight": run.penalty_weight,
        "shots": config["shots"],
        "seeds": {
            "initial_parameters": seed,
            "spsa": best.optimizer_seed,
            "sampler": spec["sampler_seed"],
        },
        "initial_params": {"betas": start["betas"], "gammas": start["gammas"]},
        "optimizer_config": best.config,
        "simulator_config": run.simulator,
        "final_params": {
            "best_candidate": _split(run.circuit, candidate_point),
            "returned": {"betas": split["betas"], "gammas": split["gammas"]},
            "best_evaluated": [float(v) for v in best_point],
            "parameter_order": "betas (layer 1..p), then normalized gammas (layer 1..p); "
            "best_evaluated is a flat vector in circuit.parameters order",
        },
        "candidate_selection": {
            "rule": config["budget"]["candidate_rule"][spec["optimizer"]],
            "candidates": len(candidates),
            "chosen_index": chosen,
            "kind": None if candidate_info is None else candidate_info["kind"],
            "sources": None if candidate_info is None else candidate_info["sources"],
            "paid_by_evaluations": None
            if candidate_info is None
            else candidate_info["paid_by"],
            "fallback_to_returned": candidate_info is None,
        },
        "energies": {
            "initial": best.initial_energy,
            "best_candidate_judged": None
            if candidate_info is None
            else candidate_info["judged_energy"],
            "best_candidate_exact": candidate_exact_energy,
            "returned": best.energy,
            "best_evaluated": None if best_k is None else float(history[best_k]),
            "energy_source": best.energy_source,
            "uniform_superposition": offset,
            "energy_progress": (offset - best.energy) / (offset - optimum),
            "energy_progress_best_candidate": (offset - candidate_exact_energy)
            / (offset - optimum),
            "note": "judged = the estimator energy measured (and charged) at the best "
            "candidate's own parameter vector; exact = statevector value at the same "
            "point, simulation only (equal up to floating point for exact simulators)",
        },
        "termination": {
            "label": best.termination,
            "converged": best.termination == CONVERGED,
            "budget_reached": best.termination == MAX_EVALUATIONS,
            "success": best.success,
            "status": best.status,
            "message": best.message,
            "iterations": best.iterations,
        },
        "counters": {
            "budget": spec["budget"],
            "circuit_executions": best.circuit_executions,
            "objective_evaluations": best.nfev,
            "candidate_evaluations": role_counts[CANDIDATE],
            "gradient_probe_evaluations": role_counts[PROBE],
            "calibration_evaluations": role_counts[CALIBRATION],
            "gradient_evaluations": best.gradient_evaluations,
            "gradient_circuit_executions": best.gradient_circuit_executions,
            "estimator_primitive_calls": best.primitive_calls,
            "charged": "circuit_executions = objective_evaluations (candidates + probes + "
            "calibration) + gradient_circuit_executions",
            "uncharged_verification_executions": int(best.energy_source == "verified"),
            "uncharged_final_sampling": {
                "sampler_calls": 2,
                "shots_per_call": int(config["shots"]),
                "at": ["best_candidate (primary)", "returned (secondary)"],
            },
            "sampler_calls": 2,
            "shots": int(config["shots"]),
        },
        "points_used": {
            "primary_comparison": "best_candidate",
            "exact_probabilities": "exact.best_candidate at final_params.best_candidate; "
            "exact.returned at final_params.returned",
            "final_sampling": "sampled at final_params.best_candidate; sampled_returned "
            "at final_params.returned",
            "route_decoding": "sampled.best_route comes from the best-candidate counts "
            "(raw_counts: counts); sampled_returned.best_route from counts_returned",
        },
        "sampled": sampled(candidate_scores, candidate_counts, "best_candidate"),
        "sampled_returned": sampled(run.metrics, run.counts, "returned"),
        "exact": {
            "primary": "best_candidate",
            "best_candidate": best_cand.summary(
                config["shot_budgets_for_exact_metrics"]
            ),
            "returned": returned.summary(config["shot_budgets_for_exact_metrics"]),
            "best_evaluated": _exact_short(best_evaluated),
            "note": "exact statevector probabilities: simulation only, no sampling noise. "
            "best_candidate is the primary comparison point; returned is the optimizer's "
            "native answer; best_evaluated includes gradient probes (transparency only)",
        },
        "checkpoints": checkpoints,
        "resources": {
            "qubits": run.circuit.num_qubits,
            "transpiled_depth": run.resources["depth"],
            "transpiled_gates": run.resources["gates"],
            "transpiled_cx": run.resources["gate_counts"].get("cx", 0),
            "logical": instance["depths"][f"p{p}"]["resources"]["logical"],
        },
        "timing": {
            "qaoa_total_s": run.execution_time_s,
            "phases_s": run.timings,
            "optimizer_loop_s": best.execution_time_s,
            "estimator_s": best.estimator_time_s,
            "exact_analysis_s": analysis_s,
            "best_candidate_sample_s": candidate_sample_s,
            "run_wall_s": qaoa_wall,
            "run_cpu_s": qaoa_cpu,
            "note": "wall-clock time on this computer's simulator, not quantum hardware time; "
            "qaoa_total_s excludes the exact analysis; cpu time may exceed wall time "
            "(multithreaded simulation)",
        },
        "memory": {"before": memory_before, "after": process_memory()},
        "energy_history": history.tolist(),
        "evaluated_points": points.tolist(),
        "evaluation_roles": roles,
        "software_versions": dependency_versions(),
        "error": None,
    }
    return record, {
        "best_candidate": dict(sorted(candidate_counts.items())),
        "returned": dict(sorted(run.counts.items())),
    }


# ------------------------------------------------------------------ state


def load_run(directory: Path, run_id: str, config_fp: str) -> tuple[str, dict | None]:
    """('missing' | 'completed' | 'failed' | 'corrupt', record)."""
    layout = Layout(Path(directory))
    path = layout.run_file(run_id)
    if not path.exists():
        return "missing", None
    try:
        record = read_json(path)
        if not is_sealed(record) or record.get("config_fingerprint") != config_fp:
            return "corrupt", None
        if record.get("status") == "completed":
            counts = layout.counts_file(run_id)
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


def load_records(directory: Path) -> tuple[dict, list[dict]]:
    """The frozen configuration and one entry per planned run (records or placeholders)."""
    config = load_config(directory)
    records = []
    for spec in config["runs"]:
        state, record = load_run(
            directory, spec["run_id"], config["config_fingerprint"]
        )
        records.append(record if record else {**spec, "status": state})
    return config, records


def _move_aside(path: Path, folder: str) -> Path:
    target_dir = path.parent / folder
    target_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    target = target_dir / f"{path.stem}.{stamp}{path.suffix}"
    shutil.move(str(path), target)
    return target


MANIFEST_FIELDS = (
    "order",
    "run_id",
    "stage",
    "instance",
    "variant",
    "simulator",
    "p",
    "seed",
    "budget",
    "status",
    "termination",
    "exact_p_optimal_best_candidate",
    "exact_p_optimal_returned",
    "circuit_executions",
    "qaoa_total_s",
    "finished_at",
    "error",
)


def write_manifest(directory: Path) -> list[dict]:
    _config, records = load_records(directory)
    rows = []
    for order, record in enumerate(records, start=1):
        row = {k: record.get(k) for k in MANIFEST_FIELDS if k in record}
        row["order"] = order
        status = record["status"]
        row["status"] = "pending" if status == "missing" else status
        if status == "completed":
            row.update(
                {
                    "termination": record["termination"]["label"],
                    "exact_p_optimal_best_candidate": (
                        record["exact"].get("best_candidate") or {}
                    ).get("p_optimal"),
                    "exact_p_optimal_returned": record["exact"]["returned"][
                        "p_optimal"
                    ],
                    "circuit_executions": record["counters"]["circuit_executions"],
                    "qaoa_total_s": record["timing"]["qaoa_total_s"],
                }
            )
        elif status == "failed":
            row["error"] = (record.get("error") or {}).get("message")
        rows.append(row)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=MANIFEST_FIELDS, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: row.get(k) for k in MANIFEST_FIELDS})
    atomic_write_text(Layout(Path(directory)).manifest, buffer.getvalue())
    return rows


def warm_up(simulators, config: dict, matrices: dict) -> None:
    """One small estimator and sampler call per simulator before timed runs (discarded)."""
    instance = registry.PRIMARY_INSTANCE
    if instance not in matrices:
        return
    weight = config["instances"][instance]["penalty"]["penalty_weight"]
    hamiltonian, circuit, _ = _problem(matrices[instance], weight, 1)
    start = config["starts"]["seed0_p1"]  # seed 0 is always part of the frozen starts
    x = join_params(circuit, start["betas"], start["gammas"])
    for simulator in simulators:
        make_estimator(simulator).run([(circuit, hamiltonian.operator, x)]).result()
        make_sampler(simulator, 0).run(
            [(measured_circuit(circuit), x)], shots=64
        ).result()


def execute(directory: Path, stages: str = "BD") -> dict[str, int]:
    """Run every missing / failed / corrupt run of the given stages, one at a time."""
    directory = Path(directory)
    config, config_fp = verify_configuration(directory)
    matrices = load_matrices(directory, config)
    layout = Layout(directory)
    plan = [spec for spec in config["runs"] if spec["stage"] in stages]
    tally = {
        "planned": len(plan),
        "completed_before": 0,
        "completed_now": 0,
        "failed_now": 0,
    }
    with benchmark_lock(directory):
        pending = [
            spec
            for spec in plan
            if load_run(directory, spec["run_id"], config_fp)[0] != "completed"
        ]
        if pending:
            warm_up(sorted({s["simulator"] for s in pending}), config, matrices)
        for index, spec in enumerate(plan, start=1):
            run_id = spec["run_id"]
            state, _ = load_run(directory, run_id, config_fp)
            label = f"[{index:3d}/{len(plan)}] {run_id}"
            if state == "completed":
                tally["completed_before"] += 1
                print(f"{label}  already completed - skipped", flush=True)
                continue
            if state in ("corrupt", "failed"):
                moved = _move_aside(layout.run_file(run_id), state)
                print(
                    f"{label}  previous {state} record kept as {moved.name}", flush=True
                )
            counts_file = layout.counts_file(run_id)
            if counts_file.exists():
                _move_aside(counts_file, "orphaned")
            started_at = _now()
            try:
                record, counts = run_one(spec, config, matrices)
                atomic_write_json(
                    counts_file,
                    {
                        "run_id": run_id,
                        "shots": config["shots"],
                        "bit_order": "Qiskit (qubit 0 rightmost)",
                        "counts_at": "best_candidate (primary)",
                        "counts": counts["best_candidate"],
                        "counts_returned": counts["returned"],
                    },
                )
                record["raw_counts_file"] = f"raw_counts/{run_id}.json"
                record["raw_counts_sha256"] = sha256_file(counts_file)
                tally["completed_now"] += 1
                exact = record["exact"]
                summary = (
                    f"P(opt) best candidate="
                    f"{100 * exact.get('best_candidate', exact['returned'])['p_optimal']:.4f}% "
                    f"returned={100 * exact['returned']['p_optimal']:.4f}% "
                    f"{record['termination']['label']:<15} "
                    f"exec={record['counters']['circuit_executions']:<5} "
                    f"({record['timing']['qaoa_total_s']:.1f} s)"
                )
            except Exception as error:  # noqa: BLE001 - record it, never fabricate a result
                record = {
                    **spec,
                    "schema": SCHEMA,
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
            atomic_write_json(layout.run_file(run_id), seal(record))
            write_manifest(directory)
            print(f"{label}  {summary}", flush=True)
    return tally


# ----------------------------------------------------------------- stage A


def _total_variation(counts_vector: np.ndarray, probabilities: np.ndarray) -> float:
    shots = counts_vector.sum()
    return float(0.5 * np.abs(counts_vector / shots - probabilities).sum())


def _pearson(observed: np.ndarray, expected: np.ndarray) -> float:
    """Pearson statistic over the classes with expected > 0 (callers handle the rest)."""
    keep = expected > 0
    return float((((observed[keep] - expected[keep]) ** 2) / expected[keep]).sum())


def monte_carlo_p(observed: float, simulated: np.ndarray) -> float:
    """(1 + #{T_sim >= T_obs}) / (M + 1): a valid p-value for any M (Davison & Hinkley
    1997, ch. 4), never below 1 / (M + 1). A small relative tolerance treats floating-point
    ties as ties."""
    simulated = np.asarray(simulated, dtype=float)
    tol = 1e-12 * max(1.0, abs(observed))
    return float((1 + np.sum(simulated >= observed - tol)) / (len(simulated) + 1))


def sampler_consistency(
    counts: dict[str, int],
    probabilities: np.ndarray,
    valid_p: float,
    valid_indices: set[int],
    rng: np.random.Generator,
    replicates: int = SAMPLER_MC_REPLICATES,
) -> dict[str, Any]:
    """Compare sampled counts with the exact distribution.

    With 2^16 outcomes and 8,192 shots almost every expected count is far below 1, so an
    asymptotic chi-square / G-test over the outcomes has no valid p-value. Instead:
      total variation (all outcomes) and Pearson chi-square on Hamming-weight classes:
          Monte Carlo calibrated with `replicates` multinomial samples of the same size
          drawn from the exact distribution;
      number of valid shots: exact two-sided binomial test.
    Any sampled outcome with exact probability 0 (or a Hamming class of expected 0) fails
    outright. Bit order: Qiskit counts put qubit 0 rightmost, so int(bitstring, 2) is the
    Statevector.probabilities() index.
    """
    from scipy.stats import binomtest

    probs = np.clip(np.asarray(probabilities, dtype=float), 0.0, None)
    probs = probs / probs.sum()
    size = len(probs)
    num_qubits = round(np.log2(size))
    shots = int(sum(counts.values()))
    observed = np.zeros(size)
    for bitstring, count in counts.items():
        observed[int(bitstring, 2)] += count
    valid_mask = np.zeros(size, dtype=bool)
    valid_mask[list(valid_indices)] = True
    valid_shots = int(observed[valid_mask].sum())

    weights = np.array([(i).bit_count() for i in range(size)])
    expected_hw = np.bincount(weights, weights=probs, minlength=num_qubits + 1) * shots
    observed_hw = np.bincount(weights, weights=observed, minlength=num_qubits + 1)
    impossible = int(observed[probs == 0].sum())

    tv_obs = _total_variation(observed, probs)
    chi_obs = _pearson(observed_hw, expected_hw)
    cdf = np.cumsum(probs)
    cdf[-1] = 1.0
    tv_sim = np.empty(replicates)
    chi_sim = np.empty(replicates)
    for m in range(replicates):
        draws = np.minimum(
            np.searchsorted(cdf, rng.random(shots), side="right"), size - 1
        )
        sim = np.bincount(draws, minlength=size).astype(float)
        tv_sim[m] = _total_variation(sim, probs)
        chi_sim[m] = _pearson(
            np.bincount(weights, weights=sim, minlength=num_qubits + 1), expected_hw
        )
    tv_p = 0.0 if impossible else monte_carlo_p(tv_obs, tv_sim)
    chi_p = 0.0 if impossible else monte_carlo_p(chi_obs, chi_sim)
    binom_p = float(binomtest(valid_shots, shots, min(max(valid_p, 0.0), 1.0)).pvalue)
    return {
        "shots": shots,
        "monte_carlo_replicates": replicates,
        "shots_with_zero_exact_probability": impossible,
        "total_variation": tv_obs,
        "total_variation_null_median": float(np.median(tv_sim)),
        "total_variation_mc_p": tv_p,
        "hamming_weight_chi2": chi_obs,
        "hamming_weight_chi2_mc_p": chi_p,
        "valid_shots": valid_shots,
        "expected_valid_shots": valid_p * shots,
        "valid_binomial_p": binom_p,
        "minimum_attainable_mc_p": 1 / (replicates + 1),
        "passed": min(tv_p, chi_p, binom_p) >= SAMPLER_TEST_ALPHA,
    }


def _timed(fn, repeats: int) -> dict[str, Any]:
    fn()  # warm-up, discarded
    times = []
    for _ in range(repeats):
        started = time.perf_counter()
        fn()
        times.append(time.perf_counter() - started)
    return {"median_s": float(np.median(times)), "all_s": times}


def run_stage_a(directory: Path) -> dict[str, Any]:
    """Stage A: simulator equivalence, timing and memory. Writes stage_a/*.json."""
    from atsp.qaoa.exact_distribution import tour_table

    directory = Path(directory)
    config, config_fp = verify_configuration(directory)
    layout = Layout(directory)
    if layout.stage_a_file.exists():
        stored = read_json(layout.stage_a_file)
        if is_sealed(stored) and stored.get("config_fingerprint") == config_fp:
            print(f"Stage A already completed: {layout.stage_a_file}", flush=True)
            return stored
        _move_aside(layout.stage_a_file, "corrupt")
    matrices = load_matrices(directory, config)
    estimator_rows, sampler_rows, timing_rows = [], [], []
    with benchmark_lock(directory):
        warm_up(SIMULATORS, config, matrices)
        for instance_id in config["instance_order"]:
            matrix = matrices[instance_id]
            weight = config["instances"][instance_id]["penalty"]["penalty_weight"]
            _, _, valid_idx = tour_table(matrix)
            valid_indices = {int(i) for i in valid_idx}
            for p in DEPTHS:
                hamiltonian, circuit, _ = _problem(matrix, weight, p)
                op = hamiltonian.operator
                keys = config["stage_a"]["points"][str(p)]
                points = np.array(
                    [
                        join_params(
                            circuit,
                            config["starts"][k]["betas"],
                            config["starts"][k]["gammas"],
                        )
                        for k in keys
                    ]
                )
                states = [Statevector(circuit.assign_parameters(x)) for x in points]
                exact = np.array([s.expectation_value(op).real for s in states])
                values = {}
                for simulator in SIMULATORS:
                    result = (
                        make_estimator(simulator).run([(circuit, op, points)]).result()
                    )
                    values[simulator] = np.asarray(
                        result[0].data.evs, dtype=float
                    ).reshape(-1)

                def rel(a, b):
                    return float(np.max(np.abs(a - b) / np.maximum(1.0, np.abs(b))))

                row = {
                    "instance": instance_id,
                    "p": p,
                    "points": len(points),
                    "max_abs_aer_vs_reference": float(
                        np.max(np.abs(values[AER] - values[REFERENCE]))
                    ),
                    "max_rel_aer_vs_reference": rel(values[AER], values[REFERENCE]),
                    "max_rel_aer_vs_statevector": rel(values[AER], exact),
                    "max_rel_reference_vs_statevector": rel(values[REFERENCE], exact),
                }
                row["passed"] = all(
                    row[k] <= ESTIMATOR_RTOL
                    for k in (
                        "max_rel_aer_vs_reference",
                        "max_rel_aer_vs_statevector",
                        "max_rel_reference_vs_statevector",
                    )
                )
                estimator_rows.append(row)
                print(
                    f"Stage A estimator {instance_id} p={p}: passed={row['passed']}",
                    flush=True,
                )

                for k in range(STAGE_A_SAMPLER_POINTS):
                    probabilities = states[k].probabilities()
                    dist = from_probabilities(probabilities, matrix)
                    for s_index, simulator in enumerate(SIMULATORS):
                        seed = sampler_seed(k)
                        mc_rng = np.random.default_rng(
                            np.random.SeedSequence([SAMPLER_MC_SEED, p, k, s_index])
                        )
                        result = (
                            make_sampler(simulator, seed)
                            .run([(measured_circuit(circuit), points[k])], shots=SHOTS)
                            .result()
                        )
                        counts = dict(result[0].data.meas.get_counts())
                        sampler_rows.append(
                            {
                                "instance": instance_id,
                                "p": p,
                                "point": keys[k],
                                "simulator": simulator,
                                "sampler_seed": seed,
                                **sampler_consistency(
                                    counts,
                                    probabilities,
                                    dist.p_valid,
                                    valid_indices,
                                    mc_rng,
                                    config["stage_a"].get(
                                        "sampler_monte_carlo_replicates",
                                        SAMPLER_MC_REPLICATES,
                                    ),
                                ),
                            }
                        )

                if instance_id == registry.PRIMARY_INSTANCE:
                    batch = np.resize(points, (STAGE_A_BATCH, points.shape[1]))
                    measured = measured_circuit(circuit)
                    for simulator in SIMULATORS:
                        estimator = make_estimator(simulator)
                        sampler = make_sampler(simulator, 0)
                        timing_rows.append(
                            {
                                "instance": instance_id,
                                "p": p,
                                "simulator": simulator,
                                "single_estimator_call": _timed(
                                    lambda e=estimator, c=circuit, o=op, p0=points[0]: (
                                        e.run([(c, o, p0)]).result()
                                    ),
                                    STAGE_A_TIMING_REPEATS,
                                ),
                                "batched_estimator_call": {
                                    "batch_size": STAGE_A_BATCH,
                                    **_timed(
                                        lambda e=estimator, c=circuit, o=op, b=batch: (
                                            e.run([(c, o, b)]).result()
                                        ),
                                        STAGE_A_TIMING_REPEATS,
                                    ),
                                },
                                "sampler_call": {
                                    "shots": SHOTS,
                                    **_timed(
                                        lambda s=sampler, m=measured, p0=points[0]: (
                                            s.run([(m, p0)], shots=SHOTS).result()
                                        ),
                                        STAGE_A_TIMING_REPEATS,
                                    ),
                                },
                            }
                        )
                        print(f"Stage A timing {simulator} p={p} done", flush=True)

    memory_rows = [
        memory_in_subprocess(directory, simulator) for simulator in SIMULATORS
    ]
    result = {
        "schema": SCHEMA,
        "stage": "A",
        "config_fingerprint": config_fp,
        "estimator": estimator_rows,
        "sampler": sampler_rows,
        "timing": timing_rows,
        "memory": memory_rows,
        "passed": {
            "estimator": all(r["passed"] for r in estimator_rows),
            "sampler": all(r["passed"] for r in sampler_rows),
            "sampler_tests": len(sampler_rows),
            "sampler_tests_failed": sum(not r["passed"] for r in sampler_rows),
            "sampler_method": "Monte Carlo calibrated total variation and Hamming-weight "
            "chi-square, exact binomial on valid shots; each case passes if all three "
            "p >= alpha (no multiplicity correction: with 3 tests x the cases, about "
            "3 x cases x alpha false alarms are expected by chance)",
        },
        "note": "time is wall-clock simulation time on this computer, not quantum hardware "
        "time; counts are never compared between simulators (different random generators)",
        "finished_at": _now(),
    }
    atomic_write_json(layout.stage_a_file, seal(result))
    return result


def memory_in_subprocess(directory: Path, simulator: str) -> dict[str, Any]:
    """Peak memory of a fresh process doing one batched estimator call and one sampler call."""
    command = [
        sys.executable,
        "-m",
        MODULE,
        "memory-probe",
        str(directory),
        "--simulator",
        simulator,
    ]
    try:
        out = subprocess.run(
            command, capture_output=True, text=True, timeout=3600, check=False
        )
        lines = [line for line in out.stdout.splitlines() if line.startswith("{")]
        if out.returncode != 0 or not lines:
            return {"simulator": simulator, "error": (out.stderr or out.stdout)[-2000:]}
        return json.loads(lines[-1])
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        return {"simulator": simulator, "error": str(error)}


def memory_probe(directory: Path, simulator: str, p: int = 2) -> dict[str, Any]:
    config = load_config(directory)
    matrices = load_matrices(directory, config)
    instance = registry.PRIMARY_INSTANCE
    weight = config["instances"][instance]["penalty"]["penalty_weight"]
    hamiltonian, circuit, _ = _problem(matrices[instance], weight, p)
    keys = config["stage_a"]["points"][str(p)]
    points = np.array(
        [
            join_params(
                circuit, config["starts"][k]["betas"], config["starts"][k]["gammas"]
            )
            for k in keys
        ]
    )
    baseline = process_memory()
    batch = np.resize(points, (STAGE_A_BATCH, points.shape[1]))
    make_estimator(simulator).run([(circuit, hamiltonian.operator, batch)]).result()
    make_sampler(simulator, 0).run(
        [(measured_circuit(circuit), points[0])], shots=SHOTS
    ).result()
    return {
        "simulator": simulator,
        "instance": instance,
        "p": p,
        "batch_size": STAGE_A_BATCH,
        "shots": SHOTS,
        "baseline": baseline,
        "after": process_memory(),
        "note": "peak resident memory of a fresh Python process (imports included)",
    }


# ---------------------------------------------------------- checkpoint check

CHECKPOINT_CHECK_BUDGETS = (100, 250)
CHECKPOINT_CHECK_TOL = 1e-9  # absolute, on angles and energies


def compare_prefix(short, long) -> dict[str, Any]:
    """Do the first len(short) evaluated points and roles of `long` equal those of `short`?
    (OptimizerRun objects; energies are compared by the caller from the histories.)"""
    n = len(short.evaluated_points)
    a_pts = np.asarray(short.evaluated_points, dtype=float)
    b_pts = np.asarray(long.evaluated_points, dtype=float)[:n]
    a_roles = list(short.evaluation_roles or ())
    b_roles = list(long.evaluation_roles or ())[:n]
    same_length = len(b_pts) == n
    point_diff = float(np.max(np.abs(a_pts - b_pts))) if same_length and n else math.inf
    return {
        "evaluations_compared": n,
        "roles_equal": a_roles == b_roles,
        "max_abs_point_difference": point_diff,
        "points_bitwise_equal": bool(same_length and np.array_equal(a_pts, b_pts)),
    }


def checkpoint_check(directory: Path) -> dict[str, Any]:
    """Empirical check, ON I1, of the assumption behind the checkpoints: an optimizer's first
    b evaluations do not depend on its budget. For each optimizer and depth (Aer, seed 0,
    the Stage B settings) it runs budgets 100 and 250 and compares the first evaluations
    (points, energies, roles) and the best candidate at b = 100. Separate from the 128
    planned runs; never used for selection. Writes checkpoint_check.json (sealed)."""
    directory = Path(directory)
    config, config_fp = verify_configuration(directory)
    layout = Layout(directory)
    matrices = load_matrices(directory, config)
    primary = registry.PRIMARY_INSTANCE
    matrix = matrices[primary]
    weight = config["instances"][primary]["penalty"]["penalty_weight"]
    short_b, long_b = CHECKPOINT_CHECK_BUDGETS
    rows = []
    with benchmark_lock(directory):
        warm_up([AER], config, matrices)
        for p in DEPTHS:
            hamiltonian, circuit, _ = _problem(matrix, weight, p)
            for name in OPTIMIZERS:
                spec = next(
                    r
                    for r in config["runs"]
                    if r["stage"] == "B"
                    and r["optimizer"] == name
                    and r["simulator"] == AER
                    and r["p"] == p
                    and r["seed"] == 0
                )
                start = config["starts"][f"seed0_p{p}"]
                runs = {}
                for budget in (short_b, long_b):
                    result = optimize(
                        circuit,
                        hamiltonian,
                        restarts=1,
                        maxiter=budget,
                        seed=spec["sampler_seed"],
                        estimator=make_estimator(AER),
                        initial_betas=start["betas"],
                        initial_gammas=start["gammas"],
                        optimizer=optimizer_config(spec),
                    )
                    runs[budget] = (result.best_run, np.asarray(result.best_history))
                (short, h_short), (long, h_long) = runs[short_b], runs[long_b]
                row = {"optimizer": name, "p": p, "budgets": [short_b, long_b]}
                row.update(compare_prefix(short, long))
                n = len(h_short)
                energy_diff = (
                    float(np.max(np.abs(h_short - h_long[:n])))
                    if len(h_long) >= n and n
                    else math.inf
                )
                row["max_abs_energy_difference"] = energy_diff
                picks = []
                for run, hist in ((short, h_short), (long, h_long)):
                    cands = candidate_points(
                        run.evaluated_points, hist, run.evaluation_roles or ()
                    )
                    picks.append(best_candidate(cands, short_b))
                row["checkpoint_candidate_index"] = picks
                row["executions"] = [short.circuit_executions, long.circuit_executions]
                row["passed"] = bool(
                    row["roles_equal"]
                    and row["max_abs_point_difference"] <= CHECKPOINT_CHECK_TOL
                    and energy_diff <= CHECKPOINT_CHECK_TOL
                    and picks[0] == picks[1]
                )
                rows.append(row)
                print(
                    f"checkpoint check {name} p={p}: passed={row['passed']} "
                    f"(compared {row['evaluations_compared']} evaluations, max |d angle| "
                    f"{row['max_abs_point_difference']:.1e}, max |dE| {energy_diff:.1e})",
                    flush=True,
                )
    result = {
        "schema": SCHEMA,
        "config_fingerprint": config_fp,
        "instance": primary,
        "simulator": AER,
        "seed": 0,
        "tolerance_abs": CHECKPOINT_CHECK_TOL,
        "rows": rows,
        "passed": all(r["passed"] for r in rows),
        "note": "budget 100 vs 250 with the Stage B settings; the first evaluations of the "
        "longer run must equal the shorter run's (to the tolerance) and the best candidate "
        "at b = 100 must be the same. Supports, for these seeds and depths, reading the "
        "checkpoints from one 1,000-execution run; it is not a proof for every seed",
        "finished_at": _now(),
    }
    atomic_write_json(layout.checkpoint_check_file, seal(result))
    return result


# ------------------------------------------------------------------ pilot


def pilot_check(directory: Path) -> dict[str, Any]:
    """After the pilot runs: COBYLA path independence and per-execution timing."""
    _config, records = load_records(directory)
    done = {r["run_id"]: r for r in records if r["status"] == "completed"}
    paths = []
    for p in DEPTHS:
        long_id = _run_id("P", registry.PRIMARY_INSTANCE, "COBYLA", AER, p, PILOT_SEED)
        short_id = _run_id(
            "P",
            registry.PRIMARY_INSTANCE,
            f"COBYLA-B{PILOT_SHORT_BUDGET}",
            AER,
            p,
            PILOT_SEED,
        )
        if long_id in done and short_id in done:
            a = np.array(done[long_id]["energy_history"])
            b = np.array(done[short_id]["energy_history"])
            n = min(len(a), len(b), PILOT_SHORT_BUDGET)
            pa = np.array(done[long_id]["evaluated_points"])[:n]
            pb = np.array(done[short_id]["evaluated_points"])[:n]
            diff = float(np.max(np.abs(a[:n] - b[:n]))) if n else None
            pdiff = float(np.max(np.abs(pa - pb))) if n else None
            paths.append(
                {
                    "p": p,
                    "compared_evaluations": n,
                    "max_abs_energy_difference": diff,
                    "max_abs_point_difference": pdiff,
                    "path_independent": diff is not None
                    and diff <= 1e-9
                    and pdiff <= 1e-12,
                }
            )
    timing = []
    for record in done.values():
        executions = record["counters"]["circuit_executions"] or 0
        timing.append(
            {
                "run_id": record["run_id"],
                "variant": record["variant"],
                "p": record["p"],
                "termination": record["termination"]["label"],
                "circuit_executions": executions,
                "qaoa_total_s": record["timing"]["qaoa_total_s"],
                "seconds_per_execution": (
                    record["timing"]["optimizer_loop_s"] / executions
                    if executions
                    else None
                ),
                "exact_p_optimal": record["exact"]["returned"]["p_optimal"],
            }
        )
    result = {
        "pilot": Path(directory).name,
        "used_for_selection": False,
        "cobyla_path_independence": paths,
        "timing_aer": timing,
        "note": "Aer only. Reference is not timed in the pilot; Stage A times both. "
        "Seconds per execution = optimizer loop / circuit executions.",
    }
    atomic_write_json(Layout(Path(directory)).root / "pilot_check.json", result)
    return result


# ---------------------------------------------------------------- status


def status(directory: Path) -> dict[str, Any]:
    config, records = load_records(directory)
    by_stage: dict[str, dict[str, int]] = {}
    for record in records:
        stage = by_stage.setdefault(
            record["stage"], {"completed": 0, "failed": 0, "pending": 0}
        )
        key = (
            record["status"]
            if record["status"] in ("completed", "failed")
            else "pending"
        )
        stage[key] += 1
    layout = Layout(Path(directory))
    stage_a = "not run"
    if layout.stage_a_file.exists():
        stored = read_json(layout.stage_a_file)
        stage_a = (
            "completed"
            if is_sealed(stored)
            and stored.get("config_fingerprint") == config["config_fingerprint"]
            else "corrupt"
        )
    return {
        "directory": str(directory),
        "kind": config["kind"],
        "stage_A": stage_a,
        "checkpoint_check": checkpoint_check_status(directory, config),
        "runs": by_stage,
    }


def checkpoint_check_status(directory: Path, config: dict) -> str:
    """'not run', 'passed', 'FAILED' or 'corrupt' (stale or unsealed file)."""
    path = Layout(Path(directory)).checkpoint_check_file
    if not path.exists():
        return "not run"
    stored = read_json(path)
    if (
        not is_sealed(stored)
        or stored.get("config_fingerprint") != config["config_fingerprint"]
    ):
        return "corrupt"
    return "passed" if stored.get("passed") else "FAILED"


def latest(root: Path = OUTPUT_ROOT, prefix: str = BENCHMARK_PREFIX) -> Path:
    candidates = sorted(p for p in Path(root).glob(f"{prefix}*") if p.is_dir())
    if not candidates:
        raise FileNotFoundError(f"No {prefix}* directory under {root}.")
    return candidates[-1]


def _resolve(directory: str, prefix: str = BENCHMARK_PREFIX) -> Path:
    return latest(OUTPUT_ROOT, prefix) if directory == "latest" else Path(directory)


# ------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="QAOA optimizer x simulator benchmark v2"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    inst = sub.add_parser("instances", help="validate the benchmark instance (I1)")
    inst.add_argument("action", choices=["status"])

    pilot = sub.add_parser(
        "pilot-summary",
        help="print the stored pilot_check.json of the (already run) pilot; read-only",
    )
    pilot.add_argument(
        "directory", nargs="?", default="latest", help="pilot_* or 'latest'"
    )

    sub.add_parser(
        "create", help="freeze the configuration in a new benchmark directory"
    )

    run = sub.add_parser("run", help="execute stage A, B, D or all of them (resumable)")
    run.add_argument("directory", help="benchmark directory or 'latest'")
    run.add_argument("--stage", choices=["A", "B", "D", "all"], required=True)

    st = sub.add_parser("status", help="how many runs are completed, failed or pending")
    st.add_argument("directory")

    cc = sub.add_parser(
        "checkpoint-check",
        help="verify on I1 (Aer, seed 0) that the first evaluations do not depend on the "
        "budget (100 vs 250); not part of the 128 runs",
    )
    cc.add_argument("directory")

    an = sub.add_parser("analyze", help="tables, the 3 figures and REPORT.md")
    an.add_argument("directory")

    probe = sub.add_parser("memory-probe", help=argparse.SUPPRESS)
    probe.add_argument("directory")
    probe.add_argument("--simulator", choices=list(SIMULATORS), required=True)

    args = parser.parse_args(argv)

    if args.command == "instances":
        for row in registry.instance_status():
            print(f"{row['id']}: {row['status']} - {row['detail']}")
        print(f"Data: {registry.OSM_ATTRIBUTION}, {registry.OSM_LICENSE}")
        return

    if args.command == "pilot-summary":
        # The pilot has been run once; this never re-runs or rewrites it.
        directory = _resolve(args.directory, PILOT_PREFIX)
        print(
            f"Pilot directory: {directory} (reference only; never used for selection)"
        )
        print((Path(directory) / "pilot_check.json").read_text(encoding="utf-8"))
        return

    if args.command == "create":
        directory = create(BENCHMARK)
        config = load_config(directory)
        print(f"Created {directory}")
        print(f"Fingerprint {config['config_fingerprint']}")
        print(json.dumps(config["design"]["runs_per_stage"]))
        return

    if args.command == "memory-probe":
        print(json.dumps(_jsonable(memory_probe(Path(args.directory), args.simulator))))
        return

    directory = _resolve(args.directory)
    if args.command == "status":
        print(json.dumps(status(directory), indent=2))
    elif args.command == "checkpoint-check":
        result = checkpoint_check(directory)
        print(json.dumps({"passed": result["passed"]}), flush=True)
    elif args.command == "run":
        stages = "ABD" if args.stage == "all" else args.stage
        if "A" in stages:
            result = run_stage_a(directory)
            print(json.dumps(result["passed"]), flush=True)
        runs = stages.replace("A", "")
        if runs:
            print(json.dumps(execute(directory, stages=runs)), flush=True)
        print(json.dumps(status(directory), indent=2))
    elif args.command == "analyze":
        from atsp.experiments.benchmark_v2_analysis import analyze

        summary = analyze(directory)
        print(f"Analysis written to {Layout(directory).analysis}")
        print(json.dumps(summary["decision"], indent=2))


if __name__ == "__main__":
    main()
