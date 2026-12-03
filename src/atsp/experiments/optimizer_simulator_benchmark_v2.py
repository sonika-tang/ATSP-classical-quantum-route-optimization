"""QAOA optimizer x simulator benchmark, version 2 (Phase 6.2).

Nothing in this module runs on import; you start every step yourself (docs/qaoa_benchmark_v2.md):

    python -m atsp.experiments.optimizer_simulator_benchmark_v2 instances status
    python -m atsp.experiments.optimizer_simulator_benchmark_v2 instances generate
    python -m atsp.experiments.optimizer_simulator_benchmark_v2 instances fetch I2
    python -m atsp.experiments.optimizer_simulator_benchmark_v2 pilot [--resume DIR]
    python -m atsp.experiments.optimizer_simulator_benchmark_v2 create
    python -m atsp.experiments.optimizer_simulator_benchmark_v2 run DIR --stage A|B|C|D|all
    python -m atsp.experiments.optimizer_simulator_benchmark_v2 status DIR
    python -m atsp.experiments.optimizer_simulator_benchmark_v2 analyze DIR

DIR may be `latest` (the most recently created benchmark_* directory).

Design (approved in Phase 6.1; frozen in experiment_config.json before the first run):

    Stage A  simulator equivalence, no optimization: Aer vs Reference estimator values at 20
             parameter points per (instance, p); sampled counts vs the exact distribution;
             timing of single / batched estimator calls and of the sampler; peak memory in a
             fresh process per simulator.
    Stage B  primary comparison: I1 x {COBYLA, SPSA, ADAM} x {Aer, Reference} x p in {1, 2}
             x seeds 0-9 = 120 runs.
    Stage C  generalization: I2-I5 x {COBYLA, SPSA, ADAM} x Aer x p in {1, 2} x seeds 0-4
             = 120 runs.
    Stage D  Adam gradient equivalence: I1 x Aer x p in {1, 2} x seeds 0-1 x {exact
             parameter shift, finite differences}, 20 Adam steps each = 8 runs.

Every run of stages B and C: budget 1,000 circuit executions (ObjectiveEvaluator; objective
evaluations plus gradient circuits), 8,192 shots, 1 restart, default optimizer settings, Adam
with the central finite-difference gradient (h = 1e-4; validated at creation). Not charged to the
budget: the final-energy verification (energy_source = "verified"), the final sampling and the
exact statevector analysis; each is recorded separately.

Matched comparisons: for a given (p, seed) every optimizer, simulator and instance starts from
the same angles, random_initial_point(circuit, default_rng(seed)) (the draw depends only on the
parameter layout, so seeds 0-2 reproduce the v1 starts). SPSA's stream is SeedSequence([seed, 1])
and the sampler seed is SeedSequence([seed, 2]); both are recorded per run.

Results: results/qaoa_benchmark_v2/benchmark_YYYYMMDD_HHMMSS/ (pilot_YYYYMMDD_HHMMSS/ for the
pilot). Records are written atomically and sealed with a SHA-256; resuming verifies that the
current code, data and library versions still reproduce the frozen configuration. Nothing from
the archived v1 benchmark is read or reused.

Time is wall-clock time on the computer that runs the benchmark (a simulator), never quantum
hardware time.
"""

import argparse
import contextlib
import csv
import io
import json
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
    random_initial_point,
)
from atsp.qaoa.optimizers import (
    CONVERGED,
    MAX_EVALUATIONS,
    AdamConfig,
    CobylaConfig,
    ObjectiveEvaluator,
    SpsaConfig,
)
from atsp.qaoa.primitives import AER, REFERENCE, make_estimator, make_sampler
from atsp.qaoa.qiskit_operator import build_cost_hamiltonian_model, identity_offset
from atsp.qaoa.solver import run_qaoa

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
BUDGET = 1_000  # circuit executions per run (stages B, C and the pilot)
SHOTS = 8_192
RESTARTS = 1
CHECKPOINTS = (100, 250, 500, 1_000)  # budget checkpoints read from each run's history
PRIMARY_SEEDS = tuple(range(10))
SECONDARY_SEEDS = tuple(range(5))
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

STAGE_A_EXTRA_POINTS = (
    10  # plus the 10 primary seeds' starts = 20 points per (instance, p)
)
STAGE_A_EXTRA_SEED_BASE = 10_000
STAGE_A_SAMPLER_POINTS = 2
STAGE_A_TIMING_REPEATS = 5
STAGE_A_BATCH = 100
ESTIMATOR_RTOL = 1e-8  # |dE| <= RTOL * max(1, |E|)
SAMPLER_TEST_ALPHA = 1e-3

# The selection rule, frozen in the configuration BEFORE any run (Phase 6.1, section 11).
SELECTION_PROTOCOL = {
    "primary_depth": 2,
    "primary_metric": "log10 enrichment of exact P(optimal) at the returned angles",
    "pooled_set": "Aer runs: I1 seeds 0-4 and I2-I5 seeds 0-4 (25 blocks per optimizer)",
    "alpha": 0.05,
    "multiple_comparisons": "Holm",
    "equivalence_ratio": 1.10,
    "eligibility_shots": 1_024,
    "eligibility_p_any_valid": 0.99,
    "eligibility_fraction": 0.90,
    "distance_ratio_margin": 0.01,
    "cost_margin": 0.10,
    "bootstrap_resamples": 10_000,
    "bootstrap_seed": ORDER_SEED,
    "log_floor": 1e-300,
    "tie_break_order": ["COBYLA", "SPSA", "ADAM"],
    "simulator_estimator_rtol": ESTIMATOR_RTOL,
    "simulator_sampler_alpha": SAMPLER_TEST_ALPHA,
    "simulator_tie_break": "lower peak memory (by > 10 %), then fewer dependencies (Reference)",
}

STAGE_DESCRIPTIONS = {
    "A": "simulator equivalence (no optimization)",
    "B": "primary comparison: I1, all six optimizer x simulator pairs, seeds 0-9",
    "C": "generalization: I2-I5, three optimizers on Aer, seeds 0-4",
    "D": "Adam gradient equivalence: parameter shift vs finite differences, 20 steps",
    "P": "pilot: I1, Aer, seed 1000 (never used for selection)",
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
        return SpsaConfig(maxiter=LARGE, seed=spsa_seed(seed))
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


def benchmark_plan(instance_ids: list[str], stage_d_budgets: dict) -> list[dict]:
    """Stages B, C and D, each in its own seeded shuffled order."""
    primary, others = (
        registry.PRIMARY_INSTANCE,
        [i for i in instance_ids if i != registry.PRIMARY_INSTANCE],
    )
    adam_fd = {"gradient": FINITE_DIFFERENCE}
    stage_b = [
        _spec("B", primary, o, s, p, seed, BUDGET, **(adam_fd if o == "ADAM" else {}))
        for p in DEPTHS
        for seed in PRIMARY_SEEDS
        for o in OPTIMIZERS
        for s in SIMULATORS
    ]
    stage_c = [
        _spec("C", inst, o, AER, p, seed, BUDGET, **(adam_fd if o == "ADAM" else {}))
        for inst in others
        for p in DEPTHS
        for seed in SECONDARY_SEEDS
        for o in OPTIMIZERS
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
    plan = []
    for index, stage in enumerate((stage_b, stage_c, stage_d), start=1):
        plan += _shuffled(index, stage)
    return plan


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
    instances defaults to registry.INSTANCES, read at call time (tests replace it)."""
    if kind not in (BENCHMARK, PILOT):
        raise ValueError(f"kind must be {BENCHMARK!r} or {PILOT!r}.")
    instances = registry.INSTANCES if instances is None else instances
    specs = (
        [registry.instance_by_id(registry.PRIMARY_INSTANCE, instances)]
        if kind == PILOT
        else list(instances)
    )
    described: dict[str, Any] = {}
    reference_names: dict[int, list[str]] = {}  # every instance must share one layout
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
        | set(SECONDARY_SEEDS)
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

    plan = (
        pilot_plan()
        if kind == PILOT
        else benchmark_plan(list(described), stage_d_budgets)
    )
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
            "primary_seeds": list(PRIMARY_SEEDS),
            "secondary_seeds": list(SECONDARY_SEEDS),
            "restarts": RESTARTS,
            "initialization": RANDOM_INIT,
            "stages": STAGE_DESCRIPTIONS,
            "runs_per_stage": {
                stage: sum(r["stage"] == stage for r in plan) for stage in "BCDP"
            },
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
                "final-energy verification when the optimizer never evaluated its own "
                "answer (energy_source = 'verified'; at most 1 per run)",
                "final sampling (1 sampler call, shots = SHOTS)",
                "exact statevector analysis (simulation only)",
            ],
            "cost_per_step": {
                "COBYLA": "1 per objective evaluation",
                "SPSA": "1 baseline + 10 calibration (learning_rate None) + 2 per step",
                "ADAM_finite_difference": "1 initial + (2P + 1) per step: 5 (p = 1), 9 (p = 2)",
                "ADAM_parameter_shift": "1 initial + (2G + 1) per step, G = "
                "instances[I1].depths[pX].parameter_shift_gates",
            },
            "stage_d_budgets": stage_d_budgets,
            "checkpoint_rule": "checkpoint b = the best (lowest-energy) point among the first "
            "b evaluated points of the run; valid because COBYLA, SPSA and finite-difference "
            "Adam charge exactly one execution per evaluated point and their paths do not "
            "depend on the budget (verified for COBYLA by the pilot)",
        },
        "shots": SHOTS,
        "shot_budgets_for_exact_metrics": list(SHOT_BUDGETS),
        "restarts": RESTARTS,
        "optimizers": {
            "COBYLA": CobylaConfig().to_dict(),
            "SPSA": SpsaConfig(maxiter=LARGE).to_dict()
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
            "sampler_test": "chi-square on the Hamming-weight distribution (bins merged "
            "until expected >= 5) and a two-sided binomial test on the number of valid "
            "shots, both against the exact distribution; pass if p >= alpha",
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
    window = history[:upto]
    finite = np.flatnonzero(np.isfinite(window))
    if finite.size == 0:
        return None
    return int(finite[np.argmin(window[finite])])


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
    returned = exact_distribution(run.circuit, best.params, matrix)
    best_k = _best_index(history, len(history))
    best_point = points[best_k] if best_k is not None else best.params
    best_evaluated = exact_distribution(run.circuit, best_point, matrix)

    cache: dict[int, Any] = {}
    checkpoints = []
    for budget in spec["checkpoints"]:
        k = _best_index(history, budget)
        if k is None:
            checkpoints.append({"budget": budget, "evaluations_available": 0})
            continue
        if k not in cache:
            cache[k] = exact_distribution(run.circuit, points[k], matrix)
        checkpoints.append(
            {
                "budget": budget,
                "evaluations_available": int(min(budget, len(history))),
                "reached": bool(len(history) >= budget),
                "best_index": k,
                "best_energy": float(history[k]),
                **_exact_short(cache[k]),
            }
        )
    analysis_s = time.perf_counter() - analysis_started

    offset = identity_offset(run.cost_op)
    split = run.report()
    best_cost = run.metrics["best_cost"]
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
            "returned": {"betas": split["betas"], "gammas": split["gammas"]},
            "best_evaluated": [float(v) for v in best_point],
            "parameter_order": "betas (layer 1..p), then normalized gammas (layer 1..p)",
        },
        "energies": {
            "initial": best.initial_energy,
            "returned": best.energy,
            "best_evaluated": None if best_k is None else float(history[best_k]),
            "energy_source": best.energy_source,
            "uniform_superposition": offset,
            "energy_progress": (offset - best.energy) / (offset - optimum),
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
            "gradient_evaluations": best.gradient_evaluations,
            "gradient_circuit_executions": best.gradient_circuit_executions,
            "estimator_primitive_calls": best.primitive_calls,
            "uncharged_verification_executions": int(best.energy_source == "verified"),
            "sampler_calls": 1,
            "shots": int(run.metrics["shots"]),
        },
        "sampled": {
            "valid_rate_percent": run.metrics["valid_rate_percent"],
            "optimal_hit_rate": run.metrics["optimal_frequency"],
            "best_route": format_route(run.metrics["best_tour"]),
            "best_distance": best_cost,
            "optimality_gap_percent": run.metrics["optimality_gap_percent"],
            "found_optimum": best_cost is not None
            and bool(np.isclose(best_cost, optimum)),
            "distinct_bitstrings": len(run.counts),
        },
        "exact": {
            "returned": returned.summary(config["shot_budgets_for_exact_metrics"]),
            "best_evaluated": _exact_short(best_evaluated),
            "note": "exact statevector probabilities: simulation only, no sampling noise",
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
            "run_wall_s": qaoa_wall,
            "run_cpu_s": qaoa_cpu,
            "note": "wall-clock time on this computer's simulator, not quantum hardware time; "
            "qaoa_total_s excludes the exact analysis; cpu time may exceed wall time "
            "(multithreaded simulation)",
        },
        "memory": {"before": memory_before, "after": process_memory()},
        "energy_history": history.tolist(),
        "evaluated_points": points.tolist(),
        "software_versions": dependency_versions(),
        "error": None,
    }
    return record, dict(sorted(run.counts.items()))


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
    "exact_p_optimal",
    "circuit_executions",
    "qaoa_total_s",
    "finished_at",
    "error",
)


def write_manifest(directory: Path) -> list[dict]:
    config, records = load_records(directory)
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
                    "exact_p_optimal": record["exact"]["returned"]["p_optimal"],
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


def execute(directory: Path, stages: str = "BCD") -> dict[str, int]:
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
                        "counts": counts,
                    },
                )
                record["raw_counts_file"] = f"raw_counts/{run_id}.json"
                record["raw_counts_sha256"] = sha256_file(counts_file)
                tally["completed_now"] += 1
                summary = (
                    f"P(opt)={100 * record['exact']['returned']['p_optimal']:.4f}% "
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


def _merge_bins(observed: np.ndarray, expected: np.ndarray, minimum: float = 5.0):
    """Merge neighbouring bins until every expected count is >= minimum."""
    obs, exp = [], []
    o_acc = e_acc = 0.0
    for o, e in zip(observed, expected, strict=True):
        o_acc += o
        e_acc += e
        if e_acc >= minimum:
            obs.append(o_acc)
            exp.append(e_acc)
            o_acc = e_acc = 0.0
    if e_acc > 0 or o_acc > 0:
        if exp:
            obs[-1] += o_acc
            exp[-1] += e_acc
        else:
            obs.append(o_acc)
            exp.append(e_acc)
    return np.array(obs), np.array(exp)


def sampler_consistency(
    counts: dict[str, int],
    probabilities: np.ndarray,
    valid_p: float,
    valid_indices: set[int],
) -> dict[str, Any]:
    """Compare sampled counts with the exact distribution (two coarse, valid tests)."""
    from scipy.stats import binomtest, chisquare

    shots = int(sum(counts.values()))
    num_qubits = int(np.log2(len(probabilities)))
    weights = np.array([bin(i).count("1") for i in range(len(probabilities))])
    expected = (
        np.bincount(weights, weights=probabilities, minlength=num_qubits + 1) * shots
    )
    observed = np.zeros(num_qubits + 1)
    valid_shots = 0
    for bitstring, count in counts.items():
        observed[bitstring.count("1")] += count
        if int(bitstring, 2) in valid_indices:
            valid_shots += count
    obs, exp = _merge_bins(observed, expected)
    chi_p = (
        1.0
        if len(obs) < 2
        else float(chisquare(obs, exp * obs.sum() / exp.sum()).pvalue)
    )
    binom_p = float(binomtest(valid_shots, shots, min(max(valid_p, 0.0), 1.0)).pvalue)
    return {
        "shots": shots,
        "hamming_weight_chi2_p": chi_p,
        "hamming_weight_bins": len(obs),
        "valid_shots": valid_shots,
        "expected_valid_shots": valid_p * shots,
        "valid_binomial_p": binom_p,
        "passed": chi_p >= SAMPLER_TEST_ALPHA and binom_p >= SAMPLER_TEST_ALPHA,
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
                    for simulator in SIMULATORS:
                        seed = sampler_seed(k)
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
                                    counts, probabilities, dist.p_valid, valid_indices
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
                                    lambda e=estimator: e.run(
                                        [(circuit, op, points[0])]
                                    ).result(),
                                    STAGE_A_TIMING_REPEATS,
                                ),
                                "batched_estimator_call": {
                                    "batch_size": STAGE_A_BATCH,
                                    **_timed(
                                        lambda e=estimator: e.run(
                                            [(circuit, op, batch)]
                                        ).result(),
                                        STAGE_A_TIMING_REPEATS,
                                    ),
                                },
                                "sampler_call": {
                                    "shots": SHOTS,
                                    **_timed(
                                        lambda s=sampler: s.run(
                                            [(measured, points[0])], shots=SHOTS
                                        ).result(),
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


# ------------------------------------------------------------------ pilot


def pilot_check(directory: Path) -> dict[str, Any]:
    """After the pilot runs: COBYLA path independence and per-execution timing."""
    config, records = load_records(directory)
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
        "runs": by_stage,
    }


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

    inst = sub.add_parser("instances", help="check, generate or fetch the 5 instances")
    inst.add_argument("action", choices=["status", "generate", "fetch"])
    inst.add_argument("instance", nargs="?", help="I2 or I3 (fetch only)")

    pilot = sub.add_parser("pilot", help="create (or resume) and run the pilot")
    pilot.add_argument(
        "--resume", metavar="DIR", help="an existing pilot_* directory or 'latest'"
    )

    sub.add_parser(
        "create", help="freeze the configuration in a new benchmark directory"
    )

    run = sub.add_parser(
        "run", help="execute stage A, B, C, D or all of them (resumable)"
    )
    run.add_argument("directory", help="benchmark directory or 'latest'")
    run.add_argument("--stage", choices=["A", "B", "C", "D", "all"], required=True)

    st = sub.add_parser("status", help="how many runs are completed, failed or pending")
    st.add_argument("directory")

    an = sub.add_parser("analyze", help="tables, the 3 figures and REPORT.md")
    an.add_argument("directory")

    probe = sub.add_parser("memory-probe", help=argparse.SUPPRESS)
    probe.add_argument("directory")
    probe.add_argument("--simulator", choices=list(SIMULATORS), required=True)

    args = parser.parse_args(argv)

    if args.command == "instances":
        if args.action == "status":
            for row in registry.instance_status():
                print(f"{row['id']}: {row['status']} - {row['detail']}")
        elif args.action == "generate":
            for spec in registry.INSTANCES:
                if spec.kind == registry.SYNTHETIC:
                    print(registry.generate_instance(spec))
        else:
            if args.instance not in ("I2", "I3"):
                parser.error("instances fetch needs I2 or I3")
            print(registry.fetch_instance(registry.instance_by_id(args.instance)))
            print(f"Data: {registry.OSM_ATTRIBUTION}, {registry.OSM_LICENSE}")
        return

    if args.command == "pilot":
        directory = (
            _resolve(args.resume, PILOT_PREFIX) if args.resume else create(PILOT)
        )
        print(f"Pilot directory: {directory}", flush=True)
        print(json.dumps(execute(directory, stages="P")), flush=True)
        print(json.dumps(pilot_check(directory), indent=2), flush=True)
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
    elif args.command == "run":
        stages = "ABCD" if args.stage == "all" else args.stage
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
