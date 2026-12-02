"""Penalty-weight experiment: run solver.run_qaoa for several lambdas and save the results.

Run with:  python -m atsp.qaoa.real_experiment                    (results/qaoa_real/)
           python -m atsp.qaoa.real_experiment --output DIR       (another folder)
           python -m atsp.qaoa.real_experiment --simulator reference   (historical primitives)

1. Screening: every lambda with the SCREENING budget (p = 1).
2. Follow-up: the two strongest lambdas (select_lambdas) with the FOLLOW_UP budget (p = 2).

Existing result files are never overwritten: the run stops before starting if any is present.
qaoa_runs.csv is written row by row, so an interrupted experiment keeps its finished runs.

Energies of different lambdas are not directly comparable, because lambda changes the energy of
every invalid assignment. energy_progress puts them on one scale: 0 = energy of the uniform
superposition (the identity offset), 1 = ground-state energy.

Result schema (penalty_analysis.json, key "schema_version"):
- 1 (no key; the files in results/qaoa_real/): analysis uses lower_bound / candidate, and no
  simulator is recorded. Those runs used qiskit's StatevectorEstimator / StatevectorSampler,
  so load_experiment_record reports simulator = REFERENCE (marked "inferred").
- 2: analysis uses penalty_weight_bound / suggested_penalty_weight plus the legacy names as
  aliases, and "simulator" records the primitives and library versions. qaoa_runs.csv gains a
  "simulator" column.
load_experiment_record reads both; rerun_from_record repeats one recorded run.
"""

import argparse
import csv
import json
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from qiskit.quantum_info import SparsePauliOp, Statevector

from atsp.bruteforce import solve_brute_force
from atsp.core import (
    PHNOM_PENH_MATRIX_PATH,
    RESULTS_DIR,
    START,
    Tour,
    all_tours,
    load_matrix,
    tour_cost,
)
from atsp.qaoa.encoding import encode_tour, num_variables
from atsp.qaoa.penalty import PenaltyAnalysis, analyze_penalty
from atsp.qaoa.primitives import (
    DEFAULT_SIMULATOR,
    REFERENCE,
    SIMULATORS,
    check_simulator,
    make_estimator,
    make_sampler,
    simulator_metadata,
)
from atsp.qaoa.qiskit_operator import build_cost_hamiltonian, identity_offset
from atsp.qaoa.solver import QAOARunResult, decode_counts, run_qaoa

OUTPUT_DIR = RESULTS_DIR / "qaoa_real"
FILENAMES = {
    "analysis": "penalty_analysis.json",
    "comparison": "penalty_comparison.csv",
    "runs": "qaoa_runs.csv",
    "best": "best_runs.json",
    "summary": "experiment_summary.md",
}
BASE_LAMBDAS = (20.0, 22.0, 25.0, 28.0, 32.0)  # plus the suggested penalty weight
RESULT_SCHEMA_VERSION = 2
SAMPLER_SEED_SOURCE = "per run: the seed column of qaoa_runs.csv"
# What schema-1 files (no "simulator" key) were produced with; versions were not recorded.
LEGACY_SIMULATOR = {
    "simulator": REFERENCE,
    "estimator": "qiskit.primitives.StatevectorEstimator",
    "sampler": "qiskit.primitives.StatevectorSampler",
    "aer_method": None,
    "sampler_seed": SAMPLER_SEED_SOURCE,
    "versions": None,
    "inferred": True,
}


@dataclass(frozen=True)
class Stage:
    """Budget of one experiment stage (maxiter = objective evaluations per restart)."""

    name: str
    reps: int
    seeds: tuple[int, ...]
    restarts: int
    maxiter: int
    shots: int


SCREENING = Stage("screening", reps=1, seeds=(0, 1), restarts=1, maxiter=60, shots=4096)
FOLLOW_UP = Stage(
    "follow_up", reps=2, seeds=(0, 1), restarts=1, maxiter=100, shots=4096
)


# ------------------------------------------------------------ exact diagnostics


def diagonal_energies(cost_op: SparsePauliOp) -> np.ndarray:
    """Energy of every basis state of a diagonal (I/Z) operator, without building a matrix.

    Entry k is the energy of the assignment with bit q = (k >> q) & 1 (Qiskit's convention).
    """
    if cost_op.paulis.x.any():
        raise ValueError("cost_op must contain only I and Z.")
    if np.abs(cost_op.coeffs.imag).max() > 0:
        raise ValueError("cost_op must have real coefficients.")
    states = np.arange(2**cost_op.num_qubits)
    energies = np.zeros(len(states))
    for z, coeff in zip(cost_op.paulis.z, cost_op.coeffs.real):  # z[q]: Z on qubit q
        term = np.full(len(states), coeff)
        for qubit in np.flatnonzero(z):
            term *= 1 - 2 * ((states >> qubit) & 1)
        energies += term
    return energies


def basis_index(tour: Tour, num_cities: int) -> int:
    """Computational-basis index of a tour: sum(bit << i)."""
    return sum(bit << i for i, bit in enumerate(encode_tour(tour, num_cities)))


def verify_energy_spectrum(
    cost_op: SparsePauliOp,
    matrix: np.ndarray,
    analysis: PenaltyAnalysis,
    penalty_weight: float,
) -> dict[str, Any]:
    """Minimum valid and invalid energies of the rebuilt Hamiltonian, over all basis states.

    Raises ValueError if a valid energy differs from tour_cost, or if the ground state is not
    the brute-force optimum.
    """
    n = len(matrix)
    energies = diagonal_energies(cost_op)
    tours = all_tours(n)
    indices = np.array([basis_index(tour, n) for tour in tours])
    costs = np.array([tour_cost(tour, matrix) for tour in tours])
    valid = np.zeros(len(energies), dtype=bool)
    valid[indices] = True
    if not np.allclose(energies[indices], costs, rtol=0, atol=1e-9):
        raise ValueError(
            f"lambda = {penalty_weight}: valid energies differ from tour_cost."
        )
    if int(energies.argmin()) != indices[int(costs.argmin())]:
        raise ValueError(
            f"lambda = {penalty_weight}: the ground state is not the optimal tour."
        )
    min_invalid = float(energies[~valid].min())
    return {
        "lambda": penalty_weight,
        "above_sufficient_bound": penalty_weight > analysis.penalty_weight_bound,
        "min_valid_energy": float(costs.min()),
        "max_valid_energy": float(costs.max()),
        "min_invalid_energy": min_invalid,
        "gap_to_min_valid": min_invalid - float(costs.min()),
        "gap_to_max_valid": min_invalid - float(costs.max()),
        "all_valid_below_invalid": bool(min_invalid > costs.max()),
        "pauli_terms": len(cost_op),
    }


def exact_probabilities(run: QAOARunResult, matrix: np.ndarray) -> dict[str, float]:
    """Noise-free P(valid), P(optimal) and mean valid cost of the optimized state."""
    n = len(matrix)
    bound = run.circuit.assign_parameters(run.optimization.best_params)
    probabilities = Statevector(bound).probabilities()
    tours = all_tours(n)
    p = np.array([probabilities[basis_index(tour, n)] for tour in tours])
    costs = np.array([tour_cost(tour, matrix) for tour in tours])
    return {
        "exact_p_valid": float(p.sum()),
        "exact_p_optimal": float(p[np.isclose(costs, costs.min())].sum()),
        "exact_mean_valid_distance": float(p @ costs / p.sum()),
    }


# -------------------------------------------------------------------- baseline


def uniform_baseline(
    num_valid: int, num_optimal: int, num_states: int, shots: int
) -> dict[str, float]:
    """Uniform-random measurement: the result of sampling without any optimization."""
    p_valid, p_optimal = num_valid / num_states, num_optimal / num_states
    return {
        "shots": shots,
        "p_valid": p_valid,
        "p_optimal": p_optimal,
        "expected_valid_samples": shots * p_valid,
        "expected_optimal_samples": shots * p_optimal,
        "p_at_least_one_valid": 1 - (1 - p_valid) ** shots,
        "p_at_least_one_optimal": 1 - (1 - p_optimal) ** shots,
    }


def sampled_uniform_baseline(
    matrix: np.ndarray, shots: int, seed: int
) -> dict[str, Any]:
    """Draw `shots` uniform bitstrings and decode them exactly like QAOA samples."""
    n = len(matrix)
    size = num_variables(n)
    draws = np.random.default_rng(seed).integers(2**size, size=shots)
    states, counts = np.unique(draws, return_counts=True)
    decoded = decode_counts(
        {format(int(k), f"0{size}b"): int(c) for k, c in zip(states, counts)}, matrix
    )
    valid = [sample for sample in decoded if sample.valid]
    optimum = solve_brute_force(matrix)[1]
    return {
        "seed": seed,
        "valid_samples": sum(s.count for s in valid),
        "optimal_samples": sum(s.count for s in valid if np.isclose(s.cost, optimum)),
        "best_distance": min((s.cost for s in valid), default=None),
    }


# ------------------------------------------------------------------------ runs


def format_route(tour: Tour | None) -> str | None:
    """(2, 4, 3, 1) -> "0-2-4-3-1-0"; None stays None."""
    if tour is None:
        return None
    return "-".join(str(city) for city in (START, *tour, START))


def run_one_and_record(
    matrix: np.ndarray,
    penalty_weight: float,
    stage: Stage,
    seed: int,
    simulator: str = DEFAULT_SIMULATOR,
) -> dict[str, Any]:
    """Run QAOA once and return the result as a flat CSV row (lists are JSON text)."""
    started = time.perf_counter()
    run = run_qaoa(
        matrix,
        penalty_weight=penalty_weight,
        reps=stage.reps,
        restarts=stage.restarts,
        shots=stage.shots,
        seed=seed,
        maxiter=stage.maxiter,
        simulator=simulator,
    )
    scores, report = run.metrics, run.report()
    offset = identity_offset(run.cost_op)
    optimum = scores["optimal_cost"]
    return {
        "stage": stage.name,
        "p": stage.reps,
        "lambda": penalty_weight,
        "seed": seed,
        "simulator": report["simulator"],
        "optimizer": report["optimizer"],
        "restarts": stage.restarts,
        "max_evaluations": stage.maxiter,
        "evaluations": report["total_evaluations"],
        "termination": report["termination"],
        "success": report["success"],
        "status": report["status"],
        "message": report["message"],
        "scale": report["scale"],
        "initial_energy": report["initial_energy"],
        "final_energy": report["final_energy"],
        "normalized_final_energy": report["normalized_final_energy"],
        "uniform_energy": offset,
        "energy_progress": (offset - report["final_energy"]) / (offset - optimum),
        "betas": json.dumps(report["betas"]),
        "gammas": json.dumps(report["gammas"]),
        "physical_gammas": json.dumps(report["physical_gammas"]),
        "qubits": report["qubits"],
        "circuit_depth": report["circuit_depth"],
        "gates": run.resources["gates"],
        "cx_gates": run.resources["gate_counts"].get("cx", 0),
        "shots": scores["shots"],
        "valid_samples": scores["valid_shots"],
        "invalid_samples": scores["shots"] - scores["valid_shots"],
        "valid_rate_percent": scores["valid_rate_percent"],
        "optimal_samples": round(scores["optimal_frequency"] * scores["shots"]),
        "optimal_frequency": scores["optimal_frequency"],
        "optimum_rank": scores["optimum_rank"],
        "best_route": format_route(scores["best_tour"]),
        "best_distance": scores["best_cost"],
        "optimality_gap_percent": scores["optimality_gap_percent"],
        "mean_valid_distance": scores["mean_valid_cost"],
        "brute_force_distance": optimum,
        **exact_probabilities(run, matrix),
        "seconds": round(time.perf_counter() - started, 1),
    }


def aggregate_by_lambda(
    rows: Sequence[dict[str, Any]], spectra: Sequence[dict[str, Any]]
) -> list[dict]:
    """One row per (stage, lambda): energy-spectrum check plus results averaged over the seeds."""
    by_lambda = {entry["lambda"]: entry for entry in spectra}
    table = []
    for stage, penalty_weight in dict.fromkeys(
        (row["stage"], row["lambda"]) for row in rows
    ):
        group = [
            row
            for row in rows
            if row["stage"] == stage and row["lambda"] == penalty_weight
        ]
        distances = [
            row["best_distance"] for row in group if row["best_distance"] is not None
        ]

        def mean(key: str, group: list[dict] = group) -> float:
            return float(np.mean([row[key] for row in group]))

        table.append(
            {
                "stage": stage,
                "p": group[0]["p"],
                **by_lambda[penalty_weight],
                "scale": group[0]["scale"],
                "runs": len(group),
                "converged_runs": sum(
                    row["termination"] == "converged" for row in group
                ),
                "mean_evaluations": mean("evaluations"),
                "mean_initial_energy": mean("initial_energy"),
                "mean_final_energy": mean("final_energy"),
                "mean_energy_progress": mean("energy_progress"),
                "total_valid_samples": sum(row["valid_samples"] for row in group),
                "total_optimal_samples": sum(row["optimal_samples"] for row in group),
                "mean_valid_rate_percent": mean("valid_rate_percent"),
                "mean_optimal_frequency": mean("optimal_frequency"),
                "mean_exact_p_valid": mean("exact_p_valid"),
                "mean_exact_p_optimal": mean("exact_p_optimal"),
                "mean_exact_valid_distance": mean("exact_mean_valid_distance"),
                "best_distance": min(distances, default=None),
            }
        )
    return table


def select_lambdas(comparison: Sequence[dict[str, Any]], count: int = 2) -> list[float]:
    """The `count` strongest lambdas by rank sum over three equally weighted criteria.

    Criteria (seed means): exact P(valid), exact P(optimal), energy_progress. The exact
    probabilities are used because a handful of optimal shots is mostly sampling noise. Ties
    are broken by P(optimal), then by the smaller lambda.
    """
    criteria = ("mean_exact_p_valid", "mean_exact_p_optimal", "mean_energy_progress")

    def rank_sum(row: dict[str, Any]) -> int:
        return sum(
            sum(other[key] > row[key] for other in comparison) for key in criteria
        )

    ordered = sorted(
        comparison,
        key=lambda row: (rank_sum(row), -row["mean_exact_p_optimal"], row["lambda"]),
    )
    return [row["lambda"] for row in ordered[:count]]


def best_runs_per_stage(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Per stage: best run by sampled distance, and by exact P(valid) / P(optimal)."""
    result = {}
    for stage in dict.fromkeys(row["stage"] for row in rows):
        group = [row for row in rows if row["stage"] == stage]
        sampled = [row for row in group if row["best_distance"] is not None]
        result[stage] = {
            "shortest_sampled_route": min(
                sampled,
                key=lambda row: (row["best_distance"], -row["optimal_samples"]),
                default=None,
            ),
            "highest_exact_p_optimal": max(
                group, key=lambda row: row["exact_p_optimal"]
            ),
            "highest_exact_p_valid": max(group, key=lambda row: row["exact_p_valid"]),
        }
    return result


# --------------------------------------------------------------------- output


def _write_json(path: Path, data: Any) -> None:
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)
        file.write("\n")


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _format_number(value: float | None, digits: int = 3) -> str:
    return "none" if value is None else f"{value:.{digits}f}"


def summary_text(
    analysis: PenaltyAnalysis,
    spectra: Sequence[dict[str, Any]],
    rows: Sequence[dict[str, Any]],
    comparison: Sequence[dict[str, Any]],
    selected: Sequence[float],
    baseline: dict[str, float],
    sampled: Sequence[dict[str, Any]],
    simulator: dict[str, Any] | None = None,
) -> str:
    """Markdown tables of the whole experiment (numbers only, no interpretation)."""
    lines = [
        "# QAOA penalty experiment",
        "",
        "Generated by `python -m atsp.qaoa.real_experiment`. Simulator only, no noise.",
        "",
    ]
    if simulator is not None:
        versions = simulator.get("versions") or {}
        lines += [
            (
                f"Simulator: `{simulator['simulator']}` (estimator "
                f"`{simulator['estimator']}`, sampler `{simulator['sampler']}`; "
                f"qiskit {versions.get('qiskit')}, "
                f"qiskit-aer {versions.get('qiskit_aer')})."
            ),
            "",
        ]
    lines += [
        "## Penalty analysis",
        "",
        (
            f"- C_min = {analysis.min_valid_cost:.3f}, C_max = {analysis.max_valid_cost:.3f}, "
            f"P_min = {analysis.min_invalid_penalty}"
        ),
        (
            f"- Sufficient bound: lambda > {analysis.penalty_weight_bound:.4f}; "
            f"suggested penalty weight (provisional, {analysis.margin:g} x bound) "
            f"{analysis.suggested_penalty_weight:.6f}"
        ),
        "",
        "| lambda | min valid | max valid | min invalid | all valid < invalid | > bound |",
        "|---:|---:|---:|---:|---|---|",
    ]
    lines += [
        f"| {f['lambda']:g} | {f['min_valid_energy']:.3f} | {f['max_valid_energy']:.3f} "
        f"| {f['min_invalid_energy']:.3f} | {f['all_valid_below_invalid']} "
        f"| {f['above_sufficient_bound']} |"
        for f in spectra
    ]
    lines += [
        "",
        "## Uniform-random baseline",
        "",
        f"- P(valid) = {baseline['p_valid']:.6%}, P(optimal) = {baseline['p_optimal']:.6%}",
        (
            f"- Expected in {baseline['shots']} shots: "
            f"{baseline['expected_valid_samples']:.4f} valid, "
            f"{baseline['expected_optimal_samples']:.4f} optimal"
        ),
        (
            f"- P(at least one valid) = {baseline['p_at_least_one_valid']:.4%}, "
            f"P(at least one optimal) = {baseline['p_at_least_one_optimal']:.4%}"
        ),
    ]
    lines += [
        f"- Sampled (seed {s['seed']}): {s['valid_samples']} valid, "
        f"{s['optimal_samples']} optimal, best distance {_format_number(s['best_distance'])}"
        for s in sampled
    ]
    lines += [
        "",
        "## Runs",
        "",
        (
            "Energies are physical but depend on lambda; compare `progress` (0 = uniform, "
            "1 = ground state) across lambdas instead."
        ),
        "",
        (
            "| stage | p | lambda | seed | evals | termination | E initial | E final | progress "
            "| valid | invalid | valid % | optimal shots | exact P(opt) % | best route | best km "
            "| gap % | mean valid km |"
        ),
        "|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    lines += [
        f"| {r['stage']} | {r['p']} | {r['lambda']:g} | {r['seed']} "
        f"| {r['evaluations']}/{r['max_evaluations'] * r['restarts']} | {r['termination']} "
        f"| {r['initial_energy']:.2f} | {r['final_energy']:.2f} | {r['energy_progress']:.4f} "
        f"| {r['valid_samples']} | {r['invalid_samples']} | {r['valid_rate_percent']:.3f} "
        f"| {r['optimal_samples']} | {r['exact_p_optimal'] * 100:.4f} | {r['best_route']} "
        f"| {_format_number(r['best_distance'])} | {_format_number(r['optimality_gap_percent'], 2)} "
        f"| {_format_number(r['mean_valid_distance'])} |"
        for r in rows
    ]
    lines += [
        "",
        "## Comparison by lambda (seed means)",
        "",
        (
            "| stage | lambda | scale | converged | progress | valid % | exact P(valid) % "
            "| optimal shots | exact P(opt) % | exact mean valid km | best km |"
        ),
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    lines += [
        f"| {c['stage']} | {c['lambda']:g} | {c['scale']:.4f} "
        f"| {c['converged_runs']}/{c['runs']} | {c['mean_energy_progress']:.4f} "
        f"| {c['mean_valid_rate_percent']:.3f} | {c['mean_exact_p_valid'] * 100:.3f} "
        f"| {c['total_optimal_samples']} | {c['mean_exact_p_optimal'] * 100:.4f} "
        f"| {c['mean_exact_valid_distance']:.3f} | {_format_number(c['best_distance'])} |"
        for c in comparison
    ]
    lines += [
        "",
        (
            "Selected for the follow-up (rank sum of exact P(valid), exact P(optimal) and "
            f"progress): {', '.join(f'{weight:g}' for weight in selected)}"
        ),
        "",
    ]
    return "\n".join(lines)


def experiment_simulator_metadata(simulator: str) -> dict[str, Any]:
    """Provenance of a named simulator for penalty_analysis.json (schema 2)."""
    check_simulator(simulator)
    metadata = simulator_metadata(
        simulator,
        make_estimator(simulator),
        make_sampler(simulator),
        sampler_seed=None,
        injected=False,
    )
    metadata["sampler_seed"] = SAMPLER_SEED_SOURCE
    return metadata


def run_experiment(
    matrix: np.ndarray,
    output_dir: Path = OUTPUT_DIR,
    base_lambdas: Sequence[float] = BASE_LAMBDAS,
    screening: Stage = SCREENING,
    follow_up: Stage = FOLLOW_UP,
    simulator: str = DEFAULT_SIMULATOR,
) -> list[dict[str, Any]]:
    """Run both stages and write all files into output_dir. Returns the run rows.

    simulator is a primitives.SIMULATORS name, used for every run and recorded in
    penalty_analysis.json. Raises FileExistsError (before running anything) if a result file
    already exists.
    """
    provenance = experiment_simulator_metadata(simulator)
    output_dir = Path(output_dir)
    paths = {key: output_dir / name for key, name in FILENAMES.items()}
    existing = [str(path) for path in paths.values() if path.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite: {', '.join(existing)}")
    output_dir.mkdir(parents=True, exist_ok=True)

    analysis = analyze_penalty(matrix)
    lambdas = [float(weight) for weight in base_lambdas] + [
        analysis.suggested_penalty_weight
    ]
    spectra = [
        verify_energy_spectrum(
            build_cost_hamiltonian(matrix, weight), matrix, analysis, weight
        )
        for weight in lambdas
    ]
    baseline = uniform_baseline(
        analysis.num_valid,
        sum(
            bool(np.isclose(cost, analysis.min_valid_cost))
            for _, cost in solve_brute_force(matrix)[2]
        ),
        2**analysis.num_variables,
        screening.shots,
    )
    sampled = [
        sampled_uniform_baseline(matrix, screening.shots, seed)
        for seed in screening.seeds
    ]
    _write_json(
        paths["analysis"],
        {
            "schema_version": RESULT_SCHEMA_VERSION,
            "simulator": provenance,
            "analysis": analysis.to_dict(legacy_aliases=True),
            "feasibility": spectra,  # key name kept from schema 1
            "uniform_baseline": baseline,
            "sampled_uniform_baseline": sampled,
            "stages": [asdict(screening), asdict(follow_up)],
        },
    )

    rows: list[dict[str, Any]] = []
    with paths["runs"].open("x", encoding="utf-8", newline="") as file:
        writer: csv.DictWriter | None = None

        def run_stage(stage: Stage, stage_lambdas: Sequence[float]) -> None:
            nonlocal writer
            for weight in stage_lambdas:
                for seed in stage.seeds:
                    row = run_one_and_record(matrix, weight, stage, seed, simulator)
                    if writer is None:
                        writer = csv.DictWriter(file, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    file.flush()
                    rows.append(row)
                    print(
                        f"{stage.name} p={stage.reps} lambda={weight:g} seed={seed}: "
                        f"E={row['final_energy']:.2f} {row['termination']} "
                        f"valid={row['valid_samples']} optimal={row['optimal_samples']} "
                        f"best={_format_number(row['best_distance'])} ({row['seconds']} s)",
                        flush=True,
                    )

        run_stage(screening, lambdas)
        selected = select_lambdas(aggregate_by_lambda(rows, spectra))
        print("Selected for the follow-up:", selected, flush=True)
        run_stage(follow_up, selected)

    comparison = aggregate_by_lambda(rows, spectra)
    _write_csv(paths["comparison"], comparison)
    _write_json(
        paths["best"], {"selected_lambdas": selected, **best_runs_per_stage(rows)}
    )
    text = summary_text(
        analysis, spectra, rows, comparison, selected, baseline, sampled, provenance
    )
    with paths["summary"].open("x", encoding="utf-8") as file:
        file.write(text)
    return rows


# ------------------------------------------------------------- reading results


@dataclass(frozen=True)
class ExperimentRecord:
    """penalty_analysis.json of any schema version, normalized to the current names."""

    schema_version: int
    analysis: PenaltyAnalysis
    stages: tuple[Stage, ...]
    simulator: dict[str, Any]
    feasibility: list[dict[str, Any]]

    def stage(self, name: str) -> Stage:
        for stage in self.stages:
            if stage.name == name:
                return stage
        recorded = [stage.name for stage in self.stages]
        raise KeyError(f"No stage {name!r}; recorded: {recorded}.")


def parse_experiment_record(data: dict[str, Any]) -> ExperimentRecord:
    """Normalize the parsed JSON of penalty_analysis.json (schema 1 or 2)."""
    version = int(data.get("schema_version", 1))
    if version not in (1, RESULT_SCHEMA_VERSION):
        raise ValueError(f"Unsupported result schema_version {version}.")
    simulator = dict(data["simulator"]) if version >= 2 else dict(LEGACY_SIMULATOR)
    return ExperimentRecord(
        schema_version=version,
        analysis=PenaltyAnalysis.from_dict(data["analysis"]),
        stages=tuple(
            Stage(**{**stage, "seeds": tuple(stage["seeds"])})
            for stage in data["stages"]
        ),
        simulator=simulator,
        feasibility=list(data["feasibility"]),
    )


def load_experiment_record(path: Path) -> ExperimentRecord:
    """Read penalty_analysis.json written by any version of run_experiment."""
    with Path(path).open(encoding="utf-8") as file:
        return parse_experiment_record(json.load(file))


def rerun_from_record(
    matrix: np.ndarray,
    record: ExperimentRecord,
    stage_name: str,
    penalty_weight: float,
    seed: int,
) -> dict[str, Any]:
    """Repeat one recorded run with the recorded stage budget and simulator.

    Identical numbers also need the same library versions (record.simulator["versions"];
    None for schema 1). Raises ValueError for a run that used injected primitives.
    """
    simulator = record.simulator["simulator"]
    if simulator not in SIMULATORS:
        raise ValueError(
            f"Cannot rerun simulator {simulator!r}; it is not a named one."
        )
    return run_one_and_record(
        matrix, penalty_weight, record.stage(stage_name), seed, simulator
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run the real QAOA penalty experiment."
    )
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--simulator",
        choices=SIMULATORS,
        default=DEFAULT_SIMULATOR,
        help="aer (default, fast) or reference (the primitives of the historical results)",
    )
    args = parser.parse_args(argv)
    run_experiment(
        load_matrix(PHNOM_PENH_MATRIX_PATH), args.output, simulator=args.simulator
    )
    print("Saved:", args.output)


if __name__ == "__main__":
    main()
