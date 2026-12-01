"""Penalty-weight experiment: run solver.run_qaoa for several lambdas and save the results.

Run with:  python -m atsp.qaoa.real_experiment                    (results/qaoa_real/)
           python -m atsp.qaoa.real_experiment --output DIR       (another folder)

1. Screening: every lambda with the SCREENING budget (p = 1).
2. Follow-up: the two strongest lambdas (select_lambdas) with the FOLLOW_UP budget (p = 2).

Existing result files are never overwritten: the run stops before starting if any is present.
qaoa_runs.csv is written row by row, so an interrupted experiment keeps its finished runs.

Energies of different lambdas are not directly comparable, because lambda changes the energy of
every invalid assignment. energy_progress puts them on one scale: 0 = energy of the uniform
superposition (the identity offset), 1 = ground-state energy.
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
from atsp.qaoa.solver import (
    QAOARunResult,
    build_cost_hamiltonian,
    decode_counts,
    run_qaoa,
)

OUTPUT_DIR = RESULTS_DIR / "qaoa_real"
FILENAMES = {
    "analysis": "penalty_analysis.json",
    "comparison": "penalty_comparison.csv",
    "runs": "qaoa_runs.csv",
    "best": "best_runs.json",
    "summary": "experiment_summary.md",
}
BASE_LAMBDAS = (20.0, 22.0, 25.0, 28.0, 32.0)  # plus analyze_penalty(...).candidate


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


def basis_index(tour: Tour, n_cities: int) -> int:
    """Computational-basis index of a tour: sum(bit << i)."""
    return sum(bit << i for i, bit in enumerate(encode_tour(tour, n_cities)))


def check_feasibility(
    cost_op: SparsePauliOp, matrix: np.ndarray, analysis: PenaltyAnalysis, lam: float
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
        raise ValueError(f"lambda = {lam}: valid energies differ from tour_cost.")
    if int(energies.argmin()) != indices[int(costs.argmin())]:
        raise ValueError(f"lambda = {lam}: the ground state is not the optimal tour.")
    min_invalid = float(energies[~valid].min())
    return {
        "lambda": lam,
        "above_sufficient_bound": lam > analysis.lower_bound,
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
        {format(int(k), f"0{size}b"): int(c) for k, c in zip(states, counts)}, n, matrix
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


def route_text(tour: Tour | None) -> str | None:
    """(2, 4, 3, 1) -> "0-2-4-3-1-0"; None stays None."""
    if tour is None:
        return None
    return "-".join(str(city) for city in (START, *tour, START))


def run_row(matrix: np.ndarray, lam: float, stage: Stage, seed: int) -> dict[str, Any]:
    """One QAOA run as a flat row (lists are JSON text)."""
    started = time.perf_counter()
    run = run_qaoa(
        matrix,
        penalty_weight=lam,
        reps=stage.reps,
        restarts=stage.restarts,
        shots=stage.shots,
        seed=seed,
        maxiter=stage.maxiter,
    )
    m, report = run.metrics, run.report()
    if m["best_tour"] is not None and m["best_cost"] != tour_cost(
        m["best_tour"], matrix
    ):
        raise ValueError("Best sampled distance does not match tour_cost.")

    offset = float(run.cost_op.coeffs.real[~run.cost_op.paulis.z.any(axis=1)].sum())
    optimum = m["optimal_cost"]
    return {
        "stage": stage.name,
        "p": stage.reps,
        "lambda": lam,
        "seed": seed,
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
        "shots": m["shots"],
        "valid_samples": m["valid_shots"],
        "invalid_samples": m["shots"] - m["valid_shots"],
        "valid_rate_percent": m["valid_rate"],
        "optimal_samples": round(m["p_optimum"] * m["shots"]),
        "optimal_frequency": m["p_optimum"],
        "optimum_rank": m["optimum_rank"],
        "best_route": route_text(m["best_tour"]),
        "best_distance": m["best_cost"],
        "optimality_gap_percent": m["gap"],
        "mean_valid_distance": m["mean_valid_cost"],
        "brute_force_distance": optimum,
        **exact_probabilities(run, matrix),
        "seconds": round(time.perf_counter() - started, 1),
    }


def compare(
    rows: Sequence[dict[str, Any]], feasibility: Sequence[dict[str, Any]]
) -> list[dict]:
    """One row per (stage, lambda): feasibility plus results averaged over the seeds."""
    by_lambda = {entry["lambda"]: entry for entry in feasibility}
    table = []
    for stage, lam in dict.fromkeys((row["stage"], row["lambda"]) for row in rows):
        group = [row for row in rows if row["stage"] == stage and row["lambda"] == lam]
        distances = [
            row["best_distance"] for row in group if row["best_distance"] is not None
        ]

        def mean(key: str, group: list[dict] = group) -> float:
            return float(np.mean([row[key] for row in group]))

        table.append(
            {
                "stage": stage,
                "p": group[0]["p"],
                **by_lambda[lam],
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


def best_runs(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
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


def _number(value: float | None, digits: int = 3) -> str:
    return "none" if value is None else f"{value:.{digits}f}"


def summary_text(
    analysis: PenaltyAnalysis,
    feasibility: Sequence[dict[str, Any]],
    rows: Sequence[dict[str, Any]],
    comparison: Sequence[dict[str, Any]],
    selected: Sequence[float],
    baseline: dict[str, float],
    sampled: Sequence[dict[str, Any]],
) -> str:
    """Markdown tables of the whole experiment (numbers only, no interpretation)."""
    lines = [
        "# QAOA penalty experiment",
        "",
        "Generated by `python -m atsp.qaoa.real_experiment`. Simulator only, no noise.",
        "",
        "## Penalty analysis",
        "",
        (
            f"- C_min = {analysis.min_valid_cost:.3f}, C_max = {analysis.max_valid_cost:.3f}, "
            f"P_min = {analysis.min_invalid_penalty}"
        ),
        (
            f"- Sufficient bound: lambda > {analysis.lower_bound:.4f}; "
            f"provisional candidate {analysis.candidate:.6f}"
        ),
        "",
        "| lambda | min valid | max valid | min invalid | all valid < invalid | > bound |",
        "|---:|---:|---:|---:|---|---|",
    ]
    lines += [
        f"| {f['lambda']:g} | {f['min_valid_energy']:.3f} | {f['max_valid_energy']:.3f} "
        f"| {f['min_invalid_energy']:.3f} | {f['all_valid_below_invalid']} "
        f"| {f['above_sufficient_bound']} |"
        for f in feasibility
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
        f"{s['optimal_samples']} optimal, best distance {_number(s['best_distance'])}"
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
        f"| {_number(r['best_distance'])} | {_number(r['optimality_gap_percent'], 2)} "
        f"| {_number(r['mean_valid_distance'])} |"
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
        f"| {c['mean_exact_valid_distance']:.3f} | {_number(c['best_distance'])} |"
        for c in comparison
    ]
    lines += [
        "",
        (
            "Selected for the follow-up (rank sum of exact P(valid), exact P(optimal) and "
            f"progress): {', '.join(f'{lam:g}' for lam in selected)}"
        ),
        "",
    ]
    return "\n".join(lines)


def run_experiment(
    matrix: np.ndarray,
    output_dir: Path = OUTPUT_DIR,
    base_lambdas: Sequence[float] = BASE_LAMBDAS,
    screening: Stage = SCREENING,
    follow_up: Stage = FOLLOW_UP,
) -> list[dict[str, Any]]:
    """Run both stages and write all files into output_dir. Returns the run rows.

    Raises FileExistsError (before running anything) if a result file already exists.
    """
    output_dir = Path(output_dir)
    paths = {key: output_dir / name for key, name in FILENAMES.items()}
    existing = [str(path) for path in paths.values() if path.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite: {', '.join(existing)}")
    output_dir.mkdir(parents=True, exist_ok=True)

    analysis = analyze_penalty(matrix)
    lambdas = [float(lam) for lam in base_lambdas] + [analysis.candidate]
    feasibility = [
        check_feasibility(build_cost_hamiltonian(matrix, lam), matrix, analysis, lam)
        for lam in lambdas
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
            "analysis": asdict(analysis),
            "feasibility": feasibility,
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
            for lam in stage_lambdas:
                for seed in stage.seeds:
                    row = run_row(matrix, lam, stage, seed)
                    if writer is None:
                        writer = csv.DictWriter(file, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    file.flush()
                    rows.append(row)
                    print(
                        f"{stage.name} p={stage.reps} lambda={lam:g} seed={seed}: "
                        f"E={row['final_energy']:.2f} {row['termination']} "
                        f"valid={row['valid_samples']} optimal={row['optimal_samples']} "
                        f"best={_number(row['best_distance'])} ({row['seconds']} s)",
                        flush=True,
                    )

        run_stage(screening, lambdas)
        selected = select_lambdas(compare(rows, feasibility))
        print("Selected for the follow-up:", selected, flush=True)
        run_stage(follow_up, selected)

    comparison = compare(rows, feasibility)
    _write_csv(paths["comparison"], comparison)
    _write_json(paths["best"], {"selected_lambdas": selected, **best_runs(rows)})
    text = summary_text(
        analysis, feasibility, rows, comparison, selected, baseline, sampled
    )
    with paths["summary"].open("x", encoding="utf-8") as file:
        file.write(text)
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run the real QAOA penalty experiment."
    )
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args(argv)
    run_experiment(load_matrix(PHNOM_PENH_MATRIX_PATH), args.output)
    print("Saved:", args.output)


if __name__ == "__main__":
    main()
