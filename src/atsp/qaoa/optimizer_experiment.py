"""Optimizer comparison: how does the classical optimizer affect QAOA on the 5-location ATSP?

Run with:
    python -m atsp.qaoa.optimizer_experiment                       (results/qaoa_optimizer_comparison/)
    python -m atsp.qaoa.optimizer_experiment --output DIR --reps 1 2 --seeds 0 1 2 --budget 1000

Fairness. Within one (p, seed) group every optimizer gets
- the same matrix (data/phnom_penh_matrix.csv, read-only), Hamiltonian and penalty weight
  (penalty.analyze_penalty(...).suggested_penalty_weight unless --penalty is given);
- the same circuit, simulator and primitives, and the same objective (exact <H_C>);
- the SAME initial angles: one start per (p, seed), drawn exactly as optimizer.optimize would,
  and passed to every optimizer as initial_betas / initial_gammas;
- the same budget of CIRCUIT EXECUTIONS (one expectation value of one circuit at one point;
  a parameter-shift gradient counts every shifted circuit), enforced by the shared evaluator;
- the same post-optimization sampling (shots, sampler seed = seed).
SPSA and Adam get a large iteration cap so that the shared budget, not their own iteration
count, is what stops them; COBYLA, Nelder-Mead and Powell may stop earlier on their own
convergence tests. Each optimizer otherwise uses its default settings (written to the output).

Outputs (never overwritten; the run stops if any exists):
    runs.csv      one row per (p, seed, optimizer variant)
    results.json  settings, problem, simulator provenance and every row (schema below)
    summary.md    per-p means over seeds, plus the per-run table
"""

import argparse
import csv
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from atsp.bruteforce import solve_brute_force
from atsp.core import PHNOM_PENH_MATRIX_PATH, RESULTS_DIR, load_matrix
from atsp.qaoa.circuit import build_qaoa_circuit, split_params
from atsp.qaoa.gradients import FINITE_DIFFERENCE
from atsp.qaoa.optimizer import random_initial_point
from atsp.qaoa.optimizers import (
    AdamConfig,
    CobylaConfig,
    NelderMeadConfig,
    PowellConfig,
    SpsaConfig,
)
from atsp.qaoa.penalty import analyze_penalty
from atsp.qaoa.primitives import DEFAULT_SIMULATOR, SIMULATORS
from atsp.qaoa.qiskit_operator import build_cost_hamiltonian, identity_offset
from atsp.qaoa.real_experiment import exact_probabilities, format_route
from atsp.qaoa.solver import run_qaoa

SCHEMA = "atsp.qaoa.optimizer_comparison/1"
OUTPUT_DIR = RESULTS_DIR / "qaoa_optimizer_comparison"
FILENAMES = {"runs": "runs.csv", "results": "results.json", "summary": "summary.md"}
LARGE = 100_000  # iteration cap for SPSA / Adam: the shared budget stops them first

# (variant label, config). The label distinguishes Adam's two gradient methods.
VARIANTS = (
    ("COBYLA", CobylaConfig()),
    ("SPSA", SpsaConfig(maxiter=LARGE)),
    ("ADAM", AdamConfig(maxiter=LARGE)),
    ("NELDER_MEAD", NelderMeadConfig()),
    ("POWELL", PowellConfig()),
    ("ADAM_FD", AdamConfig(maxiter=LARGE, gradient=FINITE_DIFFERENCE)),
)


def initial_point(matrix: np.ndarray, penalty_weight: float, reps: int, seed: int):
    """The start optimize(seed=seed) would draw for restart 0: (betas, gammas)."""
    circuit, _ = build_qaoa_circuit(
        build_cost_hamiltonian(matrix, penalty_weight), reps
    )
    point = random_initial_point(circuit, np.random.default_rng(seed))
    return split_params(circuit, point)


def valid_distance_stats(decoded) -> dict[str, float | None]:
    """Shot-weighted mean and median distance over VALID samples."""
    costs = np.concatenate(
        [np.full(s.count, s.cost) for s in decoded if s.valid] or [np.array([])]
    )
    if costs.size == 0:
        return {"mean_valid_distance": None, "median_valid_distance": None}
    return {
        "mean_valid_distance": float(costs.mean()),
        "median_valid_distance": float(np.median(costs)),
    }


def run_variant(
    matrix, penalty_weight, reps, seed, label, config, budget, shots, simulator, start
) -> tuple[dict[str, Any], dict]:
    """One QAOA run; returns (flat row, simulator metadata)."""
    started = time.perf_counter()
    run = run_qaoa(
        matrix,
        penalty_weight=penalty_weight,
        reps=reps,
        restarts=1,
        shots=shots,
        seed=seed,
        maxiter=budget,
        initial_betas=start[0],
        initial_gammas=start[1],
        simulator=simulator,
        optimizer=config,
    )
    elapsed = time.perf_counter() - started
    best = run.optimization.best_run
    m = run.metrics
    offset = identity_offset(run.cost_op)
    row = {
        "p": reps,
        "seed": seed,
        "variant": label,
        "optimizer": best.optimizer,
        "gradient": config.to_dict().get("gradient"),
        "budget": budget,
        "termination": best.termination,
        "success": best.success,
        "message": best.message,
        "iterations": best.iterations,
        "objective_evaluations": best.nfev,
        "gradient_evaluations": best.gradient_evaluations,
        "gradient_circuit_executions": best.gradient_circuit_executions,
        "circuit_executions": best.circuit_executions,
        "primitive_calls": best.primitive_calls,
        "initial_energy": best.initial_energy,
        "final_energy": best.energy,
        "energy_source": best.energy_source,
        "uniform_energy": offset,
        "energy_progress": (offset - best.energy) / (offset - m["optimal_cost"]),
        "shots": m["shots"],
        "valid_rate_percent": m["valid_rate_percent"],
        "best_route": format_route(m["best_tour"]),
        "best_valid_distance": m["best_cost"],
        **valid_distance_stats(run.decoded),
        "optimality_gap_percent": m["optimality_gap_percent"],
        "optimal_frequency": m["optimal_frequency"],
        **exact_probabilities(run, matrix),
        "optimizer_time_s": round(best.execution_time_s, 3),
        "total_time_s": round(elapsed, 3),
        "initial_params": json.dumps(best.initial_params.tolist()),
        "final_params": json.dumps(best.params.tolist()),
        "optimizer_seed": best.optimizer_seed,
        "config": json.dumps(best.config),
    }
    return row, run.simulator


def summarize(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mean (and std of the final energy) over seeds, per (p, variant)."""
    table = []
    for p, label in dict.fromkeys((r["p"], r["variant"]) for r in rows):
        group = [r for r in rows if r["p"] == p and r["variant"] == label]

        def mean(key, group=group):
            values = [r[key] for r in group if r[key] is not None]
            return float(np.mean(values)) if values else None

        energies = [r["final_energy"] for r in group]
        table.append(
            {
                "p": p,
                "variant": label,
                "runs": len(group),
                "mean_final_energy": mean("final_energy"),
                "std_final_energy": float(np.std(energies)),
                "mean_energy_progress": mean("energy_progress"),
                "mean_valid_rate_percent": mean("valid_rate_percent"),
                "mean_exact_p_valid": mean("exact_p_valid"),
                "mean_exact_p_optimal": mean("exact_p_optimal"),
                "best_valid_distance": min(
                    (
                        r["best_valid_distance"]
                        for r in group
                        if r["best_valid_distance"]
                    ),
                    default=None,
                ),
                "mean_median_valid_distance": mean("median_valid_distance"),
                "mean_circuit_executions": mean("circuit_executions"),
                "mean_gradient_evaluations": mean("gradient_evaluations"),
                "mean_optimizer_time_s": mean("optimizer_time_s"),
                "terminations": ", ".join(
                    f"{t}×{sum(r['termination'] == t for r in group)}"
                    for t in dict.fromkeys(r["termination"] for r in group)
                ),
            }
        )
    return table


def _num(value, digits=3) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def summary_markdown(settings: dict, problem: dict, rows, table) -> str:
    lines = [
        "# QAOA optimizer comparison (5-location ATSP)",
        "",
        (
            f"Generated by `python -m atsp.qaoa.optimizer_experiment`. Simulator "
            f"`{settings['simulator']}` (exact expectation values), {settings['shots']} shots, "
            f"budget {settings['budget']} circuit executions per run, seeds {settings['seeds']}."
        ),
        "",
        (
            f"Problem: {problem['matrix']}, penalty weight {problem['penalty_weight']:.6f}, "
            f"Brute Force optimum {problem['optimal_route']} = {problem['optimal_distance']:.3f} km."
        ),
        "",
        (
            "Every optimizer in a (p, seed) group starts from the same angles and is charged the "
            "same way: one circuit execution per expectation value, including every circuit of a "
            "parameter-shift gradient. Lower energy does not by itself mean a shorter sampled "
            "route, and with one instance and few seeds the differences are indicative only. No "
            "quantum advantage is claimed: Brute Force solves this instance exactly from 24 tours."
        ),
        "",
        "## Means over seeds",
        "",
        (
            "| p | optimizer | final energy (std) | progress | exact P(valid) % | exact P(opt) % "
            "| valid % (sampled) | best km | median valid km | executions | gradients | time s "
            "| terminations |"
        ),
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    lines += [
        f"| {t['p']} | {t['variant']} | {_num(t['mean_final_energy'], 2)} "
        f"({_num(t['std_final_energy'], 2)}) | {_num(t['mean_energy_progress'], 4)} "
        f"| {_num(t['mean_exact_p_valid'] * 100, 3)} | {_num(t['mean_exact_p_optimal'] * 100, 4)} "
        f"| {_num(t['mean_valid_rate_percent'], 3)} | {_num(t['best_valid_distance'])} "
        f"| {_num(t['mean_median_valid_distance'])} | {_num(t['mean_circuit_executions'], 0)} "
        f"| {_num(t['mean_gradient_evaluations'], 1)} | {_num(t['mean_optimizer_time_s'], 1)} "
        f"| {t['terminations']} |"
        for t in table
    ]
    lines += [
        "",
        "## All runs",
        "",
        (
            "| p | seed | optimizer | termination | E initial | E final | executions | iterations "
            "| valid % | best km | gap % |"
        ),
        "|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    lines += [
        f"| {r['p']} | {r['seed']} | {r['variant']} | {r['termination']} "
        f"| {_num(r['initial_energy'], 2)} | {_num(r['final_energy'], 2)} "
        f"| {r['circuit_executions']} | {r['iterations'] if r['iterations'] is not None else '—'} "
        f"| {_num(r['valid_rate_percent'], 3)} | {_num(r['best_valid_distance'])} "
        f"| {_num(r['optimality_gap_percent'], 2)} |"
        for r in rows
    ]
    lines += [
        "",
        (
            "Columns: *progress* = (uniform energy - final) / (uniform - optimum); "
            "*exact P(...)* come from the final statevector (simulator only); *executions* are "
            "circuit executions charged to the budget."
        ),
        "",
    ]
    return "\n".join(lines)


def run_comparison(
    matrix: np.ndarray,
    output_dir: Path = OUTPUT_DIR,
    reps: Sequence[int] = (1, 2),
    seeds: Sequence[int] = (0, 1, 2),
    budget: int = 1000,
    shots: int = 4096,
    simulator: str = DEFAULT_SIMULATOR,
    penalty_weight: float | None = None,
    variants=VARIANTS,
    matrix_label: str = str(PHNOM_PENH_MATRIX_PATH.name),
) -> list[dict[str, Any]]:
    output_dir = Path(output_dir)
    paths = {key: output_dir / name for key, name in FILENAMES.items()}
    existing = [str(path) for path in paths.values() if path.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite: {', '.join(existing)}")
    output_dir.mkdir(parents=True, exist_ok=True)

    analysis = analyze_penalty(matrix)
    weight = (
        analysis.suggested_penalty_weight if penalty_weight is None else penalty_weight
    )
    best_tour, best_cost, _ = solve_brute_force(matrix)
    problem = {
        "matrix": matrix_label,
        "locations": len(matrix),
        "penalty_weight": weight,
        "penalty_source": "suggested" if penalty_weight is None else "user",
        "penalty_weight_bound": analysis.penalty_weight_bound,
        "optimal_route": format_route(best_tour),
        "optimal_distance": best_cost,
    }
    settings = {
        "reps": list(reps),
        "seeds": list(seeds),
        "budget": budget,
        "budget_unit": "circuit executions per run",
        "shots": shots,
        "simulator": simulator,
        "variants": {label: cfg.to_dict() for label, cfg in variants},
    }

    rows: list[dict[str, Any]] = []
    provenance = None
    with paths["runs"].open("x", encoding="utf-8", newline="") as file:
        writer = None
        for p in reps:
            for seed in seeds:
                start = initial_point(matrix, weight, p, seed)
                for label, config in variants:
                    row, provenance = run_variant(
                        matrix,
                        weight,
                        p,
                        seed,
                        label,
                        config,
                        budget,
                        shots,
                        simulator,
                        start,
                    )
                    if writer is None:
                        writer = csv.DictWriter(file, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    file.flush()
                    rows.append(row)
                    print(
                        f"p={p} seed={seed} {label:<12} E={row['final_energy']:.3f} "
                        f"{row['termination']:<15} exec={row['circuit_executions']:<5} "
                        f"valid={row['valid_rate_percent']:.2f}% best={row['best_valid_distance']} "
                        f"({row['total_time_s']} s)",
                        flush=True,
                    )

    table = summarize(rows)
    paths["results"].write_text(
        json.dumps(
            {
                "schema": SCHEMA,
                "settings": settings,
                "problem": problem,
                "simulator": provenance,
                "summary": table,
                "runs": rows,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    with paths["summary"].open("x", encoding="utf-8") as file:
        file.write(summary_markdown(settings, problem, rows, table))
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare QAOA classical optimizers.")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--reps", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--budget", type=int, default=1000)
    parser.add_argument("--shots", type=int, default=4096)
    parser.add_argument("--simulator", choices=SIMULATORS, default=DEFAULT_SIMULATOR)
    parser.add_argument(
        "--penalty", type=float, default=None, help="default: suggested"
    )
    args = parser.parse_args(argv)
    run_comparison(
        load_matrix(PHNOM_PENH_MATRIX_PATH),
        args.output,
        args.reps,
        args.seeds,
        args.budget,
        args.shots,
        args.simulator,
        args.penalty,
    )
    print("Saved:", args.output)


if __name__ == "__main__":
    main()
