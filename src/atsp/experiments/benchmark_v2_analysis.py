"""Analysis of a QAOA benchmark v2 directory (run it after the experiments, never before).

    python -m atsp.experiments.optimizer_simulator_benchmark_v2 analyze DIR

Reads ONLY the sealed run records and the Stage A file of DIR; nothing is invented, and a run
that is missing or failed is reported as such. Writes DIR/analysis/:

    optimizer_summary.md / .csv     table 1: the three optimizers (p = 2 and p = 1)
    simulator_summary.md / .csv     table 2: Aer vs Reference
    figures/1_optimizer_performance.png   (+ .csv with the plotted numbers)
    figures/2_optimization_convergence.png (+ .csv)
    figures/3_simulator_runtime.png        (+ .csv)
    runs.csv, checkpoints.csv       one row per run / per (run, checkpoint)
    selection.json                  every step of the selection procedure, with statistics
    summary.json                    everything above in one file
    REPORT.md                       the short written report

The decision follows the selection protocol frozen in the configuration (Phase 6.1, section 11),
never the look of a graph:

Optimizer (decided at p = 2 on the pooled set: Aer, I1 seeds 0-4 and I2-I5 seeds 0-4, i.e. 25
paired blocks (instance, seed) per optimizer):
    0. eligibility: no failed run, and P_1024(at least one valid tour) >= 0.99 in >= 90 % of runs
    1. primary: log10 enrichment of exact P(optimal); Friedman test; leader vs each other by a
       two-sided Wilcoxon signed-rank test, Holm-corrected; an optimizer stays a candidate if it
       is not significantly worse (adjusted p >= 0.05) OR within a ratio of 1.10 of the leader
    2. exact P(valid) (same rule, on log10)
    3. E[distance | valid] / optimum (lower; margin 0.01)
    4. worst run's P(optimal) (higher; within a ratio of 1.10)
    5. median circuit executions used (lower; within 10 %)
    6. median Aer run time (lower; within 10 %)
    7. tie-break order COBYLA, SPSA, ADAM (simplest first)
The procedure stops as soon as one candidate is left. p = 1, the primary instance alone (10
seeds) and each instance separately are reported as supporting evidence; a disagreement is
flagged, it does not override the decision.

Simulator: Stage A must show equivalence (estimator values within 1e-8 relative of each other
and of an independent statevector; sampled counts consistent with the exact distribution).
Then the faster one by the median paired run-time ratio (Stage B pairs: same optimizer, p, seed
and start), if its bootstrap 95 % interval excludes 1; otherwise lower peak memory (by > 10 %),
otherwise Reference (fewer dependencies).

Times are wall-clock simulation times on the benchmark computer, not quantum hardware time.
"""

import csv
import io
import math
from pathlib import Path
from typing import Any

import numpy as np

from atsp.experiments import optimizer_simulator_benchmark_v2 as bench
from atsp.experiments.optimizer_simulator_benchmark import (
    atomic_write_json,
    atomic_write_text,
    read_json,
)

AER, REFERENCE = bench.AER, bench.REFERENCE
OPTIMIZERS = bench.OPTIMIZERS
DEPTHS = bench.DEPTHS
SIMULATOR_LABELS = {AER: "Aer", REFERENCE: "Reference"}


# ----------------------------------------------------------------- metrics


def p_optimal(r: dict) -> float:
    return r["exact"]["returned"]["p_optimal"]


def p_valid(r: dict) -> float:
    return r["exact"]["returned"]["p_valid"]


def log_enrichment(r: dict, floor: float) -> float:
    exact = r["exact"]["returned"]
    return math.log10(max(exact["p_optimal"], floor) / exact["uniform_p_optimal"])


def log_valid_enrichment(r: dict, floor: float) -> float:
    exact = r["exact"]["returned"]
    return math.log10(max(exact["p_valid"], floor) / exact["uniform_p_valid"])


def distance_ratio(r: dict) -> float:
    value = r["exact"]["returned"]["conditional_distance_ratio"]
    return math.inf if value is None else value


def any_valid(r: dict, shots: int) -> float:
    return r["exact"]["returned"]["per_shot_budget"][str(shots)]["p_any_valid"]


def executions(r: dict) -> int:
    return r["counters"]["circuit_executions"]


def runtime(r: dict) -> float:
    return r["timing"]["qaoa_total_s"]


def block(r: dict) -> tuple[str, int]:
    return (r["instance"], r["seed"])


def _median(values) -> float | None:
    values = [
        v
        for v in values
        if v is not None and not (isinstance(v, float) and math.isnan(v))
    ]
    return float(np.median(values)) if values else None


def _quantile(values, q) -> float | None:
    values = [v for v in values if v is not None]
    return float(np.quantile(values, q)) if values else None


# -------------------------------------------------------------- statistics


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values (monotone)."""
    items = sorted(pvalues.items(), key=lambda item: item[1])
    adjusted, running, m = {}, 0.0, len(items)
    for i, (key, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adjusted[key] = running
    return adjusted


def wilcoxon_p(diffs) -> float | None:
    """Two-sided Wilcoxon signed-rank p-value; 1.0 when every difference is zero."""
    from scipy.stats import wilcoxon

    d = np.asarray(list(diffs), dtype=float)
    if d.size == 0:
        return None
    if np.allclose(d, 0.0):
        return 1.0
    try:
        return float(wilcoxon(d).pvalue)
    except ValueError:
        return 1.0


def bootstrap_median_ci(
    values, resamples: int, seed: int
) -> tuple[float | None, float | None]:
    v = np.asarray(list(values), dtype=float)
    if v.size == 0:
        return None, None
    rng = np.random.default_rng(seed)
    medians = np.median(v[rng.integers(0, v.size, size=(resamples, v.size))], axis=1)
    return float(np.percentile(medians, 2.5)), float(np.percentile(medians, 97.5))


def friedman(values: dict[str, dict], candidates: list[str]) -> dict[str, Any]:
    from scipy.stats import friedmanchisquare

    blocks = sorted(set.intersection(*(set(values[o]) for o in candidates)))
    if len(candidates) < 3 or len(blocks) < 2:
        return {"statistic": None, "p": None, "blocks": len(blocks)}
    arrays = [[values[o][b] for b in blocks] for o in candidates]
    try:
        result = friedmanchisquare(*arrays)
        return {
            "statistic": float(result.statistic),
            "p": float(result.pvalue),
            "blocks": len(blocks),
        }
    except ValueError:
        return {"statistic": None, "p": None, "blocks": len(blocks)}


# ---------------------------------------------------------- record subsets


def completed(records):
    return [r for r in records if r["status"] == "completed"]


def in_pooled_set(spec: dict, config: dict, p: int) -> bool:
    """The pooled set of the decision: Aer, I1 seeds 0-4 (stage B) and I2-I5 (stage C)."""
    if spec["p"] != p or spec["simulator"] != AER or spec["variant"] not in OPTIMIZERS:
        return False
    if spec["stage"] == "B":
        return spec["seed"] in set(config["design"]["secondary_seeds"])
    return spec["stage"] == "C"


def pooled(records, config, p, optimizer=None):
    return [
        r
        for r in records
        if in_pooled_set(r, config, p)
        and (optimizer is None or r["variant"] == optimizer)
    ]


def by_block(runs, metric) -> dict[tuple, float]:
    return {block(r): metric(r) for r in runs if r["status"] == "completed"}


# ---------------------------------------------------------- selection steps


def paired_step(name, values, candidates, higher_better, margin, protocol, order):
    """Leader by median; keep every candidate not significantly worse or within `margin`
    (margin in the metric's own units, e.g. log10(1.10))."""
    blocks = sorted(set.intersection(*(set(values[o]) for o in candidates)))
    if not blocks:
        return {"step": name, "error": "no common blocks", "kept": list(candidates)}
    sign = 1.0 if higher_better else -1.0
    medians = {o: float(np.median([values[o][b] for b in blocks])) for o in candidates}
    leader = sorted(candidates, key=lambda o: (-sign * medians[o], order.index(o)))[0]
    comparisons, raw = {}, {}
    for o in candidates:
        if o == leader:
            continue
        diffs = [
            sign * (values[leader][b] - values[o][b]) for b in blocks
        ]  # > 0: leader better
        raw[o] = wilcoxon_p(diffs)
        lo, hi = bootstrap_median_ci(
            diffs, protocol["bootstrap_resamples"], protocol["bootstrap_seed"]
        )
        comparisons[o] = {
            "median_advantage_of_leader": float(np.median(diffs)),
            "advantage_ci95": [lo, hi],
            "leader_better_in_blocks": int(sum(d > 0 for d in diffs)),
            "ties": int(sum(d == 0 for d in diffs)),
            "blocks": len(blocks),
            "p": raw[o],
        }
    adjusted = holm(raw) if raw else {}
    kept = [leader]
    for o, comparison in comparisons.items():
        comparison["p_holm"] = adjusted[o]
        comparison["significantly_worse"] = adjusted[o] < protocol["alpha"]
        comparison["within_margin"] = comparison["median_advantage_of_leader"] <= margin
        if not comparison["significantly_worse"] or comparison["within_margin"]:
            kept.append(o)
    return {
        "step": name,
        "blocks": len(blocks),
        "medians": medians,
        "leader": leader,
        "margin": margin,
        "comparisons": comparisons,
        "kept": [o for o in order if o in kept],
    }


def value_step(name, summary, candidates, higher_better, relative_margin, order):
    """Keep every candidate within `relative_margin` of the best summary value."""
    present = {o: summary[o] for o in candidates if summary.get(o) is not None}
    if not present:
        return {"step": name, "error": "no values", "kept": list(candidates)}
    best = max(present.values()) if higher_better else min(present.values())
    kept = []
    for o in candidates:
        v = present.get(o)
        if v is None:
            continue
        if higher_better:
            ok = v >= best / (1 + relative_margin)
        else:
            ok = v <= best * (1 + relative_margin)
        if ok:
            kept.append(o)
    return {
        "step": name,
        "values": present,
        "best": best,
        "relative_margin": relative_margin,
        "kept": [o for o in order if o in kept],
    }


def select_optimizer(config: dict, records: list[dict], p: int) -> dict[str, Any]:
    """The pre-registered procedure at depth p on the pooled set."""
    protocol = config["selection_protocol"]
    order = list(protocol["tie_break_order"])
    floor = protocol["log_floor"]
    shots = protocol["eligibility_shots"]
    planned = [s for s in config["runs"] if in_pooled_set(s, config, p)]
    runs = pooled(records, config, p)
    missing = [r["run_id"] for r in runs if r["status"] not in ("completed", "failed")]
    trail: list[dict] = []
    result: dict[str, Any] = {"p": p, "planned_runs": len(planned), "steps": trail}
    if missing:
        result.update(
            {
                "winner": None,
                "status": "incomplete",
                "reason": f"{len(missing)} planned runs of the pooled set are not completed "
                "(no decision on partial data)",
                "missing_runs": missing,
            }
        )
        return result

    eligibility = {}
    for o in OPTIMIZERS:
        mine = [r for r in runs if r["variant"] == o]
        done = completed(mine)
        failed = len(mine) - len(done)
        fraction = (
            float(
                np.mean(
                    [
                        any_valid(r, shots) >= protocol["eligibility_p_any_valid"]
                        for r in done
                    ]
                )
            )
            if done
            else 0.0
        )
        # records store a non-finite energy as null (_jsonable)
        finite = all(
            r["energies"]["returned"] is not None
            and math.isfinite(r["energies"]["returned"])
            for r in done
        )
        eligibility[o] = {
            "runs": len(mine),
            "failed": failed,
            "fraction_meeting_validity_bar": fraction,
            "finite_energies": finite,
            "eligible": failed == 0
            and finite
            and fraction >= protocol["eligibility_fraction"],
        }
    candidates = [o for o in order if eligibility[o]["eligible"]]
    trail.append(
        {"step": "0 eligibility", "details": eligibility, "kept": list(candidates)}
    )
    if not candidates:
        result.update({"winner": None, "status": "no eligible optimizer"})
        return result

    def finish(step_name):
        result.update(
            {"winner": candidates[0], "status": "decided", "decided_at": step_name}
        )
        return result

    if len(candidates) == 1:
        return finish("0 eligibility")

    values = {
        o: by_block(
            [r for r in runs if r["variant"] == o], lambda r: log_enrichment(r, floor)
        )
        for o in OPTIMIZERS
    }
    primary = paired_step(
        "1 exact P(optimal), log10 enrichment",
        values,
        candidates,
        True,
        math.log10(protocol["equivalence_ratio"]),
        protocol,
        order,
    )
    primary["friedman"] = friedman(values, candidates)
    trail.append(primary)
    candidates = primary["kept"]
    if len(candidates) == 1:
        return finish(primary["step"])

    values = {
        o: by_block(
            [r for r in runs if r["variant"] == o],
            lambda r: log_valid_enrichment(r, floor),
        )
        for o in OPTIMIZERS
    }
    step = paired_step(
        "2 exact P(valid), log10 enrichment",
        values,
        candidates,
        True,
        math.log10(protocol["equivalence_ratio"]),
        protocol,
        order,
    )
    trail.append(step)
    candidates = step["kept"]
    if len(candidates) == 1:
        return finish(step["step"])

    values = {
        o: by_block([r for r in runs if r["variant"] == o], distance_ratio)
        for o in OPTIMIZERS
    }
    step = paired_step(
        "3 E[distance | valid] / optimum",
        values,
        candidates,
        False,
        protocol["distance_ratio_margin"],
        protocol,
        order,
    )
    trail.append(step)
    candidates = step["kept"]
    if len(candidates) == 1:
        return finish(step["step"])

    done = {o: completed([r for r in runs if r["variant"] == o]) for o in OPTIMIZERS}
    for name, metric, higher, reducer in (
        ("4 worst run's exact P(optimal)", p_optimal, True, min),
        ("5 median circuit executions used", executions, False, _median),
        ("6 median Aer run time (s)", runtime, False, _median),
    ):
        summary = {
            o: reducer([metric(r) for r in done[o]]) if done[o] else None
            for o in OPTIMIZERS
        }
        margin = (
            protocol["equivalence_ratio"] - 1 if higher else protocol["cost_margin"]
        )
        step = value_step(name, summary, candidates, higher, margin, order)
        trail.append(step)
        candidates = step["kept"]
        if len(candidates) == 1:
            return finish(step["step"])

    trail.append({"step": "7 tie-break order", "order": order, "kept": candidates[:1]})
    candidates = candidates[:1]
    return finish("7 tie-break order")


def primary_step_only(
    config, runs_by_optimizer: dict[str, list[dict]]
) -> dict[str, Any]:
    """Step 1 alone on a given subset (supporting evidence)."""
    protocol = config["selection_protocol"]
    floor = protocol["log_floor"]
    values = {
        o: by_block(runs_by_optimizer.get(o, []), lambda r: log_enrichment(r, floor))
        for o in OPTIMIZERS
    }
    candidates = [o for o in protocol["tie_break_order"] if values[o]]
    if len(candidates) < 2:
        return {"error": "fewer than two optimizers with data"}
    step = paired_step(
        "exact P(optimal), log10 enrichment",
        values,
        candidates,
        True,
        math.log10(protocol["equivalence_ratio"]),
        protocol,
        list(protocol["tie_break_order"]),
    )
    step["friedman"] = friedman(values, candidates)
    return step


# --------------------------------------------------------------- simulators


def simulator_analysis(
    config: dict, records: list[dict], stage_a: dict | None
) -> dict[str, Any]:
    protocol = config["selection_protocol"]
    done = {r["run_id"]: r for r in completed(records) if r["stage"] == "B"}
    pairs = []
    for r in done.values():
        if r["simulator"] != AER:
            continue
        partner_id = r["run_id"].replace(f"_{AER}_", f"_{REFERENCE}_")
        other = done.get(partner_id)
        if other is None:
            continue
        angles_a = np.array(
            r["final_params"]["returned"]["betas"]
            + r["final_params"]["returned"]["gammas"]
        )
        angles_r = np.array(
            other["final_params"]["returned"]["betas"]
            + other["final_params"]["returned"]["gammas"]
        )
        pairs.append(
            {
                "optimizer": r["variant"],
                "p": r["p"],
                "seed": r["seed"],
                "aer_s": runtime(r),
                "reference_s": runtime(other),
                "ratio_reference_over_aer": runtime(other) / runtime(r)
                if runtime(r)
                else None,
                "abs_energy_difference": abs(
                    r["energies"]["returned"] - other["energies"]["returned"]
                ),
                "abs_p_optimal_difference": abs(p_optimal(r) - p_optimal(other)),
                "max_abs_angle_difference": float(np.max(np.abs(angles_a - angles_r))),
                "same_circuit_executions": executions(r) == executions(other),
            }
        )

    per_depth = []
    for p in DEPTHS:
        mine = [x for x in pairs if x["p"] == p]
        ratios = [
            x["ratio_reference_over_aer"] for x in mine if x["ratio_reference_over_aer"]
        ]
        lo, hi = bootstrap_median_ci(
            ratios, protocol["bootstrap_resamples"], protocol["bootstrap_seed"]
        )
        row = {
            "p": p,
            "pairs": len(mine),
            "median_ratio": _median(ratios),
            "ratio_ci95": [lo, hi],
        }
        for simulator in bench.SIMULATORS:
            runs = [
                r for r in done.values() if r["simulator"] == simulator and r["p"] == p
            ]
            row[simulator] = {
                "runs": len(runs),
                "median_qaoa_total_s": _median([runtime(r) for r in runs]),
                "median_optimizer_loop_s": _median(
                    [r["timing"]["optimizer_loop_s"] for r in runs]
                ),
                "median_estimator_s": _median(
                    [r["timing"]["estimator_s"] for r in runs]
                ),
                "median_sample_s": _median(
                    [(r["timing"]["phases_s"] or {}).get("sample_s") for r in runs]
                ),
                "median_build_s": _median(
                    [(r["timing"]["phases_s"] or {}).get("build_s") for r in runs]
                ),
            }
        per_depth.append(row)

    all_ratios = [
        x["ratio_reference_over_aer"] for x in pairs if x["ratio_reference_over_aer"]
    ]
    lo, hi = bootstrap_median_ci(
        all_ratios, protocol["bootstrap_resamples"], protocol["bootstrap_seed"]
    )
    divergent = [x for x in pairs if x["max_abs_angle_difference"] > 1e-6]

    memory = {}
    if stage_a:
        for row in stage_a.get("memory", []):
            peak = (row.get("after") or {}).get("peak_rss_bytes")
            memory[row.get("simulator")] = peak

    decision: dict[str, Any] = {"winner": None}
    planned_pairs = sum(
        1 for s in config["runs"] if s["stage"] == "B" and s["simulator"] == AER
    )
    if stage_a is None:
        decision["status"] = "undecided: Stage A has not been run"
    elif not (stage_a["passed"]["estimator"] and stage_a["passed"]["sampler"]):
        decision["status"] = (
            "undecided: Stage A equivalence failed; investigate before choosing"
        )
    elif len(pairs) < planned_pairs:
        decision["status"] = (
            f"incomplete: {len(pairs)} of {planned_pairs} Stage B pairs completed"
        )
    elif lo is not None and lo > 1:
        decision.update(
            {"winner": AER, "status": "decided", "reason": "Aer faster (ratio CI > 1)"}
        )
    elif hi is not None and hi < 1:
        decision.update(
            {
                "winner": REFERENCE,
                "status": "decided",
                "reason": "Reference faster (ratio CI < 1)",
            }
        )
    else:
        aer_mem, ref_mem = memory.get(AER), memory.get(REFERENCE)
        if aer_mem and ref_mem and aer_mem * 1.10 < ref_mem:
            decision.update(
                {
                    "winner": AER,
                    "status": "decided",
                    "reason": "runtime tie; Aer uses less peak memory",
                }
            )
        elif aer_mem and ref_mem and ref_mem * 1.10 < aer_mem:
            decision.update(
                {
                    "winner": REFERENCE,
                    "status": "decided",
                    "reason": "runtime tie; Reference uses less peak memory",
                }
            )
        else:
            decision.update(
                {
                    "winner": REFERENCE,
                    "status": "decided",
                    "reason": "runtime and memory tie; fewer dependencies",
                }
            )
    decision["median_ratio_reference_over_aer"] = _median(all_ratios)
    decision["ratio_ci95"] = [lo, hi]
    return {
        "pairs": pairs,
        "per_depth": per_depth,
        "divergent_pairs": len(divergent),
        "max_abs_energy_difference": max(
            (x["abs_energy_difference"] for x in pairs), default=None
        ),
        "peak_memory_bytes": memory,
        "stage_a": None
        if stage_a is None
        else {
            "estimator_passed": stage_a["passed"]["estimator"],
            "max_rel_aer_vs_reference": max(
                (r["max_rel_aer_vs_reference"] for r in stage_a["estimator"]),
                default=None,
            ),
            "sampler_tests": stage_a["passed"]["sampler_tests"],
            "sampler_tests_failed": stage_a["passed"]["sampler_tests_failed"],
            "timing": stage_a["timing"],
        },
        "decision": decision,
    }


def stage_d_analysis(records: list[dict]) -> list[dict]:
    done = {r["run_id"]: r for r in completed(records) if r["stage"] == "D"}
    rows = []
    for r in done.values():
        if r["variant"] != "ADAM-PS":
            continue
        other = done.get(r["run_id"].replace("ADAM-PS", "ADAM-FD"))
        if other is None:
            continue
        a = np.array(
            r["final_params"]["returned"]["betas"]
            + r["final_params"]["returned"]["gammas"]
        )
        b = np.array(
            other["final_params"]["returned"]["betas"]
            + other["final_params"]["returned"]["gammas"]
        )
        rows.append(
            {
                "p": r["p"],
                "seed": r["seed"],
                "max_abs_angle_difference": float(np.max(np.abs(a - b))),
                "abs_energy_difference": abs(
                    r["energies"]["returned"] - other["energies"]["returned"]
                ),
                "executions_parameter_shift": executions(r),
                "executions_finite_difference": executions(other),
                "cost_ratio": executions(r) / executions(other)
                if executions(other)
                else None,
                "steps_parameter_shift": r["termination"]["iterations"],
                "steps_finite_difference": other["termination"]["iterations"],
            }
        )
    return sorted(rows, key=lambda x: (x["p"], x["seed"]))


# ---------------------------------------------------------------- tables


def optimizer_table(config, records) -> list[dict]:
    shots = config["selection_protocol"]["eligibility_shots"]
    rows = []
    for p in sorted(DEPTHS, reverse=True):
        for o in OPTIMIZERS:
            mine = pooled(records, config, p, o)
            done = completed(mine)
            popt = [100 * p_optimal(r) for r in done]
            rows.append(
                {
                    "p": p,
                    "optimizer": o,
                    "runs_completed": f"{len(done)}/{len(mine)}",
                    "median_p_optimal_percent": _median(popt),
                    "p25_p_optimal_percent": _quantile(popt, 0.25),
                    "p75_p_optimal_percent": _quantile(popt, 0.75),
                    "worst_p_optimal_percent": min(popt) if popt else None,
                    "runs_with_p_optimal_zero": sum(v == 0 for v in popt),
                    "runs_below_random_guess": sum(
                        p_optimal(r) < r["exact"]["returned"]["uniform_p_optimal"]
                        for r in done
                    ),
                    "median_optimal_enrichment": _median(
                        [r["exact"]["returned"]["optimal_enrichment"] for r in done]
                    ),
                    "median_p_valid_percent": _median([100 * p_valid(r) for r in done]),
                    "median_distance_ratio": _median([distance_ratio(r) for r in done]),
                    f"fraction_p_any_valid_{shots}_ge_0.99": _median(
                        [float(np.mean([any_valid(r, shots) >= 0.99 for r in done]))]
                        if done
                        else []
                    ),
                    f"median_expected_best_gap_{shots}_percent": _median(
                        [
                            r["exact"]["returned"]["per_shot_budget"][str(shots)][
                                "expected_best_gap_percent"
                            ]
                            for r in done
                        ]
                    ),
                    "median_sampled_valid_rate_percent": _median(
                        [r["sampled"]["valid_rate_percent"] for r in done]
                    ),
                    "median_circuit_executions": _median([executions(r) for r in done]),
                    "converged_fraction": float(
                        np.mean([r["termination"]["converged"] for r in done])
                    )
                    if done
                    else None,
                    "median_aer_time_s": _median([runtime(r) for r in done]),
                }
            )
    return rows


def simulator_table(sim: dict) -> list[dict]:
    rows = []
    timing = {
        (t["simulator"], t["p"]): t
        for t in ((sim["stage_a"] or {}).get("timing") or [])
    }
    for depth in sim["per_depth"]:
        for simulator in bench.SIMULATORS:
            t = timing.get((simulator, depth["p"]))
            peak = sim["peak_memory_bytes"].get(simulator)
            rows.append(
                {
                    "p": depth["p"],
                    "simulator": SIMULATOR_LABELS[simulator],
                    "stage_b_runs": depth[simulator]["runs"],
                    "median_qaoa_time_s": depth[simulator]["median_qaoa_total_s"],
                    "median_estimator_time_s": depth[simulator]["median_estimator_s"],
                    "median_sampler_time_s": depth[simulator]["median_sample_s"],
                    "median_build_transpile_s": depth[simulator]["median_build_s"],
                    "single_estimator_call_s": None
                    if t is None
                    else t["single_estimator_call"]["median_s"],
                    "batched_estimator_call_s": None
                    if t is None
                    else t["batched_estimator_call"]["median_s"],
                    "sampler_call_s": None
                    if t is None
                    else t["sampler_call"]["median_s"],
                    "peak_memory_mb": None if not peak else peak / 2**20,
                    "median_ratio_reference_over_aer": depth["median_ratio"],
                }
            )
    return rows


def _fmt(value, digits=3) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isinf(value):
            return "∞"
        if value != 0 and abs(value) < 10 ** (-digits):
            return f"{value:.2e}"
        return f"{value:.{digits}f}"
    return str(value)


def markdown_table(rows: list[dict], columns: list[tuple[str, str]], digits=3) -> str:
    lines = [
        "| " + " | ".join(title for _, title in columns) + " |",
        "|" + "|".join("---" for _ in columns) + "|",
    ]
    for row in rows:
        lines.append(
            "| " + " | ".join(_fmt(row.get(key), digits) for key, _ in columns) + " |"
        )
    return "\n".join(lines)


def write_csv(path: Path, rows: list[dict]) -> None:
    fields: list[str] = []
    for row in rows:
        fields += [k for k in row if k not in fields]
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields or ["empty"], lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: row.get(k) for k in fields})
    atomic_write_text(path, buffer.getvalue())


OPTIMIZER_COLUMNS = [
    ("p", "p"),
    ("optimizer", "optimizer"),
    ("runs_completed", "runs"),
    ("median_p_optimal_percent", "median exact P(optimal) %"),
    ("p25_p_optimal_percent", "25th pct %"),
    ("p75_p_optimal_percent", "75th pct %"),
    ("worst_p_optimal_percent", "worst run %"),
    ("runs_with_p_optimal_zero", "runs at 0"),
    ("median_optimal_enrichment", "× random guess"),
    ("median_p_valid_percent", "median exact P(valid) %"),
    ("median_distance_ratio", "E[d|valid]/optimum"),
    ("median_circuit_executions", "executions"),
    ("converged_fraction", "converged"),
    ("median_aer_time_s", "Aer time s"),
]
SIMULATOR_COLUMNS = [
    ("p", "p"),
    ("simulator", "simulator"),
    ("stage_b_runs", "runs"),
    ("median_qaoa_time_s", "median time per run s"),
    ("median_estimator_time_s", "estimator s"),
    ("median_sampler_time_s", "sampler s"),
    ("single_estimator_call_s", "1 estimator call s"),
    ("batched_estimator_call_s", "batch of 100 s"),
    ("sampler_call_s", "8,192-shot sampler s"),
    ("peak_memory_mb", "peak memory MB"),
]


# --------------------------------------------------------------- flat files


def run_rows(records) -> list[dict]:
    rows = []
    for r in records:
        row = {
            k: r.get(k)
            for k in (
                "run_id",
                "stage",
                "instance",
                "variant",
                "simulator",
                "p",
                "seed",
                "budget",
                "status",
            )
        }
        if r["status"] == "completed":
            exact = r["exact"]["returned"]
            per = exact["per_shot_budget"].get("1024", {})
            row.update(
                {
                    "termination": r["termination"]["label"],
                    "circuit_executions": executions(r),
                    "objective_evaluations": r["counters"]["objective_evaluations"],
                    "gradient_evaluations": r["counters"]["gradient_evaluations"],
                    "iterations": r["termination"]["iterations"],
                    "exact_p_optimal": exact["p_optimal"],
                    "exact_p_valid": exact["p_valid"],
                    "optimal_enrichment": exact["optimal_enrichment"],
                    "conditional_distance_ratio": exact["conditional_distance_ratio"],
                    "p_any_valid_1024": per.get("p_any_valid"),
                    "p_optimum_found_1024": per.get("p_optimum_found"),
                    "expected_best_gap_1024_percent": per.get(
                        "expected_best_gap_percent"
                    ),
                    "energy_initial": r["energies"]["initial"],
                    "energy_returned": r["energies"]["returned"],
                    "energy_best_evaluated": r["energies"]["best_evaluated"],
                    "sampled_valid_rate_percent": r["sampled"]["valid_rate_percent"],
                    "sampled_best_distance": r["sampled"]["best_distance"],
                    "sampled_gap_percent": r["sampled"]["optimality_gap_percent"],
                    "qaoa_total_s": runtime(r),
                    "optimizer_loop_s": r["timing"]["optimizer_loop_s"],
                    "estimator_s": r["timing"]["estimator_s"],
                }
            )
        elif r["status"] == "failed":
            row["error"] = (r.get("error") or {}).get("message")
        rows.append(row)
    return rows


def checkpoint_rows(records) -> list[dict]:
    rows = []
    for r in completed(records):
        for c in r.get("checkpoints") or []:
            rows.append(
                {
                    "run_id": r["run_id"],
                    "stage": r["stage"],
                    "instance": r["instance"],
                    "optimizer": r["variant"],
                    "simulator": r["simulator"],
                    "p": r["p"],
                    "seed": r["seed"],
                    "budget": c["budget"],
                    "reached": c.get("reached"),
                    "best_energy": c.get("best_energy"),
                    "p_optimal": c.get("p_optimal"),
                    "p_valid": c.get("p_valid"),
                }
            )
    return rows


# ------------------------------------------------------------------ report


def _stage_a_text(sim) -> str:
    a = sim["stage_a"]
    if a is None:
        return "Stage A (simulator equivalence) has not been run."
    return (
        f"Stage A: estimator equivalence {'passed' if a['estimator_passed'] else 'FAILED'} "
        f"(largest relative Aer–Reference difference {_fmt(a['max_rel_aer_vs_reference'])}); "
        f"{a['sampler_tests'] - a['sampler_tests_failed']} of {a['sampler_tests']} sampler "
        "tests consistent with the exact distribution."
    )


def report_markdown(config, summary) -> str:
    opt = summary["selection"]["p2"]
    sim = summary["simulators"]
    counts = summary["counts"]
    lines = [
        "# QAOA benchmark v2 — results",
        "",
        f"Benchmark `{summary['benchmark']}` · configuration `{config['config_fingerprint'][:12]}…` · "
        f"{counts['completed']} of {counts['planned']} runs completed, {counts['failed']} failed, "
        f"{counts['pending']} pending.",
        "",
        "Real instances (I1–I3): road distances from the OSRM demo server, OpenStreetMap data "
        "© OpenStreetMap contributors (ODbL). I4 and I5 are synthetic. Times are simulation "
        "times on the benchmark computer, not quantum hardware times. Exact probabilities come "
        "from the simulated statevector (simulation only).",
        "",
        "## Decision",
        "",
    ]
    if opt["winner"]:
        lines.append(
            f"- **Optimizer: {opt['winner']}**, decided at step “{opt['decided_at']}” of the "
            "pre-registered procedure (p = 2, pooled set of 25 paired blocks)."
        )
    else:
        lines.append(
            f"- **Optimizer: no decision** — {opt.get('reason') or opt['status']}."
        )
    decision = sim["decision"]
    if decision["winner"]:
        lines.append(
            f"- **Simulator: {SIMULATOR_LABELS[decision['winner']]}** — {decision['reason']} "
            f"(median Reference/Aer time ratio {_fmt(decision['median_ratio_reference_over_aer'], 2)}, "
            f"95 % CI {_fmt(decision['ratio_ci95'][0], 2)}–{_fmt(decision['ratio_ci95'][1], 2)})."
        )
    else:
        lines.append(f"- **Simulator: no decision** — {decision['status']}.")
    if opt["winner"] and decision["winner"]:
        lines.append(
            f"- **Combination: {opt['winner']} + {SIMULATOR_LABELS[decision['winner']]}.** "
            f"Interaction check: {summary['interaction']}"
        )
    lines += [
        "",
        "The full trail of every step, with test statistics, is in `selection.json`.",
        "",
    ]

    lines += [
        "## Optimizers",
        "",
        markdown_table(summary["optimizer_table"], OPTIMIZER_COLUMNS),
        "",
    ]
    lines += [
        "Pooled set: Aer runs of I1 (seeds 0–4) and I2–I5 (seeds 0–4). “× random guess” = "
        "exact P(optimal) divided by the probability of guessing the optimum uniformly.",
        "",
        "![Optimizer performance](figures/1_optimizer_performance.png)",
        "",
        "![Optimization convergence](figures/2_optimization_convergence.png)",
        "",
    ]
    lines += [
        "## Simulators",
        "",
        markdown_table(summary["simulator_table"], SIMULATOR_COLUMNS),
        "",
    ]
    lines += [_stage_a_text(sim), ""]
    lines += [
        f"Paired Stage B runs whose final angles differ by more than 1e-6 between the "
        f"simulators: {sim['divergent_pairs']} of {len(sim['pairs'])} (floating-point path "
        "divergence; counts are never compared because the samplers use different random "
        "generators).",
        "",
        "![Simulator runtime](figures/3_simulator_runtime.png)",
        "",
    ]

    lines += ["## p = 1 versus p = 2", ""]
    for row in summary["depth_comparison"]:
        lines.append(
            f"- {row['optimizer']}: median exact P(optimal) {_fmt(row['median_p1_percent'], 4)} % "
            f"(p = 1) vs {_fmt(row['median_p2_percent'], 4)} % (p = 2); p = 2 higher in "
            f"{row['p2_better_blocks']} of {row['blocks']} blocks, Wilcoxon p = {_fmt(row['p'], 4)}."
        )
    p1 = summary["selection"]["p1"]
    lines.append(
        f"- The same procedure at p = 1 selects {p1['winner'] or 'nothing'} ({p1['status']})."
    )
    lines.append("")

    lines += ["## Consistency across instances and seeds", ""]
    for row in summary["per_instance"]:
        medians = ", ".join(f"{o} {_fmt(row[o], 4)} %" for o in OPTIMIZERS)
        lines.append(
            f"- {row['instance']} (p = 2): {medians}; highest median: {row['leader']}."
        )
    primary = summary["primary_only"]
    if "leader" in primary:
        lines.append(
            f"- Primary instance alone (I1, 10 seeds, Aer, p = 2): leader {primary['leader']}; "
            f"candidates kept: {', '.join(primary['kept'])}."
        )
    lines.append("")

    if summary["stage_d"]:
        lines += ["## Adam: parameter shift vs finite differences (Stage D)", ""]
        for row in summary["stage_d"]:
            lines.append(
                f"- p = {row['p']}, seed {row['seed']}: largest angle difference "
                f"{_fmt(row['max_abs_angle_difference'])}, executions "
                f"{row['executions_parameter_shift']} vs {row['executions_finite_difference']} "
                f"({_fmt(row['cost_ratio'], 1)}× more for parameter shift)."
            )
        lines.append("")

    lines += ["## Limitations and unexpected results", ""]
    lines += [f"- {note}" for note in summary["notes"]]
    lines += [
        "- One computer, sequential runs: absolute times do not transfer to other machines.",
        "- Noise-free simulation only; a noisy device could change the ranking.",
        "- Default optimizer settings (pre-registered, not tuned).",
        "- 5 instances of 5 locations: the conclusions are about this problem size.",
        "",
    ]
    return "\n".join(lines)


def _notes(config, records, summary) -> list[str]:
    notes = []
    failed = [r["run_id"] for r in records if r["status"] == "failed"]
    if failed:
        notes.append(
            f"{len(failed)} runs failed: {', '.join(failed[:10])}{' …' if len(failed) > 10 else ''}."
        )
    pending = [
        r["run_id"] for r in records if r["status"] not in ("completed", "failed")
    ]
    if pending:
        notes.append(
            f"{len(pending)} planned runs are not completed; results are partial."
        )
    below = [
        r["run_id"]
        for r in completed(records)
        if p_optimal(r) < r["exact"]["returned"]["uniform_p_optimal"]
    ]
    if below:
        notes.append(f"{len(below)} runs ended with P(optimal) below random guessing.")
    p1, p2 = summary["selection"]["p1"]["winner"], summary["selection"]["p2"]["winner"]
    if p1 and p2 and p1 != p2:
        notes.append(f"p = 1 selects {p1}, p = 2 selects {p2} (p = 2 decides).")
    leaders = {row["leader"] for row in summary["per_instance"] if row["leader"]}
    if p2 and leaders - {p2}:
        notes.append(
            "Not every instance has the selected optimizer as its highest median: "
            + ", ".join(
                f"{row['instance']}: {row['leader']}" for row in summary["per_instance"]
            )
            + "."
        )
    if (
        summary["primary_only"].get("leader")
        and p2
        and summary["primary_only"]["leader"] != p2
    ):
        notes.append(f"On I1 alone the leader is {summary['primary_only']['leader']}.")
    for row in summary["stage_d"]:
        if row["max_abs_angle_difference"] > 1e-3:
            notes.append(
                f"Stage D p = {row['p']} seed {row['seed']}: finite-difference and parameter-"
                f"shift Adam ended {row['max_abs_angle_difference']:.2e} apart in angle."
            )
    stage_a = summary["simulators"]["stage_a"]
    if stage_a and stage_a["sampler_tests_failed"]:
        notes.append(
            f"{stage_a['sampler_tests_failed']} Stage A sampler tests fell below alpha."
        )
    notes.append(
        "Checkpoints 100–500 assume the optimizers' paths do not depend on the budget; the "
        "pilot checks this for COBYLA (pilot_check.json in the pilot directory)."
    )
    return notes


def analyze(directory: Path) -> dict[str, Any]:
    """Write every analysis file of `directory`; returns the summary (also summary.json)."""
    from atsp.experiments.benchmark_v2_charts import write_figures

    directory = Path(directory)
    layout = bench.Layout(directory)
    config, records = bench.load_records(directory)
    if config.get("kind") != bench.BENCHMARK:
        raise ValueError(
            f"{directory} is a {config.get('kind')} directory; only a benchmark is analyzed."
        )
    stage_a = None
    if layout.stage_a_file.exists():
        stored = read_json(layout.stage_a_file)
        if (
            bench.is_sealed(stored)
            and stored.get("config_fingerprint") == config["config_fingerprint"]
        ):
            stage_a = stored

    selection = {f"p{p}": select_optimizer(config, records, p) for p in DEPTHS}
    sims = simulator_analysis(config, records, stage_a)

    primary_runs = {
        o: [
            r
            for r in completed(records)
            if r["stage"] == "B"
            and r["simulator"] == AER
            and r["p"] == 2
            and r["variant"] == o
        ]
        for o in OPTIMIZERS
    }
    per_instance = []
    for instance_id in config["instance_order"]:
        row = {"instance": instance_id}
        for o in OPTIMIZERS:
            runs = [
                r for r in pooled(records, config, 2, o) if r["instance"] == instance_id
            ]
            row[o] = _median([100 * p_optimal(r) for r in completed(runs)])
        present = {o: row[o] for o in OPTIMIZERS if row[o] is not None}
        row["leader"] = max(present, key=present.get) if present else None
        per_instance.append(row)

    depth_comparison = []
    for o in OPTIMIZERS:
        v1 = by_block(pooled(records, config, 1, o), p_optimal)
        v2 = by_block(pooled(records, config, 2, o), p_optimal)
        blocks = sorted(set(v1) & set(v2))
        diffs = [v2[b] - v1[b] for b in blocks]
        depth_comparison.append(
            {
                "optimizer": o,
                "blocks": len(blocks),
                "median_p1_percent": _median([100 * v1[b] for b in blocks]),
                "median_p2_percent": _median([100 * v2[b] for b in blocks]),
                "p2_better_blocks": int(sum(d > 0 for d in diffs)),
                "p": wilcoxon_p(diffs),
            }
        )

    interaction = "not evaluated"
    winner = selection["p2"]["winner"]
    if winner:
        mine = [x for x in sims["pairs"] if x["optimizer"] == winner]
        if mine:
            interaction = (
                f"{len(mine)} Aer/Reference pairs of {winner}; largest final-energy difference "
                f"{max(x['abs_energy_difference'] for x in mine):.2e}, largest P(optimal) "
                f"difference {max(x['abs_p_optimal_difference'] for x in mine):.2e}."
            )

    summary: dict[str, Any] = {
        "schema": bench.SCHEMA,
        "benchmark": directory.name,
        "config_fingerprint": config["config_fingerprint"],
        "counts": {
            "planned": len(records),
            "completed": sum(r["status"] == "completed" for r in records),
            "failed": sum(r["status"] == "failed" for r in records),
            "pending": sum(r["status"] not in ("completed", "failed") for r in records),
        },
        "selection": selection,
        "primary_only": primary_step_only(config, primary_runs),
        "per_instance": per_instance,
        "depth_comparison": depth_comparison,
        "simulators": sims,
        "interaction": interaction,
        "stage_d": stage_d_analysis(records),
        "optimizer_table": optimizer_table(config, records),
    }
    summary["simulator_table"] = simulator_table(sims)
    summary["notes"] = _notes(config, records, summary)
    summary["decision"] = {
        "optimizer": selection["p2"]["winner"],
        "optimizer_status": selection["p2"]["status"],
        "simulator": sims["decision"]["winner"],
        "simulator_status": sims["decision"]["status"],
    }

    out = layout.analysis
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "runs.csv", run_rows(records))
    write_csv(out / "checkpoints.csv", checkpoint_rows(records))
    write_csv(out / "optimizer_summary.csv", summary["optimizer_table"])
    write_csv(out / "simulator_summary.csv", summary["simulator_table"])
    atomic_write_text(
        out / "optimizer_summary.md",
        "# Optimizers\n\n"
        + markdown_table(summary["optimizer_table"], OPTIMIZER_COLUMNS)
        + "\n",
    )
    atomic_write_text(
        out / "simulator_summary.md",
        "# Simulators\n\n"
        + markdown_table(summary["simulator_table"], SIMULATOR_COLUMNS)
        + "\n",
    )
    atomic_write_json(
        out / "selection.json", {"optimizer": selection, "simulator": sims["decision"]}
    )
    summary["figures"] = write_figures(layout.figures, config, records)
    atomic_write_json(out / "summary.json", summary)
    atomic_write_text(out / "REPORT.md", report_markdown(config, summary))
    return summary
