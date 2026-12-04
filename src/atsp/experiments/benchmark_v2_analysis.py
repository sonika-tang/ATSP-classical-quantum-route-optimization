"""Analysis of a QAOA benchmark v2 directory (run it after the experiments, never before).

    python -m atsp.experiments.optimizer_simulator_benchmark_v2 analyze DIR

Reads ONLY the sealed run records and the Stage A file of DIR (never the pilot); nothing is
invented, and a run that is missing or failed is reported as such. Writes DIR/analysis/:

    optimizer_summary.md / .csv     table 1: the three optimizers (p = 2 and 1, Aer and Reference)
    simulator_summary.md / .csv     table 2: Aer vs Reference
    figures/1_optimizer_performance.png    (+ .csv with the plotted numbers)
    figures/2_optimization_convergence.png (+ .csv)
    figures/3_simulator_runtime.png        (+ .csv)
    runs.csv, checkpoints.csv       one row per run / per (run, checkpoint)
    selection.json                  every step of the selection procedure, with statistics
    summary.json                    everything above in one file
    REPORT.md                       the short written report

Scope: one instance, I1 (the Phnom Penh OSRM matrix). The conclusions apply to this
five-location instance and do not establish generalization to other road networks.

Comparison point: the BEST CANDIDATE of each run (record["exact"]["best_candidate"]; see
optimizer_simulator_benchmark_v2.candidate_points). The optimizer's native returned point is
reported as secondary information, never mixed into the primary comparison.

Optimizer decision (frozen in the configuration's selection_protocol, never from a graph),
on Stage B, Aer, p = 2, seeds 0-9: 10 paired blocks (one per seed) per optimizer.
    0. eligibility: no failed run, no non-finite energy, and P_1024(any valid tour) >= 0.99
       in at least 90 % of the runs.
    1. primary metric: log10 enrichment of exact P(optimal) over the uniform baseline.
       Friedman test across the eligible optimizers; a two-sided Wilcoxon signed-rank test
       for EVERY pair, Holm-corrected; median paired differences with seeded bootstrap 95 %
       intervals (10,000 resamples).
       An optimizer is SELECTED if it beats every other eligible optimizer with Holm-adjusted
       p < 0.05 and a median advantage larger than log10(1.10).
    2. otherwise, among the optimizers not significantly worse than the best-median one, the
       same rule on exact P(valid) enrichment, then on E[d | valid] / optimum (margin 0.01).
    3. otherwise NO WINNER: the report says the evidence does not distinguish them and lists
       the descriptive secondary metrics (wins per seed, worst seed, IQR, executions,
       checkpoints, run time). No tie-break order is applied.
Supporting evidence (never overrides the decision): the same procedure at p = 1, on the
Reference runs at p = 2, and at the native returned points; sampled route quality (sampled at
the best candidate, the same point as the exact metrics).

Simulator: Stage A must show equivalence (estimator values within 1e-8 relative; sampled
counts consistent with the exact distribution). Then the faster one by the median paired run-
time ratio (Stage B pairs: same optimizer, p, seed and start) if its bootstrap 95 % interval
excludes 1; otherwise lower peak memory (by > 10 %); otherwise Reference (fewer dependencies).

Times are wall-clock simulation times on the benchmark computer, not quantum hardware time.
"""

import csv
import io
import itertools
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
PRIMARY_POINT, NATIVE_POINT = "best_candidate", "returned"
SCOPE_NOTE = (
    "One instance only (I1, Phnom Penh OSRM matrix, 5 locations): the conclusions apply to "
    "this instance and do not establish generalization to other road networks."
)


# ----------------------------------------------------------------- metrics


def exact(r: dict, point: str = PRIMARY_POINT) -> dict:
    """Exact-distribution summary of a run at `point` ('best_candidate' or 'returned')."""
    return r["exact"][point]


def p_optimal(r: dict, point: str = PRIMARY_POINT) -> float:
    return exact(r, point)["p_optimal"]


def p_valid(r: dict, point: str = PRIMARY_POINT) -> float:
    return exact(r, point)["p_valid"]


def log_enrichment(r: dict, floor: float, point: str = PRIMARY_POINT) -> float:
    e = exact(r, point)
    return math.log10(max(e["p_optimal"], floor) / e["uniform_p_optimal"])


def log_valid_enrichment(r: dict, floor: float, point: str = PRIMARY_POINT) -> float:
    e = exact(r, point)
    return math.log10(max(e["p_valid"], floor) / e["uniform_p_valid"])


def distance_ratio(r: dict, point: str = PRIMARY_POINT) -> float:
    value = exact(r, point)["conditional_distance_ratio"]
    return math.inf if value is None else value


def any_valid(r: dict, shots: int, point: str = PRIMARY_POINT) -> float:
    return exact(r, point)["per_shot_budget"][str(shots)]["p_any_valid"]


def executions(r: dict) -> int:
    return r["counters"]["circuit_executions"]


def runtime(r: dict) -> float:
    return r["timing"]["qaoa_total_s"]


def _finite_energy(value) -> bool:
    return value is not None and math.isfinite(value)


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


def holm(pvalues: dict[Any, float]) -> dict[Any, float]:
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


def stage_b(records, p, simulator, optimizer=None):
    """Planned Stage B entries (records or placeholders) of one depth and simulator."""
    return [
        r
        for r in records
        if r["stage"] == "B"
        and r["p"] == p
        and r["simulator"] == simulator
        and r["variant"] in OPTIMIZERS
        and (optimizer is None or r["variant"] == optimizer)
    ]


def by_seed(runs, metric) -> dict[int, float]:
    return {r["seed"]: metric(r) for r in runs if r["status"] == "completed"}


# ------------------------------------------------------------ paired tests


def pairwise(
    values: dict[str, dict],
    candidates: list[str],
    higher_better: bool,
    margin,
    protocol,
) -> dict[str, Any]:
    """Every pair (a, b) of `candidates`: paired differences over the common seeds,
    Wilcoxon p, Holm-adjusted p, median difference and its bootstrap 95 % interval.
    Differences are oriented so that > 0 means `a` is better."""
    sign = 1.0 if higher_better else -1.0
    blocks = sorted(set.intersection(*(set(values[o]) for o in candidates)))
    medians = {o: _median([values[o][b] for b in blocks]) for o in candidates}
    pairs, raw = {}, {}
    for a, b in itertools.combinations(candidates, 2):
        diffs = [sign * (values[a][s] - values[b][s]) for s in blocks]
        finite = [d for d in diffs if math.isfinite(d)]
        key = f"{a} vs {b}"
        raw[key] = wilcoxon_p(finite) if finite else None
        lo, hi = bootstrap_median_ci(
            finite, protocol["bootstrap_resamples"], protocol["bootstrap_seed"]
        )
        pairs[key] = {
            "a": a,
            "b": b,
            "blocks": len(blocks),
            "median_difference_a_better": _median(finite),
            "difference_ci95": [lo, hi],
            "a_better_in_seeds": int(sum(d > 0 for d in diffs)),
            "b_better_in_seeds": int(sum(d < 0 for d in diffs)),
            "ties": int(sum(d == 0 for d in diffs)),
            "p": raw[key],
        }
    adjusted = holm({k: v for k, v in raw.items() if v is not None})
    for key, pair in pairs.items():
        pair["p_holm"] = adjusted.get(key)
        pair["significant"] = (
            pair["p_holm"] is not None and pair["p_holm"] < protocol["alpha"]
        )
        median = pair["median_difference_a_better"] or 0.0
        pair["beyond_margin"] = abs(median) > margin
        pair["winner"] = (
            (pair["a"] if median > 0 else pair["b"])
            if pair["significant"] and pair["beyond_margin"] and median != 0
            else None
        )
    return {"blocks": len(blocks), "medians": medians, "margin": margin, "pairs": pairs}


def _beats(result: dict, x: str, y: str) -> bool:
    for pair in result["pairs"].values():
        if {pair["a"], pair["b"]} == {x, y}:
            return pair["winner"] == x
    return False


def statistical_step(name, values, candidates, higher_better, margin, protocol):
    """One step: who (if anyone) beats every other candidate, and who stays in the top group."""
    result = pairwise(values, candidates, higher_better, margin, protocol)
    result["step"] = name
    result["friedman"] = friedman(values, candidates)
    sign = 1.0 if higher_better else -1.0
    present = [o for o in candidates if result["medians"][o] is not None]
    leader = (
        max(present, key=lambda o: sign * result["medians"][o]) if present else None
    )
    result["best_median"] = leader
    dominant = [
        o for o in candidates if all(_beats(result, o, q) for q in candidates if q != o)
    ]
    result["dominant"] = dominant[0] if len(dominant) == 1 else None
    result["top_group"] = [
        o for o in candidates if o == leader or not _beats(result, leader, o)
    ]
    return result


# ------------------------------------------------------------- selection


def select_optimizer(
    config: dict,
    records: list[dict],
    p: int = 2,
    simulator: str = AER,
    point: str = PRIMARY_POINT,
) -> dict[str, Any]:
    """The frozen procedure on Stage B (p, simulator), seeds as blocks, at `point`."""
    protocol = config["selection_protocol"]
    floor = protocol["log_floor"]
    shots = protocol["eligibility_shots"]
    runs = stage_b(records, p, simulator)
    trail: list[dict] = []
    result: dict[str, Any] = {
        "p": p,
        "simulator": simulator,
        "point": point,
        "planned_runs": len(runs),
        "steps": trail,
        "winner": None,
    }
    missing = [r["run_id"] for r in runs if r["status"] not in ("completed", "failed")]
    if missing or not runs:
        result.update(
            {
                "status": "incomplete",
                "reason": f"{len(missing)} planned runs are not completed (no decision "
                "on partial data)",
                "missing_runs": missing,
            }
        )
        return result

    eligibility = {}
    for o in OPTIMIZERS:
        mine = [r for r in runs if r["variant"] == o]
        done = completed(mine)
        fraction = (
            float(
                np.mean(
                    [
                        any_valid(r, shots, point)
                        >= protocol["eligibility_p_any_valid"]
                        for r in done
                    ]
                )
            )
            if done
            else 0.0
        )
        finite = all(
            _finite_energy(r["energies"]["returned"])
            and _finite_energy(r["energies"].get("best_candidate_exact"))
            for r in done
        )
        eligibility[o] = {
            "runs": len(mine),
            "failed": len(mine) - len(done),
            "fraction_meeting_validity_bar": fraction,
            "finite_energies": finite,
            "eligible": len(done) == len(mine)
            and finite
            and fraction >= protocol["eligibility_fraction"],
        }
    candidates = [o for o in OPTIMIZERS if eligibility[o]["eligible"]]
    trail.append({"step": "0 eligibility", "details": eligibility, "kept": candidates})
    if not candidates:
        result.update({"status": "no eligible optimizer"})
        return result
    if len(candidates) == 1:
        result.update(
            {
                "winner": candidates[0],
                "status": "selected",
                "decided_at": "0 eligibility (the only eligible optimizer)",
            }
        )
        return result

    def values_of(metric):
        return {
            o: by_seed([r for r in runs if r["variant"] == o], metric)
            for o in OPTIMIZERS
        }

    log_margin = math.log10(protocol["equivalence_ratio"])
    steps = (
        (
            "1 primary: exact P(optimal), log10 enrichment",
            values_of(lambda r: log_enrichment(r, floor, point)),
            True,
            log_margin,
        ),
        (
            "2 secondary: exact P(valid), log10 enrichment",
            values_of(lambda r: log_valid_enrichment(r, floor, point)),
            True,
            log_margin,
        ),
        (
            "3 secondary: E[distance | valid] / optimum",
            values_of(lambda r: distance_ratio(r, point)),
            False,
            protocol["distance_ratio_margin"],
        ),
    )
    group = list(candidates)
    for name, values, higher, margin in steps:
        if len(group) < 2:
            break
        step = statistical_step(name, values, group, higher, margin, protocol)
        trail.append(step)
        if step["dominant"]:
            result.update(
                {"winner": step["dominant"], "status": "selected", "decided_at": name}
            )
            return result
        if name.startswith("1 "):
            group = step["top_group"]  # not significantly worse than the best median
        if len(group) == 1:
            result.update(
                {"winner": group[0], "status": "selected", "decided_at": name}
            )
            return result
    result.update(
        {
            "status": "no statistically supported winner",
            "indistinguishable": group,
            "reason": "no optimizer beats every other one with Holm-adjusted p < "
            f"{protocol['alpha']} and an advantage beyond the equivalence margin; no "
            "tie-break order is applied",
        }
    )
    return result


def descriptive(records, p: int, simulator: str = AER, point=PRIMARY_POINT) -> dict:
    """Secondary descriptive metrics per optimizer (Stage B, one depth and simulator)."""
    runs = {o: completed(stage_b(records, p, simulator, o)) for o in OPTIMIZERS}
    seeds = sorted(
        set.intersection(*({r["seed"] for r in runs[o]} for o in OPTIMIZERS))
    )
    wins = dict.fromkeys(OPTIMIZERS, 0)
    for s in seeds:
        values = {
            o: next(p_optimal(r, point) for r in runs[o] if r["seed"] == s)
            for o in OPTIMIZERS
        }
        top = max(values.values())
        for o, v in values.items():
            if v == top:
                wins[o] += 1  # ties credit every tied optimizer
    out = {}
    for o in OPTIMIZERS:
        popt = [100 * p_optimal(r, point) for r in runs[o]]
        out[o] = {
            "runs": len(runs[o]),
            "seeds_with_highest_p_optimal": wins[o],
            "seeds_compared": len(seeds),
            "median_p_optimal_percent": _median(popt),
            "iqr_p_optimal_percent": None
            if not popt
            else _quantile(popt, 0.75) - _quantile(popt, 0.25),
            "worst_seed_p_optimal_percent": min(popt) if popt else None,
            "median_circuit_executions": _median([executions(r) for r in runs[o]]),
            "median_time_s": _median([runtime(r) for r in runs[o]]),
            "checkpoints_median_p_optimal_percent": {
                str(b): _median(
                    [
                        100 * c["p_optimal"]
                        for r in runs[o]
                        for c in r.get("checkpoints") or []
                        if c["budget"] == b and "p_optimal" in c
                    ]
                )
                for b in bench.CHECKPOINTS
            },
        }
    return out


# --------------------------------------------------------------- simulators


def _angles(r: dict, point: str = NATIVE_POINT) -> np.ndarray:
    params = r["final_params"][point]
    return np.array(params["betas"] + params["gammas"], dtype=float)


def simulator_analysis(
    config: dict, records: list[dict], stage_a: dict | None
) -> dict[str, Any]:
    protocol = config["selection_protocol"]
    done = {r["run_id"]: r for r in completed(records) if r["stage"] == "B"}
    pairs = []
    for r in done.values():
        if r["simulator"] != AER:
            continue
        other = done.get(r["run_id"].replace(f"_{AER}_", f"_{REFERENCE}_"))
        if other is None:
            continue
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
                "max_abs_angle_difference": float(
                    np.max(np.abs(_angles(r) - _angles(other)))
                ),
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
            phases = [r["timing"].get("phases_s") or {} for r in runs]
            row[simulator] = {
                "runs": len(runs),
                "median_qaoa_total_s": _median([runtime(r) for r in runs]),
                "median_optimizer_loop_s": _median(
                    [r["timing"]["optimizer_loop_s"] for r in runs]
                ),
                "median_estimator_s": _median(
                    [r["timing"]["estimator_s"] for r in runs]
                ),
                "median_sample_s": _median([x.get("sample_s") for x in phases]),
                "median_build_s": _median([x.get("build_s") for x in phases]),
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
            memory[row.get("simulator")] = (row.get("after") or {}).get(
                "peak_rss_bytes"
            )

    decision: dict[str, Any] = {"winner": None}
    planned_pairs = sum(
        1 for s in config["runs"] if s["stage"] == "B" and s["simulator"] == AER
    )
    if stage_a is None:
        decision["status"] = "undecided: Stage A has not been run"
    elif not (stage_a["passed"]["estimator"] and stage_a["passed"]["sampler"]):
        decision["status"] = "undecided: Stage A equivalence failed; investigate first"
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
        "planned_pairs": planned_pairs,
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
        rows.append(
            {
                "p": r["p"],
                "seed": r["seed"],
                "max_abs_angle_difference": float(
                    np.max(np.abs(_angles(r) - _angles(other)))
                ),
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
        for simulator in bench.SIMULATORS:
            wins = descriptive(records, p, simulator)
            for o in OPTIMIZERS:
                mine = stage_b(records, p, simulator, o)
                done = completed(mine)
                popt = [100 * p_optimal(r) for r in done]
                rows.append(
                    {
                        "p": p,
                        "simulator": SIMULATOR_LABELS[simulator],
                        "optimizer": o,
                        "runs_completed": f"{len(done)}/{len(mine)}",
                        "median_p_optimal_percent": _median(popt),
                        "p25_p_optimal_percent": _quantile(popt, 0.25),
                        "p75_p_optimal_percent": _quantile(popt, 0.75),
                        "worst_seed_p_optimal_percent": min(popt) if popt else None,
                        "runs_with_p_optimal_zero": sum(v == 0 for v in popt),
                        "runs_below_random_guess": sum(
                            p_optimal(r) < exact(r)["uniform_p_optimal"] for r in done
                        ),
                        "seeds_with_highest_p_optimal": wins[o][
                            "seeds_with_highest_p_optimal"
                        ],
                        "median_optimal_enrichment": _median(
                            [exact(r)["optimal_enrichment"] for r in done]
                        ),
                        "median_p_valid_percent": _median(
                            [100 * p_valid(r) for r in done]
                        ),
                        "median_distance_ratio": _median(
                            [distance_ratio(r) for r in done]
                        ),
                        f"fraction_p_any_valid_{shots}_ge_0.99": float(
                            np.mean([any_valid(r, shots) >= 0.99 for r in done])
                        )
                        if done
                        else None,
                        "median_p_optimal_returned_percent": _median(
                            [100 * p_optimal(r, NATIVE_POINT) for r in done]
                        ),
                        "median_sampled_valid_rate_percent": _median(
                            [r["sampled"]["valid_rate_percent"] for r in done]
                        ),
                        "sampled_found_optimum": sum(
                            bool(r["sampled"].get("found_optimum")) for r in done
                        ),
                        "median_circuit_executions": _median(
                            [executions(r) for r in done]
                        ),
                        "converged_fraction": float(
                            np.mean([r["termination"]["converged"] for r in done])
                        )
                        if done
                        else None,
                        "median_time_s": _median([runtime(r) for r in done]),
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
    ("simulator", "simulator"),
    ("optimizer", "optimizer"),
    ("runs_completed", "runs"),
    ("median_p_optimal_percent", "median exact P(optimal) %"),
    ("p25_p_optimal_percent", "25th pct %"),
    ("p75_p_optimal_percent", "75th pct %"),
    ("worst_seed_p_optimal_percent", "worst seed %"),
    ("runs_with_p_optimal_zero", "runs at 0"),
    ("seeds_with_highest_p_optimal", "seeds won"),
    ("median_optimal_enrichment", "× random guess"),
    ("median_p_valid_percent", "median exact P(valid) %"),
    ("median_distance_ratio", "E[d|valid]/optimum"),
    ("median_p_optimal_returned_percent", "returned point P(optimal) %"),
    ("median_circuit_executions", "executions"),
    ("median_time_s", "time per run s"),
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
            cand, native = exact(r, PRIMARY_POINT), exact(r, NATIVE_POINT)
            per = cand["per_shot_budget"].get("1024", {})
            counters = r["counters"]
            row.update(
                {
                    "termination": r["termination"]["label"],
                    "circuit_executions": executions(r),
                    "objective_evaluations": counters["objective_evaluations"],
                    "candidate_evaluations": counters.get("candidate_evaluations"),
                    "gradient_probe_evaluations": counters.get(
                        "gradient_probe_evaluations"
                    ),
                    "calibration_evaluations": counters.get("calibration_evaluations"),
                    "gradient_circuit_executions": counters.get(
                        "gradient_circuit_executions"
                    ),
                    "iterations": r["termination"]["iterations"],
                    "best_candidate_kind": (r.get("candidate_selection") or {}).get(
                        "kind"
                    ),
                    "exact_p_optimal": cand["p_optimal"],
                    "exact_p_valid": cand["p_valid"],
                    "optimal_enrichment": cand["optimal_enrichment"],
                    "conditional_distance_ratio": cand["conditional_distance_ratio"],
                    "p_any_valid_1024": per.get("p_any_valid"),
                    "p_optimum_found_1024": per.get("p_optimum_found"),
                    "expected_best_gap_1024_percent": per.get(
                        "expected_best_gap_percent"
                    ),
                    "returned_exact_p_optimal": native["p_optimal"],
                    "returned_exact_p_valid": native["p_valid"],
                    "energy_initial": r["energies"]["initial"],
                    "energy_best_candidate_judged": r["energies"].get(
                        "best_candidate_judged"
                    ),
                    "energy_best_candidate_exact": r["energies"].get(
                        "best_candidate_exact"
                    ),
                    "energy_returned": r["energies"]["returned"],
                    "energy_best_evaluated_incl_probes": r["energies"][
                        "best_evaluated"
                    ],
                    "sampled_at": r["sampled"].get("at", "returned"),
                    "sampled_valid_rate_percent": r["sampled"]["valid_rate_percent"],
                    "sampled_best_distance": r["sampled"]["best_distance"],
                    "sampled_gap_percent": r["sampled"]["optimality_gap_percent"],
                    "sampled_found_optimum": r["sampled"].get("found_optimum"),
                    "returned_sampled_valid_rate_percent": (
                        r.get("sampled_returned") or {}
                    ).get("valid_rate_percent"),
                    "returned_sampled_found_optimum": (
                        r.get("sampled_returned") or {}
                    ).get("found_optimum"),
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
                    "optimizer": r["variant"],
                    "simulator": r["simulator"],
                    "p": r["p"],
                    "seed": r["seed"],
                    "budget": c["budget"],
                    "reached": c.get("reached"),
                    "candidate_kind": c.get("candidate_kind"),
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
        "cases consistent with the exact distribution (Monte Carlo calibrated total "
        "variation and Hamming-weight chi-square, exact binomial test on valid shots; "
        "each at alpha = 1e-3)."
    )


def _decision_line(label: str, sel: dict) -> str:
    if sel["winner"]:
        return f"{label}: **{sel['winner']}** (decided at “{sel['decided_at']}”)"
    if sel["status"] == "no statistically supported winner":
        return (
            f"{label}: **no statistically supported winner**; indistinguishable: "
            f"{', '.join(sel['indistinguishable'])}"
        )
    return f"{label}: no decision ({sel.get('reason') or sel['status']})"


def _pair_lines(step: dict) -> list[str]:
    lines = []
    for key, pair in step["pairs"].items():
        lo, hi = pair["difference_ci95"]
        lines.append(
            f"  - {key}: median difference {_fmt(pair['median_difference_a_better'])} "
            f"(95 % CI {_fmt(lo)} to {_fmt(hi)}; > 0 favours {pair['a']}), {pair['a']} "
            f"better in {pair['a_better_in_seeds']} seeds, {pair['b']} in "
            f"{pair['b_better_in_seeds']}, ties {pair['ties']}; Wilcoxon p = "
            f"{_fmt(pair['p'], 4)}, Holm p = {_fmt(pair['p_holm'], 4)}"
        )
    return lines


def report_markdown(config, summary) -> str:
    sel = summary["selection"]
    opt = sel["primary"]
    sim = summary["simulators"]
    counts = summary["counts"]
    lines = [
        "# QAOA benchmark v2 — results",
        "",
        (
            f"Benchmark `{summary['benchmark']}` · configuration "
            f"`{config['config_fingerprint'][:12]}…` · {counts['completed']} of "
            f"{counts['planned']} planned runs completed ({counts['stage_b_completed']} of 120 "
            f"Stage B, {counts['stage_d_completed']} of 8 Stage D), {counts['failed']} failed, "
            f"{counts['pending']} pending."
        ),
        "",
        (
            f"**Scope.** {SCOPE_NOTE} Road distances from the OSRM demo server, OpenStreetMap "
            "data © OpenStreetMap contributors (ODbL). Times are simulation times on the "
            "benchmark computer, not quantum hardware times. Exact probabilities come from the "
            "simulated statevector (simulation only). The pilot is not part of these results."
        ),
        "",
        (
            "**Comparison point.** Every optimizer is compared at its *best candidate*: the "
            "actually evaluated candidate point with the lowest measured energy within the "
            "1,000-execution budget (COBYLA: every evaluated point; Adam: start and iterates, "
            "not its finite-difference probes; SPSA: start and iterates, each measured at its "
            "own parameters and charged to the budget, not its probe or calibration pairs). "
            "Exact probabilities, the final 8,192-shot sampling and the decoded route all refer "
            "to that point. The native returned point is reported separately (exact metrics and "
            "a second sampling)."
        ),
        "",
        "## Decision",
        "",
        "- " + _decision_line("Optimizer (p = 2, Aer, 10 seeds)", opt),
    ]
    decision = sim["decision"]
    if decision["winner"]:
        lines.append(
            f"- Simulator: **{SIMULATOR_LABELS[decision['winner']]}** — {decision['reason']} "
            f"(median Reference/Aer time ratio "
            f"{_fmt(decision['median_ratio_reference_over_aer'], 2)}, 95 % CI "
            f"{_fmt(decision['ratio_ci95'][0], 2)}–{_fmt(decision['ratio_ci95'][1], 2)})."
        )
    else:
        lines.append(f"- Simulator: no decision — {decision['status']}.")
    lines += [
        "",
        "Primary statistics (log10 enrichment of exact P(optimal), seeds as blocks):",
        "",
    ]
    primary_step = next((s for s in opt["steps"] if s["step"].startswith("1 ")), None)
    if primary_step:
        fr = primary_step["friedman"]
        lines.append(
            f"- Friedman test: statistic {_fmt(fr['statistic'])}, p = {_fmt(fr['p'], 4)} "
            f"({fr['blocks']} seeds)."
        )
        lines.append("- Pairwise Wilcoxon signed-rank tests, Holm-corrected:")
        lines += _pair_lines(primary_step)
    lines += [
        "",
        (
            "With 10 seeds the smallest possible two-sided Wilcoxon p-value is about 0.002, so "
            "only consistent differences across nearly all seeds can be significant."
        ),
        "",
        "Supporting evidence (does not override the decision):",
        "",
        "- " + _decision_line("Same procedure at p = 1 (Aer)", sel["p1"]),
        "- "
        + _decision_line("Same procedure on Reference (p = 2)", sel["reference_p2"]),
        "- "
        + _decision_line(
            "Same procedure at the native returned points (p = 2, Aer)",
            sel["returned_p2"],
        ),
        "",
        "The full trail of every step, with test statistics, is in `selection.json`.",
        "",
        "## Optimizers",
        "",
        markdown_table(summary["optimizer_table"], OPTIMIZER_COLUMNS),
        "",
        (
            "Exact metrics at the best candidate unless marked “returned point”. “× random "
            "guess” = exact P(optimal) divided by the probability of guessing the optimum "
            "uniformly. “Seeds won” counts the seeds where an optimizer had the highest "
            "P(optimal) (ties credit each tied optimizer)."
        ),
        "",
        "![Optimizer performance](figures/1_optimizer_performance.png)",
        "",
        "![Optimization convergence](figures/2_optimization_convergence.png)",
        "",
        "## Simulators",
        "",
        markdown_table(summary["simulator_table"], SIMULATOR_COLUMNS),
        "",
        _stage_a_text(sim),
        "",
        (
            f"Paired Stage B runs whose final angles differ by more than 1e-6 between the "
            f"simulators: {sim['divergent_pairs']} of {len(sim['pairs'])} (floating-point path "
            "divergence; counts are never compared because the samplers use different random "
            "generators)."
        ),
        "",
        "![Simulator runtime](figures/3_simulator_runtime.png)",
        "",
        "## p = 1 versus p = 2 (Aer)",
        "",
    ]
    for row in summary["depth_comparison"]:
        lines.append(
            f"- {row['optimizer']}: median exact P(optimal) {_fmt(row['median_p1_percent'], 4)} % "
            f"(p = 1) vs {_fmt(row['median_p2_percent'], 4)} % (p = 2); p = 2 higher in "
            f"{row['p2_better_seeds']} of {row['seeds']} seeds, Wilcoxon p = {_fmt(row['p'], 4)}."
        )
    lines += ["", "## Consistency across seeds (p = 2, Aer)", ""]
    for o, d in summary["descriptive_p2"].items():
        cps = ", ".join(
            f"{b}: {_fmt(v, 4)} %"
            for b, v in d["checkpoints_median_p_optimal_percent"].items()
        )
        lines.append(
            f"- {o}: highest P(optimal) in {d['seeds_with_highest_p_optimal']} of "
            f"{d['seeds_compared']} seeds; worst seed {_fmt(d['worst_seed_p_optimal_percent'], 4)} %, "
            f"IQR {_fmt(d['iqr_p_optimal_percent'], 4)} points; median best-so-far at "
            f"checkpoints {cps}."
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
        f"- {SCOPE_NOTE}",
        (
            "- 10 seeds per comparison: modest statistical power; non-significant differences "
            "are not evidence of equivalence."
        ),
        "- One computer, sequential runs: absolute times do not transfer to other machines.",
        "- Noise-free simulation only; a noisy device could change the ranking.",
        "- Default optimizer settings (pre-registered, not tuned).",
        (
            "- The best candidate is chosen by its measured (noise-free) energy, not by P(optimal); "
            "a lower energy does not guarantee a higher P(optimal)."
        ),
        (
            "- SPSA pays one extra execution per step to measure its iterate, so it takes fewer "
            "steps (329) within the budget than it would without that measurement."
        ),
        "",
    ]
    return "\n".join(lines)


def _notes(config, records, summary) -> list[str]:
    notes = []
    failed = [r["run_id"] for r in records if r["status"] == "failed"]
    if failed:
        notes.append(
            f"{len(failed)} runs failed: {', '.join(failed[:10])}"
            f"{' …' if len(failed) > 10 else ''}."
        )
    pending = [
        r["run_id"] for r in records if r["status"] not in ("completed", "failed")
    ]
    if pending:
        notes.append(
            f"{len(pending)} planned runs are not completed; results are partial."
        )
    main = [r for r in completed(records) if r["stage"] == "B"]
    zero = [r["run_id"] for r in main if p_optimal(r) == 0]
    if zero:
        notes.append(
            f"{len(zero)} Stage B runs have exact P(optimal) = 0 at the best candidate; they "
            "are kept in every table, test and graph (log-scale values use a floor of "
            f"{config['selection_protocol']['log_floor']:g})."
        )
    below = [r["run_id"] for r in main if p_optimal(r) < exact(r)["uniform_p_optimal"]]
    if below:
        notes.append(f"{len(below)} Stage B runs ended below random guessing.")
    worse = [r["run_id"] for r in main if p_optimal(r, NATIVE_POINT) < p_optimal(r)]
    if worse:
        notes.append(
            f"{len(worse)} Stage B runs returned a point with lower P(optimal) than their "
            "best candidate."
        )
    primary, p1 = (
        summary["selection"]["primary"]["winner"],
        summary["selection"]["p1"]["winner"],
    )
    ref = summary["selection"]["reference_p2"]["winner"]
    native = summary["selection"]["returned_p2"]["winner"]
    if p1 != primary:
        notes.append(
            f"p = 1 gives {p1 or 'no winner'}; p = 2 gives {primary or 'no winner'} (p = 2 decides)."
        )
    if ref != primary:
        notes.append(
            f"Reference runs give {ref or 'no winner'}; Aer runs give {primary or 'no winner'}."
        )
    if native != primary:
        notes.append(
            f"At the native returned points the procedure gives {native or 'no winner'} "
            f"instead of {primary or 'no winner'}."
        )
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
    check = summary.get("checkpoint_check", "not run")
    base = (
        "Checkpoints 100–500 are read from the 1,000-execution runs, which assumes an "
        "optimizer's first evaluations do not depend on the budget (verified for COBYLA by "
        "the pilot, first 100 evaluations)."
    )
    if check == "passed":
        notes.append(
            base
            + " The I1 checkpoint check (Aer, seed 0, budgets 100 vs 250, all three "
            "optimizers, p = 1 and 2) passed."
        )
    else:
        notes.append(
            base
            + f" The I1 checkpoint check is {check}: for SPSA and Adam the assumption "
            "rests on the code and on toy-problem tests only, so Figure 2 and the checkpoint "
            "medians are provisional. Run `checkpoint-check` before interpreting them."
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
            f"{directory} is a {config.get('kind')} directory; only a benchmark is analyzed "
            "(the pilot is never used for selection)."
        )
    stage_a = None
    if layout.stage_a_file.exists():
        stored = read_json(layout.stage_a_file)
        if (
            bench.is_sealed(stored)
            and stored.get("config_fingerprint") == config["config_fingerprint"]
        ):
            stage_a = stored

    selection = {
        "primary": select_optimizer(config, records, 2, AER),
        "p1": select_optimizer(config, records, 1, AER),
        "reference_p2": select_optimizer(config, records, 2, REFERENCE),
        "returned_p2": select_optimizer(config, records, 2, AER, NATIVE_POINT),
    }
    sims = simulator_analysis(config, records, stage_a)

    depth_comparison = []
    for o in OPTIMIZERS:
        v1 = by_seed(stage_b(records, 1, AER, o), p_optimal)
        v2 = by_seed(stage_b(records, 2, AER, o), p_optimal)
        seeds = sorted(set(v1) & set(v2))
        diffs = [v2[s] - v1[s] for s in seeds]
        depth_comparison.append(
            {
                "optimizer": o,
                "seeds": len(seeds),
                "median_p1_percent": _median([100 * v1[s] for s in seeds]),
                "median_p2_percent": _median([100 * v2[s] for s in seeds]),
                "p2_better_seeds": int(sum(d > 0 for d in diffs)),
                "p": wilcoxon_p(diffs),
            }
        )

    summary: dict[str, Any] = {
        "schema": bench.SCHEMA,
        "benchmark": directory.name,
        "config_fingerprint": config["config_fingerprint"],
        "scope": SCOPE_NOTE,
        "comparison_point": PRIMARY_POINT,
        "counts": {
            "planned": len(records),
            "completed": sum(r["status"] == "completed" for r in records),
            "failed": sum(r["status"] == "failed" for r in records),
            "pending": sum(r["status"] not in ("completed", "failed") for r in records),
            "stage_b_completed": sum(
                r["status"] == "completed" and r["stage"] == "B" for r in records
            ),
            "stage_d_completed": sum(
                r["status"] == "completed" and r["stage"] == "D" for r in records
            ),
        },
        "selection": selection,
        "descriptive_p2": descriptive(records, 2, AER),
        "descriptive_p1": descriptive(records, 1, AER),
        "depth_comparison": depth_comparison,
        "simulators": sims,
        "stage_d": stage_d_analysis(records),
        "optimizer_table": optimizer_table(config, records),
    }
    summary["simulator_table"] = simulator_table(sims)
    summary["checkpoint_check"] = bench.checkpoint_check_status(directory, config)
    summary["notes"] = _notes(config, records, summary)
    summary["decision"] = {
        "optimizer": selection["primary"]["winner"],
        "optimizer_status": selection["primary"]["status"],
        "optimizer_decided_at": selection["primary"].get("decided_at"),
        "simulator": sims["decision"]["winner"],
        "simulator_status": sims["decision"]["status"],
        "scope": SCOPE_NOTE,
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
        out / "selection.json",
        {"optimizer": selection, "simulator": sims["decision"], "scope": SCOPE_NOTE},
    )
    summary["figures"] = write_figures(layout.figures, config, records)
    atomic_write_json(out / "summary.json", summary)
    atomic_write_text(out / "REPORT.md", report_markdown(config, summary))
    return summary
