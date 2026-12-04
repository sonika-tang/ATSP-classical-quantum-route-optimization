"""Deployment optimizer selection for the web application (Phase 7), computed from a completed
QAOA benchmark v2 directory WITHOUT re-running any QAOA optimization.

This is an engineering decision, separate from the benchmark's own pre-registered selection
(analysis/selection.json, which found no eligible optimizer under its 1,024-shot validity bar
and stays unchanged). It answers a different question: which optimizer should the application
use when QAOA, like Grover, measures 4,096 shots?

Data: the 30 Stage B records of instance I1 (Phnom Penh OSRM matrix), Aer, p = 2, seeds 0-9,
one per optimizer (COBYLA, SPSA, Adam). Every record is loaded through the benchmark's own
loader (bench.load_run), which checks its seal, the configuration fingerprint and the hash of
its raw counts. The inputs are the FULL-PRECISION exact probabilities stored in each record at
the best evaluated candidate (exact.best_candidate.p_valid / p_optimal; p_optimal sums every
tour tied for the optimum). Rounded console output and sampled counts are never used.

4,096-shot probabilities (calculated, not sampled):

    P_4096(any valid)       = 1 - (1 - P(valid))^4096
    P_4096(optimal found)   = 1 - (1 - P(optimal))^4096

computed as -expm1(S * log1p(-p)) (p_at_least_one), which is accurate for tiny p and for
results close to 1. They are the probabilities that one 4,096-shot measurement of that state
contains at least one valid / optimal tour; they are NOT counts from a 4,096-shot run. The
benchmark's actual 8,192-shot samples are copied next to them, labelled as such.

Rule (Phase 7):
    1 reliability   all 10 runs completed, every metric finite, and
                    P_4096(any valid) >= 0.99 in at least 9 of the 10 seeds -> eligible
    2 quality       mean, median and worst-seed P_4096(optimal found)
    3 efficiency    median optimizer runtime, median circuit executions, their spread
    4 decision      among eligible optimizers: the one that leads on at least two of the
                    three quality measures (ties credit every tied optimizer); if that does
                    not single one out, the lower median runtime, then the lower median
                    circuit executions decide. If none is eligible, the same ordering gives
                    a practical ranking and NO optimizer is reported as eligible.
The "two of three" aggregation in step 4 was written down for this deployment decision after
the benchmark data existed (the Phase 7 brief asks for "the best balance" without fixing an
aggregation); it is a stated engineering rule, not a pre-registered statistical test, and no
statistical superiority is claimed from 10 seeds.

The benchmark directory is read only. The one file written is
analysis/deployment_selection.json; analysis/DEPLOYMENT_RECOMMENDATION.md is a hand-written
document and is never generated or overwritten here.

    python -m atsp.experiments.deployment_selection DIR           # (re)write the JSON
    python -m atsp.experiments.deployment_selection DIR --check   # compare, write nothing
"""

import argparse
import json
import math
import operator
import statistics
from pathlib import Path
from typing import Any

from atsp.experiments import optimizer_simulator_benchmark_v2 as bench
from atsp.experiments.optimizer_simulator_benchmark import atomic_write_json, read_json

SCHEMA = "atsp.qaoa.deployment_selection/1"
DEPLOYMENT_SHOTS = 4_096  # the same number of measurement shots as Grover in the application
STAGE, INSTANCE, SIMULATOR, DEPTH = "B", "I1", "aer", 2
OPTIMIZERS = ("COBYLA", "SPSA", "ADAM")
SEEDS = tuple(range(10))
POINT = "best_candidate"
RELIABILITY_THRESHOLD = 0.99
RELIABILITY_MIN_SEEDS = 9
QUALITY_MEASURES = ("mean", "median", "worst")
PROBABILITY_SLACK = 1e-12  # stored probabilities may exceed [0, 1] by rounding only
CROSS_CHECK_TOLERANCE = 1e-12  # vs the benchmark's own stored 4,096-shot values

JSON_NAME = "deployment_selection.json"
REPORT_NAME = "DEPLOYMENT_RECOMMENDATION.md"
ORIGINAL_CONCLUSION = "No optimizer met the original predefined eligibility threshold."
SELECTED, NONE_ELIGIBLE = "selected", "no optimizer meets the reliability condition"

APPLICATION = {
    "optimizer": "ADAM",
    "gradient": "finite_difference",
    "simulator": SIMULATOR,
    "p": DEPTH,
    "measurement_shots": DEPLOYMENT_SHOTS,
    "circuit_execution_budget": 1_000,
    "restarts": 1,
    "measurement_point": POINT,
}


# ------------------------------------------------------------------ probabilities


def p_at_least_one(p: float, shots: int) -> float:
    """1 - (1 - p)^shots: the probability that `shots` independent shots, each a success with
    probability p, contain at least one success.

    Computed as -expm1(shots * log1p(-p)): log1p keeps tiny p exact and expm1 keeps a tiny
    result exact, so neither end loses precision. p = 0 gives exactly 0 (an outcome that cannot
    occur is never found), p = 1 gives 1 for shots >= 1, and shots = 0 gives 0. Raises
    ValueError for a non-finite p, a p outside [0, 1] (beyond rounding slack) or negative shots.
    """
    shots = operator.index(shots)
    if shots < 0:
        raise ValueError(f"shots must be >= 0, got {shots}.")
    p = float(p)
    if not math.isfinite(p):
        raise ValueError(f"probability must be finite, got {p}.")
    if p < -PROBABILITY_SLACK or p > 1 + PROBABILITY_SLACK:
        raise ValueError(f"probability must be in [0, 1], got {p}.")
    p = min(max(p, 0.0), 1.0)
    if shots == 0 or p == 0.0:
        return 0.0
    if p == 1.0:
        return 1.0
    return -math.expm1(shots * math.log1p(-p))


# ------------------------------------------------------------------ per seed


def _finite(*values) -> bool:
    return all(
        isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v)
        for v in values
    )


def seed_metrics(record: dict) -> dict[str, Any]:
    """Deployment metrics of one Stage B run, from its full-precision exact probabilities at
    the best evaluated candidate. A run that did not complete gets completed = False and
    None metrics (it can never count towards reliability)."""
    row: dict[str, Any] = {
        "run_id": record.get("run_id"),
        "seed": record.get("seed"),
        "status": record.get("status"),
    }
    if record.get("status") != "completed":
        return {
            **row,
            "completed": False,
            "finite": False,
            "meets_reliability": False,
            "exact_p_valid": None,
            "exact_p_optimal": None,
            "p4096_any_valid": None,
            "p4096_optimal_found": None,
        }
    exact = record["exact"]
    if exact.get("primary") != POINT:
        raise ValueError(
            f"{row['run_id']}: exact.primary is {exact.get('primary')!r}, not {POINT!r}."
        )
    candidate = exact[POINT]
    p_valid, p_optimal = candidate["p_valid"], candidate["p_optimal"]
    counters, timing = record["counters"], record["timing"]
    energy = record["energies"]["best_candidate_judged"]
    runtime = timing["optimizer_loop_s"]
    finite = _finite(p_valid, p_optimal, energy, runtime)
    any_valid = p_at_least_one(p_valid, DEPLOYMENT_SHOTS) if finite else None
    optimal = p_at_least_one(p_optimal, DEPLOYMENT_SHOTS) if finite else None
    stored = candidate.get("per_shot_budget", {}).get(str(DEPLOYMENT_SHOTS), {})
    sampled = record["sampled"]
    return {
        **row,
        "completed": True,
        "finite": finite,
        "meets_reliability": bool(finite and any_valid >= RELIABILITY_THRESHOLD),
        "point": POINT,
        "exact_p_valid": p_valid,
        "exact_p_optimal": p_optimal,
        "num_optimal_tours": candidate["num_optimal_tours"],
        "p4096_any_valid": any_valid,
        "p4096_optimal_found": optimal,
        "benchmark_stored_4096": {
            "p_any_valid": stored.get("p_any_valid"),
            "p_optimum_found": stored.get("p_optimum_found"),
            "note": "computed by the benchmark as 1 - exp(S log1p(-p)); cross-check only",
        },
        "best_candidate_energy": energy,
        "circuit_executions": counters["circuit_executions"],
        "objective_evaluations": counters["objective_evaluations"],
        "budget": counters["budget"],
        "termination": record["termination"]["label"],
        "optimizer_runtime_s": runtime,
        "actual_8192_shot_sample": {
            "shots": record["shots"],
            "at": sampled.get("at"),
            "valid_rate_percent": sampled["valid_rate_percent"],
            "optimal_hit_rate": sampled["optimal_hit_rate"],
            "found_optimum": sampled["found_optimum"],
            "note": "actual sampled counts of the benchmark run (8,192 shots), not a "
            "4,096-shot measurement",
        },
    }


# ------------------------------------------------------------------ per optimizer


def _spread(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"median": None, "min": None, "max": None, "stdev": None}
    return {
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
        "stdev": statistics.pstdev(values),
    }


def optimizer_summary(rows: list[dict]) -> dict[str, Any]:
    """Step 1 (reliability) and the step 2 / 3 numbers of one optimizer's runs."""
    completed = [r for r in rows if r["completed"]]
    usable = [r for r in completed if r["finite"]]
    seeds = sorted(r["seed"] for r in rows)
    all_completed = seeds == list(SEEDS) and len(completed) == len(SEEDS)
    all_finite = all_completed and len(usable) == len(SEEDS)
    meeting = sum(1 for r in rows if r["meets_reliability"])
    optimal = [r["p4096_optimal_found"] for r in usable]
    any_valid = [r["p4096_any_valid"] for r in usable]
    runtimes = [r["optimizer_runtime_s"] for r in usable]
    executions = [r["circuit_executions"] for r in usable]
    return {
        "runs": len(rows),
        "completed": len(completed),
        "all_completed": all_completed,
        "all_metrics_finite": all_finite,
        "seeds_meeting_reliability": meeting,
        "seeds_failing_reliability": sorted(
            r["seed"] for r in rows if not r["meets_reliability"]
        ),
        "eligible": bool(all_finite and meeting >= RELIABILITY_MIN_SEEDS),
        "p4096_any_valid": {
            "min": min(any_valid) if any_valid else None,
            "median": statistics.median(any_valid) if any_valid else None,
        },
        "p4096_optimal_found": {
            "mean": statistics.fmean(optimal) if optimal else None,
            "median": statistics.median(optimal) if optimal else None,
            "worst": min(optimal) if optimal else None,
            "best": max(optimal) if optimal else None,
        },
        "optimizer_runtime_s": _spread(runtimes),
        "circuit_executions": _spread([float(e) for e in executions]),
        "terminations": {
            label: sum(1 for r in usable if r["termination"] == label)
            for label in sorted({r["termination"] for r in usable})
        },
    }


def rank(summaries: dict[str, dict], pool: list[str]) -> list[dict[str, Any]]:
    """Step 4 ordering of `pool`: quality leads first (a lead on mean, median or worst-seed
    P_4096(optimal found); every optimizer tied for the best value gets the lead), then the
    lower median runtime, then the lower median circuit executions."""
    leads: dict[str, list[str]] = {name: [] for name in pool}
    for measure in QUALITY_MEASURES:
        values = {
            n: summaries[n]["p4096_optimal_found"][measure]
            for n in pool
            if summaries[n]["p4096_optimal_found"][measure] is not None
        }
        if not values:
            continue
        best = max(values.values())
        for name, value in values.items():
            if value == best:
                leads[name].append(measure)

    def key(name: str):
        runtime = summaries[name]["optimizer_runtime_s"]["median"]
        executions = summaries[name]["circuit_executions"]["median"]
        return (
            -len(leads[name]),
            math.inf if runtime is None else runtime,
            math.inf if executions is None else executions,
            OPTIMIZERS.index(name),
        )

    return [
        {"optimizer": name, "quality_leads": leads[name]}
        for name in sorted(pool, key=key)
    ]


def decide(summaries: dict[str, dict]) -> dict[str, Any]:
    """Steps 1-4: the selected optimizer, or None with a practical ranking."""
    eligible = [n for n in OPTIMIZERS if summaries[n]["eligible"]]
    if eligible:
        ranking = rank(summaries, eligible)
        return {
            "status": SELECTED,
            "eligible": eligible,
            "selected": ranking[0]["optimizer"],
            "ranking_of_eligible": ranking,
            "practical_ranking_all": rank(summaries, list(OPTIMIZERS)),
            "strongest_engineering_candidate": ranking[0]["optimizer"],
        }
    ranking = rank(summaries, list(OPTIMIZERS))
    return {
        "status": NONE_ELIGIBLE,
        "eligible": [],
        "selected": None,
        "ranking_of_eligible": [],
        "practical_ranking_all": ranking,
        "strongest_engineering_candidate": ranking[0]["optimizer"],
    }


# ------------------------------------------------------------------ the benchmark


def _check_config(config: dict) -> None:
    body = {
        k: v for k, v in config.items() if k not in ("config_fingerprint", "created_at")
    }
    if bench.fingerprint(body) != config.get("config_fingerprint"):
        raise RuntimeError("experiment_config.json was modified after creation.")


def deployment_specs(config: dict) -> dict[str, list[dict]]:
    """The planned Stage B runs of the deployment comparison, per optimizer, by seed."""
    specs: dict[str, list[dict]] = {name: [] for name in OPTIMIZERS}
    for spec in config["runs"]:
        if (
            spec["stage"] == STAGE
            and spec["instance"] == INSTANCE
            and spec["simulator"] == SIMULATOR
            and spec["p"] == DEPTH
            and spec["optimizer"] in specs
        ):
            specs[spec["optimizer"]].append(spec)
    for name, items in specs.items():
        items.sort(key=lambda s: s["seed"])
        if [s["seed"] for s in items] != list(SEEDS):
            raise RuntimeError(
                f"{name}: planned seeds {[s['seed'] for s in items]}, expected {list(SEEDS)}."
            )
    return specs


def original_selection(directory: Path) -> dict[str, Any]:
    """The benchmark's own (unchanged) primary selection, summarized."""
    selection = read_json(bench.Layout(directory).analysis / "selection.json")
    primary = selection["optimizer"]["primary"]
    details = primary["steps"][0]["details"]
    return {
        "file": "analysis/selection.json",
        "status": primary["status"],
        "winner": primary["winner"],
        "conclusion": ORIGINAL_CONCLUSION if primary["winner"] is None else None,
        "fraction_meeting_validity_bar": {
            name: details[name]["fraction_meeting_validity_bar"] for name in details
        },
        "simulator": selection["simulator"]["winner"],
    }


def build_selection(directory: Path) -> dict[str, Any]:
    """The full deployment selection document (nothing is written)."""
    directory = Path(directory)
    config = bench.load_config(directory)
    _check_config(config)
    fp = config["config_fingerprint"]
    protocol = config["selection_protocol"]
    rows: dict[str, list[dict]] = {}
    for name, specs in deployment_specs(config).items():
        rows[name] = []
        for spec in specs:
            state, record = bench.load_run(directory, spec["run_id"], fp)
            rows[name].append(seed_metrics(record or {**spec, "status": state}))
    summaries = {name: optimizer_summary(rows[name]) for name in OPTIMIZERS}
    decision = decide(summaries)
    differences = [
        abs(r[f"p4096_{k}"] - r["benchmark_stored_4096"][s])
        for name in OPTIMIZERS
        for r in rows[name]
        if r["finite"]
        for k, s in (("any_valid", "p_any_valid"), ("optimal_found", "p_optimum_found"))
        if r["benchmark_stored_4096"][s] is not None
    ]
    instance = config["instances"][INSTANCE]
    return {
        "schema": SCHEMA,
        "kind": "deployment selection (engineering decision, separate from the benchmark "
        "selection)",
        "benchmark": {
            "directory": f"results/qaoa_benchmark_v2/{directory.name}",
            "config_fingerprint": fp,
            "created_at": config["created_at"],
            "measurement_shots": config["shots"],
            "circuit_execution_budget": config["budget"]["circuit_executions_per_run"],
            "optimizer_settings": {n: config["optimizers"][n] for n in OPTIMIZERS},
            "original_eligibility": protocol["eligibility"],
        },
        "dataset": {
            "instance": INSTANCE,
            "description": instance["description"],
            "locations": instance["locations"],
            "matrix_sha256": instance["sha256"],
            "optimal_route": instance["optimal_route"],
            "optimal_distance_km": instance["optimal_distance"],
            "num_optimal_tours": instance["num_optimal_tours"],
            "runs_used": f"Stage {STAGE}, {SIMULATOR}, p = {DEPTH}, seeds "
            f"{SEEDS[0]}-{SEEDS[-1]}, {', '.join(OPTIMIZERS)} "
            f"({len(SEEDS) * len(OPTIMIZERS)} runs)",
            "point": f"{POINT}: the evaluated candidate with the lowest measured energy",
            "inputs": "exact.best_candidate.p_valid and p_optimal (full precision; "
            "p_optimal includes every tied optimal tour)",
        },
        "original_selection": original_selection(directory),
        "criteria": {
            "measurement_shots": DEPLOYMENT_SHOTS,
            "formula": {
                "p4096_any_valid": "1 - (1 - P(valid))^4096",
                "p4096_optimal_found": "1 - (1 - P(optimal))^4096",
                "computed_as": "-expm1(4096 * log1p(-p))",
                "nature": "calculated from exact statevector probabilities (simulation "
                "only); not sampled counts",
            },
            "step_1_reliability": f"all {len(SEEDS)} runs completed, all metrics finite, "
            f"and P_4096(any valid) >= {RELIABILITY_THRESHOLD} in at least "
            f"{RELIABILITY_MIN_SEEDS} of {len(SEEDS)} seeds",
            "step_2_quality": "mean, median and worst-seed P_4096(optimal found)",
            "step_3_efficiency": "median optimizer runtime (optimizer loop wall clock on "
            "the benchmark machine), median circuit executions, spread across seeds",
            "step_4_decision": "among eligible optimizers, the one leading on at least two "
            "of the three quality measures; otherwise lower median runtime, then lower "
            "median circuit executions. With no eligible optimizer the same ordering gives a "
            "practical ranking and nothing is reported as eligible.",
            "rule_status": "the step-4 aggregation was fixed for this deployment decision "
            "after the benchmark data existed; it is an engineering rule, not a "
            "pre-registered statistical test",
        },
        "per_seed": rows,
        "summary": summaries,
        "decision": decision,
        "cross_check": {
            "max_abs_difference_vs_benchmark_stored_4096": max(differences)
            if differences
            else None,
            "tolerance": CROSS_CHECK_TOLERANCE,
            "agrees": bool(differences)
            and max(differences) <= CROSS_CHECK_TOLERANCE,
        },
        "application": {
            **APPLICATION,
            "matches_selection": decision["selected"] == APPLICATION["optimizer"],
            "grover_measurement_shots": DEPLOYMENT_SHOTS,
        },
        "rationale": rationale(summaries, decision),
        "limitations": LIMITATIONS,
    }


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def rationale(summaries: dict[str, dict], decision: dict) -> list[str]:
    lines = []
    for name in OPTIMIZERS:
        s = summaries[name]
        q = s["p4096_optimal_found"]
        lines.append(
            f"{name}: P_4096(any valid) >= {RELIABILITY_THRESHOLD} in "
            f"{s['seeds_meeting_reliability']}/{len(SEEDS)} seeds "
            f"({'eligible' if s['eligible'] else 'not eligible'}); P_4096(optimal found) "
            f"mean {_fmt(q['mean'])}, median {_fmt(q['median'])}, worst {_fmt(q['worst'])}; "
            f"median optimizer runtime {_fmt(s['optimizer_runtime_s']['median'])} s, median "
            f"circuit executions {s['circuit_executions']['median']}."
        )
    if decision["status"] == SELECTED:
        top = decision["ranking_of_eligible"][0]
        lines.append(
            f"Selected {decision['selected']}: eligible, and leads on "
            f"{', '.join(top['quality_leads']) or 'no quality measure'} among the eligible "
            "optimizers (step 4)."
        )
    else:
        lines.append(
            "No optimizer meets the reliability condition; the strongest engineering "
            f"candidate by the practical ranking is {decision['strongest_engineering_candidate']}, "
            "which did NOT pass the eligibility condition."
        )
    lines.append(
        "Descriptive comparison of 10 seeds per optimizer; no statistical test was run "
        "and no statistical superiority is claimed."
    )
    return lines


LIMITATIONS = [
    "One instance only (I1, five Phnom Penh locations, 16 qubits): the findings do not "
    "establish behaviour on other matrices, other numbers of locations or other road networks.",
    "The 4,096-shot probabilities are calculated from exact statevector probabilities (noise-"
    "free simulation); real hardware or a different shot count would give different values, "
    "and a single 4,096-shot run is one random draw from these probabilities.",
    "Ten seeds per optimizer; the comparison is descriptive and the step-4 aggregation was "
    "chosen after the data existed.",
    "Optimizers were run with untuned default settings and one start per seed; a different "
    "learning rate, start or budget could change the ranking.",
    "Runtimes are wall-clock times of the benchmark machine's simulator, not quantum hardware "
    "time; Adam evaluates its finite-difference probes in batched estimator calls, which "
    "favours it in wall clock over one-point-at-a-time COBYLA calls.",
    "The application's matrices change with the user's locations; the deployment choice "
    "is transferred to them without evidence that it remains the best choice.",
]


# ------------------------------------------------------------------ output


def output_path(directory: Path) -> Path:
    return bench.Layout(Path(directory)).analysis / JSON_NAME


def write_selection(directory: Path) -> Path:
    """(Re)write analysis/deployment_selection.json; nothing else is touched."""
    document = build_selection(directory)
    path = output_path(directory)
    atomic_write_json(path, document)
    return path


def check_selection(directory: Path) -> dict[str, Any]:
    """Compare the stored JSON with a fresh computation (writes nothing)."""
    fresh = build_selection(directory)
    path = output_path(directory)
    if not path.exists():
        return {"exists": False, "matches": False}
    stored = read_json(path)
    same_decision = stored.get("decision") == json.loads(
        json.dumps(fresh["decision"])
    )
    worst = 0.0
    for name in OPTIMIZERS:
        for old, new in zip(
            stored["per_seed"][name], fresh["per_seed"][name], strict=True
        ):
            for key in ("p4096_any_valid", "p4096_optimal_found"):
                if (old[key] is None) != (new[key] is None):
                    worst = math.inf
                elif new[key] is not None:
                    worst = max(worst, abs(old[key] - new[key]))
    return {
        "exists": True,
        "same_decision": same_decision,
        "max_abs_probability_difference": worst,
        "matches": same_decision and worst <= CROSS_CHECK_TOLERANCE,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", help="benchmark directory, or 'latest'")
    parser.add_argument(
        "--check", action="store_true", help="compare with the stored JSON; write nothing"
    )
    args = parser.parse_args(argv)
    directory = bench._resolve(args.directory)
    if args.check:
        print(json.dumps(check_selection(directory), indent=2))
        return
    path = write_selection(directory)
    decision = read_json(path)["decision"]
    print(json.dumps({"written": str(path), **decision}, indent=2))


if __name__ == "__main__":
    main()
