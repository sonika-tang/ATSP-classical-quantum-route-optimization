"""The distance matrix of the QAOA benchmark v2: registry and validation.

ACTIVE (the only instance of the final benchmark):

| id | kind | source                                                                       |
|----|------|------------------------------------------------------------------------------|
| I1 | real | data/phnom_penh_matrix.csv: 5 locations in Phnom Penh, OSRM road distances    |

I1 has 5 locations (16 qubits), location 0 is the fixed start, distances are directed road
distances in km (rounded to 3 decimals), and the matrix is asymmetric. The distances are derived
from OpenStreetMap data, © OpenStreetMap contributors, available under the Open Database
License (ODbL); its metadata keeps that attribution and every benchmark report repeats it. The
matrix and its metadata are only read and validated here, never rewritten, and no network
request is ever made.

RETIRED (not part of the benchmark; kept only so their files stay verifiable). An earlier
Phase 6.2 design used five instances. Two seeded synthetic matrices were generated for it and
remain in data/benchmark_instances/ unchanged:

| id | kind      | file                                    | generator, seed  |
|----|-----------|-----------------------------------------|------------------|
| I4 | synthetic | I4_synthetic_road_like.csv (+ .meta.json) | road_like, 4001 |
| I5 | synthetic | I5_synthetic_near_tie.csv (+ .meta.json)  | near_tie, 5001  |

The two real instances of that design (I2, I3) were never created. No benchmark stage, plan or
analysis uses I2-I5. `generate_instance` can still regenerate and compare I4 / I5 byte for byte;
it never overwrites a file.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from atsp.bruteforce import solve_brute_force
from atsp.core import (
    DATA_DIR,
    PHNOM_PENH_MATRIX_PATH,
    PHNOM_PENH_META_PATH,
    PROJECT_ROOT,
    format_route,
    load_matrix,
)
from atsp.experiments.optimizer_simulator_benchmark import sha256_file
from atsp.qaoa.exact_distribution import uniform_distribution
from atsp.qaoa.penalty import analyze_penalty
from atsp.qaoa.validation import validate_distance_matrix

INSTANCE_DIR = DATA_DIR / "benchmark_instances"
NUM_LOCATIONS = 5
DECIMALS = 3
REAL, SYNTHETIC = "real", "synthetic"
OSM_ATTRIBUTION = "© OpenStreetMap contributors"
OSM_LICENSE = "Open Database License (ODbL)"

# Synthetic generator settings (part of the frozen benchmark configuration).
AREA_KM = 20.0  # points uniform in an AREA_KM x AREA_KM square
MIN_SEPARATION_KM = 0.5  # resample points closer than this
ASYMMETRY = (0.9, 1.3)  # d_ij = euclid_ij * U(ASYMMETRY), independently per direction
NEAR_TIE_MAX_GAP = 0.01  # I5: (second best - best) / best <= 1 %
MAX_ATTEMPTS = 100_000


@dataclass(frozen=True)
class InstanceSpec:
    id: str
    kind: str  # REAL or SYNTHETIC
    description: str
    matrix_path: Path
    meta_path: Path
    generator: str | None = None  # synthetic: key of GENERATORS
    seed: int | None = None  # synthetic generator seed

    def relative(self, path: Path) -> str:
        try:
            return Path(path).relative_to(PROJECT_ROOT).as_posix()
        except ValueError:
            return Path(path).as_posix()


def _spec_paths(stem: str) -> tuple[Path, Path]:
    return INSTANCE_DIR / f"{stem}.csv", INSTANCE_DIR / f"{stem}.meta.json"


# The active benchmark: I1 only.
INSTANCES: tuple[InstanceSpec, ...] = (
    InstanceSpec(
        "I1",
        REAL,
        "Phnom Penh, 5 locations, OSRM directed road distances (data/phnom_penh_matrix.csv)",
        PHNOM_PENH_MATRIX_PATH,
        PHNOM_PENH_META_PATH,
    ),
)
PRIMARY_INSTANCE = "I1"

# Retired: files kept unchanged for provenance; never part of a benchmark plan or analysis.
RETIRED_INSTANCES: tuple[InstanceSpec, ...] = (
    InstanceSpec(
        "I4",
        SYNTHETIC,
        "Retired synthetic road-like matrix (not used by the benchmark)",
        *_spec_paths("I4_synthetic_road_like"),
        generator="road_like",
        seed=4001,
    ),
    InstanceSpec(
        "I5",
        SYNTHETIC,
        "Retired synthetic near-tie matrix (not used by the benchmark)",
        *_spec_paths("I5_synthetic_near_tie"),
        generator="near_tie",
        seed=5001,
    ),
)


def instance_by_id(instance_id: str, instances=INSTANCES) -> InstanceSpec:
    for spec in instances:
        if spec.id == instance_id:
            return spec
    raise KeyError(f"Unknown instance {instance_id!r}.")


# ------------------------------------------------------------------ generators


def _road_like_matrix(rng: np.random.Generator, n: int = NUM_LOCATIONS) -> np.ndarray:
    while True:
        points = rng.uniform(0.0, AREA_KM, size=(n, 2))
        gaps = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=-1)
        if gaps[~np.eye(n, dtype=bool)].min() >= MIN_SEPARATION_KM:
            break
    factors = rng.uniform(*ASYMMETRY, size=(n, n))
    matrix = np.round(gaps * factors, DECIMALS)
    np.fill_diagonal(matrix, 0.0)
    return matrix


def _tour_costs(matrix: np.ndarray) -> np.ndarray:
    return np.sort([cost for _, cost in solve_brute_force(matrix)[2]])


def _asymmetric(matrix: np.ndarray) -> bool:
    upper = np.triu_indices(len(matrix), k=1)
    return bool(np.any(matrix[upper] != matrix.T[upper]))


def generate_road_like(seed: int) -> tuple[np.ndarray, dict[str, Any]]:
    """Road-like matrix: the first attempt that is asymmetric (always, in practice)."""
    for attempt in range(MAX_ATTEMPTS):
        rng = np.random.default_rng(np.random.SeedSequence([seed, attempt]))
        matrix = _road_like_matrix(rng)
        if _asymmetric(matrix):
            return matrix, {"attempt": attempt}
    raise RuntimeError(f"No asymmetric road-like matrix for seed {seed}.")


def generate_near_tie(seed: int) -> tuple[np.ndarray, dict[str, Any]]:
    """First road-like matrix (attempts 0, 1, ...) whose optimum is unique and whose
    second-best tour is at most NEAR_TIE_MAX_GAP above it."""
    for attempt in range(MAX_ATTEMPTS):
        rng = np.random.default_rng(np.random.SeedSequence([seed, attempt]))
        matrix = _road_like_matrix(rng)
        costs = _tour_costs(matrix)
        gap = (costs[1] - costs[0]) / costs[0]
        if _asymmetric(matrix) and 0 < gap <= NEAR_TIE_MAX_GAP:
            return matrix, {"attempt": attempt, "second_best_gap": float(gap)}
    raise RuntimeError(f"No near-tie matrix found for seed {seed}.")


GENERATORS: dict[str, Callable[[int], tuple[np.ndarray, dict[str, Any]]]] = {
    "road_like": generate_road_like,
    "near_tie": generate_near_tie,
}


def synthetic_names(instance_id: str, n: int = NUM_LOCATIONS) -> list[str]:
    return [f"{instance_id}-L{k}" for k in range(n)]


def _save_matrix(matrix: np.ndarray, names: list[str], path: Path) -> None:
    table = pd.DataFrame(matrix, index=pd.Index(names, name="from/to"), columns=names)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, encoding="utf-8", lineterminator="\n")


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", "utf-8")


def generate_instance(spec: InstanceSpec) -> str:
    """Write a synthetic instance, or verify an existing one. Returns what happened."""
    if spec.kind != SYNTHETIC:
        raise ValueError(f"{spec.id} is not a synthetic instance.")
    matrix, details = GENERATORS[spec.generator](spec.seed)
    if spec.matrix_path.exists():
        stored = load_matrix(spec.matrix_path)
        if not np.array_equal(stored, matrix):
            raise RuntimeError(
                f"{spec.matrix_path} differs from what the generator produces for seed "
                f"{spec.seed}. It is never overwritten; move it away to regenerate."
            )
        return (
            f"{spec.id}: {spec.relative(spec.matrix_path)} already exists and matches"
        )
    _save_matrix(matrix, synthetic_names(spec.id), spec.matrix_path)
    _write_json(
        spec.meta_path,
        {
            "instance": spec.id,
            "kind": SYNTHETIC,
            "description": spec.description,
            "generator": f"atsp.experiments.benchmark_instances.generate_{spec.generator}",
            "seed": spec.seed,
            "parameters": {
                "area_km": AREA_KM,
                "min_separation_km": MIN_SEPARATION_KM,
                "asymmetry": list(ASYMMETRY),
                "near_tie_max_gap": NEAR_TIE_MAX_GAP,
                "decimals": DECIMALS,
            },
            **details,
            "units": "km-like (synthetic)",
            "attribution": None,
            "note": "Synthetic data: no OpenStreetMap content.",
        },
    )
    if not np.array_equal(load_matrix(spec.matrix_path), matrix):
        raise RuntimeError(f"{spec.matrix_path} does not read back identically.")
    return f"{spec.id}: wrote {spec.relative(spec.matrix_path)}"


# ------------------------------------------------------------------- checking


def check_instance(spec: InstanceSpec) -> np.ndarray:
    """Load and validate one instance; raise with a clear message if it is not usable."""
    if not spec.matrix_path.exists():
        hint = (
            "it is the project's existing OSRM matrix (python -m atsp.data_fetch created it)"
            if spec.kind == REAL
            else "generate_instance(spec) regenerates it from its seed"
        )
        raise FileNotFoundError(
            f"Instance {spec.id} is missing: {spec.relative(spec.matrix_path)}; {hint}."
        )
    matrix = load_matrix(spec.matrix_path)
    validate_distance_matrix(matrix, num_locations=NUM_LOCATIONS)
    if not _asymmetric(matrix):
        raise ValueError(
            f"Instance {spec.id} is symmetric; the benchmark needs an ATSP."
        )
    if spec.kind == REAL:
        meta = json.loads(spec.meta_path.read_text("utf-8"))
        if meta.get("attribution") != OSM_ATTRIBUTION:
            raise ValueError(
                f"{spec.relative(spec.meta_path)} must keep the attribution "
                f"{OSM_ATTRIBUTION!r}."
            )
    return matrix


def describe_instance(spec: InstanceSpec, matrix: np.ndarray) -> dict[str, Any]:
    """Facts about an instance that the frozen configuration records."""
    tours = sorted(solve_brute_force(matrix)[2], key=lambda item: item[1])
    costs = np.array([cost for _, cost in tours])
    optimum = float(costs[0])
    optima = np.isclose(costs, optimum, rtol=1e-9, atol=0.0)
    second = costs[~optima]
    analysis = analyze_penalty(matrix)
    meta = (
        json.loads(spec.meta_path.read_text("utf-8")) if spec.meta_path.exists() else {}
    )
    names = [str(c) for c in pd.read_csv(spec.matrix_path, index_col=0).columns]
    uniform = uniform_distribution(matrix)
    return {
        "id": spec.id,
        "kind": spec.kind,
        "description": spec.description,
        "matrix_path": spec.relative(spec.matrix_path),
        "meta_path": spec.relative(spec.meta_path),
        "sha256": sha256_file(spec.matrix_path),
        "locations": names,
        "start_location_index": 0,
        "units": "km" if spec.kind == REAL else "km-like (synthetic)",
        "source": meta.get("source"),
        "attribution": meta.get("attribution"),
        "license": OSM_LICENSE if spec.kind == REAL else None,
        "fetched_at": meta.get("fetched_at"),
        "generator": spec.generator,
        "generator_seed": spec.seed,
        "generator_attempt": meta.get("attempt"),
        "optimal_route": format_route(tours[0][0]),
        "optimal_distance": optimum,
        "num_optimal_tours": int(optima.sum()),
        "second_best_gap_percent": None
        if second.size == 0
        else float((second[0] - optimum) / optimum * 100),
        "mean_valid_distance": float(costs.mean()),
        "uniform_p_valid": uniform.uniform_p_valid,
        "uniform_p_optimal": uniform.uniform_p_optimal,
        "penalty": {
            "rule": "atsp.qaoa.penalty.analyze_penalty(matrix).suggested_penalty_weight",
            "penalty_weight": analysis.suggested_penalty_weight,
            "penalty_weight_bound": analysis.penalty_weight_bound,
            "margin": analysis.margin,
        },
    }


def instance_status(instances=INSTANCES) -> list[dict[str, Any]]:
    """One line per instance: present or missing, and why."""
    rows = []
    for spec in instances:
        try:
            check_instance(spec)
            rows.append({"id": spec.id, "status": "ready", "detail": spec.description})
        except (OSError, ValueError) as error:
            rows.append(
                {"id": spec.id, "status": "missing/invalid", "detail": str(error)}
            )
    return rows
