"""REST API tests (atsp.api). External services are replaced by a fake http_get, so no test
touches the network. Algorithms run for real (Brute Force exactly, QAOA with a tiny budget)."""

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from math import factorial

import numpy as np
import pytest
import requests
from fastapi.testclient import TestClient
from pydantic import ValidationError

from atsp.api import algorithms, qaoa_profile
from atsp.api.app import build_services, create_app
from atsp.api.config import Settings
from atsp.api.errors import ApiError
from atsp.api.providers import Throttle, TTLCache
from atsp.api.runs import InlineExecutor, RunManager
from atsp.api.schemas import (
    GROVER_MAX_ITERATIONS,
    GROVER_SHOTS,
    GroverConfig,
    MatrixRequest,
    QaoaConfig,
    RunRequest,
)
from atsp.bruteforce import solve_brute_force
from atsp.core import PHNOM_PENH_MATRIX_PATH, PROJECT_ROOT, load_matrix, tour_cost
from atsp.grover import oracle as grover_oracle
from atsp.grover import solver as grover_solver
from atsp.grover import start_state as grover_start_state
from atsp.grover.encoding import encode_tour
from atsp.qaoa.penalty import analyze_penalty

# Five places (selection order). The fake OSRM derives every distance from the coordinates,
# so tests can check that rows, columns and order survive the API unchanged.
PLACES = [
    {"id": "a", "name": "Alpha", "lat": 11.60, "lng": 104.90},
    {"id": "b", "name": "Bravo", "lat": 11.55, "lng": 104.92},
    {"id": "c", "name": "Charlie", "lat": 11.57, "lng": 104.88},
    {"id": "d", "name": "Delta", "lat": 11.53, "lng": 104.95},
    {"id": "e", "name": "Echo", "lat": 11.58, "lng": 104.94},
]
TINY_QAOA = {"p": 1, "restarts": 1, "maxiter": 6, "shots": 128, "seed": 3}


def place_key(lat: float, lng: float) -> int:
    for k, place in enumerate(PLACES):
        if abs(place["lat"] - lat) < 1e-6 and abs(place["lng"] - lng) < 1e-6:
            return k
    raise AssertionError(f"unknown coordinate {lat},{lng}")


def meters(a: int, b: int) -> float:
    """Directed: a -> b differs from b -> a."""
    return 0.0 if a == b else 3000.0 + 1000.0 * a + 370.0 * b + 11.0 * a * b


def expected_km(order: list[str]) -> np.ndarray:
    keys = [next(k for k, p in enumerate(PLACES) if p["id"] == i) for i in order]
    return np.array([[meters(a, b) / 1000 for b in keys] for a in keys])


def response(status: int, payload) -> requests.Response:
    r = requests.Response()
    r.status_code = status
    r._content = json.dumps(payload).encode()
    return r


class FakeHttp:
    """Stands in for Nominatim and OSRM; records every call."""

    def __init__(self):
        self.calls: list[tuple[str, dict | None, dict | None]] = []
        self.unreachable: set[tuple[int, int]] = set()  # (a, b) place keys
        self.table_status = 200
        self.colocated = False

    def __call__(self, url, params, headers):
        self.calls.append((url, params, headers))
        if "/search" in url:
            return response(200, NOMINATIM_ITEMS)
        coords = url.rsplit("/", 1)[1]
        keys = [
            place_key(float(c.split(",")[1]), float(c.split(",")[0]))
            for c in coords.split(";")
        ]
        if "/table/" in url:
            if self.table_status != 200:
                return response(self.table_status, {"message": "boom"})
            rows = [
                [
                    None
                    if (a, b) in self.unreachable
                    else (0.0 if self.colocated and {a, b} == {0, 1} else meters(a, b))
                    for b in keys
                ]
                for a in keys
            ]
            sources = [
                {"location": [PLACES[k]["lng"], PLACES[k]["lat"]], "distance": 12.5}
                for k in keys
            ]
            return response(200, {"code": "Ok", "distances": rows, "sources": sources})
        if "/route/" in url:
            legs = [{"distance": meters(a, b)} for a, b in pairwise(keys)]
            line = [[PLACES[k]["lng"], PLACES[k]["lat"]] for k in keys]
            return response(
                200,
                {
                    "code": "Ok",
                    "routes": [
                        {
                            "distance": sum(leg["distance"] for leg in legs),
                            "geometry": {"type": "LineString", "coordinates": line},
                            "legs": legs,
                        }
                    ],
                },
            )
        raise AssertionError(url)


NOMINATIM_ITEMS = [
    {
        "place_id": 1,
        "osm_type": "way",
        "osm_id": 42,
        "lat": "11.5564",
        "lon": "104.9282",
        "display_name": "Independence Monument, Phnom Penh, Cambodia",
        "name": "Independence Monument",
        "type": "monument",
    }
]

FAST = Settings(geocoder_min_interval_s=0, osrm_min_interval_s=0)


@pytest.fixture
def http():
    return FakeHttp()


@pytest.fixture
def client(http):
    services = build_services(FAST, executor=InlineExecutor(), http_get=http)
    return TestClient(create_app(FAST, services))


def make_matrix(client, start="c", places=PLACES):
    r = client.post(
        "/api/distance-matrices", json={"locations": places, "start_id": start}
    )
    assert r.status_code == 201, r.text
    return r.json()


def run(client, matrix_id, algorithms_, config=None):
    body = {"matrix_id": matrix_id, "algorithms": algorithms_}
    if config:
        body["config"] = config
    r = client.post("/api/optimization-runs", json=body)
    assert r.status_code in (200, 202), r.text
    return r.json()


def test_health_and_capabilities(client):
    assert client.get("/api/health").json()["status"] == "ok"
    caps = client.get("/api/capabilities").json()
    assert caps["num_locations"] == 5
    assert caps["algorithms"]["brute_force"]["available"]
    qaoa = caps["algorithms"]["qaoa"]
    # optimizer / gradient / simulator / initialization are fixed by the deployment selection
    fixed = qaoa["fixed_configuration"]
    assert fixed["user_configurable"] is False
    assert (fixed["optimizer"], fixed["simulator"], fixed["initialization"]) == (
        "ADAM",
        "aer",
        "random",
    )
    assert fixed["optimizer_settings"] == {
        "name": "ADAM",
        "maxiter": 100_000,  # Adam's internal step limit, not the API budget
        "learning_rate": 0.05,
        "beta1": 0.9,
        "beta2": 0.999,
        "epsilon": 1e-8,
        "tol": 1e-6,
        "gradient": "finite_difference",
        "finite_difference_step": 1e-4,
    }
    assert fixed["gradient"] == "finite_difference"
    assert fixed["finite_difference_step"] == 1e-4
    assert fixed["simulator_method"] == "statevector"
    assert fixed["estimator_precision"] == 0
    assert fixed["measurement_point"] == "returned"
    assert fixed["min_budget"] == {"1": 6, "2": 10}
    assert fixed["executions_per_step"] == {"1": 5, "2": 9}
    assert fixed["defaults"] == {"p": 2, "shots": 4096, "maxiter": 1000, "restarts": 1}
    assert fixed["benchmark"] == "results/qaoa_benchmark_v2/benchmark_20261203_221222"
    assert fixed["benchmark_id"] == "benchmark_20261203_221222"
    assert fixed["deployment_record"].endswith("analysis/deployment_selection.json")
    for removed in ("simulators", "optimizers", "optimizer_details", "initializations"):
        assert removed not in qaoa
    for removed in ("optimizer", "simulator", "initialization", "gradient"):
        assert removed not in qaoa["parameters"]
    assert qaoa["parameters"]["p"] == {"default": 2, "minimum": 1, "maximum": 2}
    assert qaoa["parameters"]["shots"] == {
        "default": 4096,
        "minimum": 16,
        "maximum": 20000,
    }
    assert qaoa["parameters"]["maxiter"] == {
        "default": 1000,
        "minimum": 6,
        "maximum": 5000,
    }
    assert qaoa["parameters"]["restarts"]["default"] == 1
    grover = caps["algorithms"]["grover"]
    assert grover["available"] is True and grover["reason"] is None
    assert grover["stage"] == "B" and grover["oracle"].startswith("threshold_oracle")
    assert grover["simulator"] == {"name": "aer", "method": "matrix_product_state"}
    assert grover["parameters"]["shots"]["default"] == 4096
    assert grover["parameters"]["iterations"]["maximum"] == 10
    assert caps["storage"].startswith("memory")
    assert {"qiskit", "qiskit_aer"} <= set(caps["versions"])


def _deployment_record() -> dict:
    return json.loads(
        (PROJECT_ROOT / qaoa_profile.DEPLOYMENT_FILE).read_text(encoding="utf-8")
    )


def test_application_profile_matches_the_deployment_selection():
    """Contract: the backend profile is exactly the verified deployment selection
    (analysis/deployment_selection.json), read only, never regenerated here."""
    record = _deployment_record()
    assert record["schema"] == "atsp.qaoa.deployment_selection/2"
    assert record["benchmark"]["directory"] == qaoa_profile.BENCHMARK
    assert record["decision"]["status"] == record["deployment"]["status"] == "selected"
    assert record["cross_check"]["agrees"] is True
    deployed = record["deployment"]["configuration"]
    assert (
        record["deployment"]["selected_optimizer"] == qaoa_profile.OPTIMIZER == "ADAM"
    )
    assert deployed["optimizer"] == qaoa_profile.OPTIMIZER
    assert deployed["optimizer_settings"] == qaoa_profile.optimizer_config().to_dict()
    assert deployed["gradient"] == qaoa_profile.GRADIENT == "finite_difference"
    assert (
        deployed["optimizer_settings"]["finite_difference_step"]
        == qaoa_profile.FINITE_DIFFERENCE_STEP
        == 1e-4
    )
    assert deployed["optimizer_settings"]["maxiter"] == qaoa_profile.ADAM_STEP_LIMIT
    assert deployed["simulator"] == qaoa_profile.SIMULATOR == "aer"
    assert qaoa_profile.SIMULATOR_METHOD in deployed["simulator_method"]
    assert "precision 0" in deployed["simulator_method"]
    assert qaoa_profile.ESTIMATOR_PRECISION == 0
    assert deployed["p"] == qaoa_profile.DEFAULT_P == 2
    assert deployed["measurement_shots"] == qaoa_profile.DEFAULT_SHOTS == 4096
    assert deployed["circuit_execution_budget"] == qaoa_profile.DEFAULT_BUDGET == 1000
    assert deployed["restarts"] == qaoa_profile.DEFAULT_RESTARTS == 1
    assert deployed["initialization"] == qaoa_profile.INITIALIZATION
    assert deployed["measurement_point"] == qaoa_profile.MEASUREMENT_POINT == "returned"
    # the separate research selection is still "no eligible optimizer" and is not rewritten
    assert record["original_selection"]["winner"] is None
    for path in (
        qaoa_profile.RESEARCH_SELECTION_FILE,
        qaoa_profile.REPORT_FILE,
        qaoa_profile.CONFIG_FILE,
    ):
        assert (PROJECT_ROOT / path).exists()


def test_qaoa_config_defaults_are_the_deployment_profile():
    config = QaoaConfig()
    assert (config.p, config.shots, config.maxiter, config.restarts) == (
        2,
        4096,
        1000,
        1,
    )
    assert config.seed is None and config.penalty.mode == "suggested"
    settings = qaoa_profile.optimizer_config()
    # the API budget and Adam's step limit are different numbers with different meanings
    assert settings.maxiter == qaoa_profile.ADAM_STEP_LIMIT == 100_000
    assert config.maxiter != settings.maxiter


@pytest.mark.parametrize("p", [1, 2])
def test_budget_must_fit_one_complete_adam_step(p):
    """1 initial energy + (2 x 2p finite-difference probes + 1 energy) per step."""
    needed = 1 + (2 * 2 * p + 1)
    assert qaoa_profile.min_budget(p) == needed  # 6, 10
    assert QaoaConfig(p=p, maxiter=needed).maxiter == needed
    # p = 1: the field minimum (6) rejects 5 with pydantic's own message; p > 1: the
    # depth-specific check rejects it. Either way the request is invalid.
    with pytest.raises(ValidationError):
        QaoaConfig(p=p, maxiter=needed - 1)


@pytest.mark.parametrize("p", [3, 4])
def test_depths_outside_the_benchmarked_p1_p2_scope_are_rejected(client, p):
    """Benchmark v2 measured and selected QAOA at p = 1 and 2 only; the API offers no more."""
    with pytest.raises(ValidationError):
        QaoaConfig(p=p, maxiter=1000)
    data = make_matrix(client)
    r = client.post(
        "/api/optimization-runs",
        json={
            "matrix_id": data["matrix_id"],
            "algorithms": ["qaoa"],
            "config": {"qaoa": {"p": p}},
        },
    )
    assert r.status_code == 422, r.text
    assert r.json()["error"]["code"] == "validation_error"


def test_too_small_budget_is_a_422(client):
    data = make_matrix(client)
    r = client.post(
        "/api/optimization-runs",
        json={
            "matrix_id": data["matrix_id"],
            "algorithms": ["qaoa"],
            "config": {"qaoa": {"p": 2, "maxiter": 9}},
        },
    )
    assert r.status_code == 422, r.text
    assert "at least 10 at p = 2" in r.json()["error"]["message"]


def test_frontend_fixture_matches_the_capabilities_contract(client):
    """frontend/src/test/qaoaCapabilities.json is what the React tests assume the backend
    sends. Regenerate it when the optimizer schema changes (see docs/web_app.md)."""
    fixture = PROJECT_ROOT / "frontend" / "src" / "test" / "qaoaCapabilities.json"
    qaoa = client.get("/api/capabilities").json()["algorithms"]["qaoa"]
    expected = json.loads(fixture.read_text(encoding="utf-8"))
    assert {key: qaoa[key] for key in expected} == expected


def test_cors_allows_the_dev_frontend(client):
    r = client.options(
        "/api/health",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert r.headers["access-control-allow-origin"] == "http://localhost:5173"


def test_matrix_order_direction_and_units(client):
    data = make_matrix(client, start="c")
    order = ["c", "a", "b", "d", "e"]  # start first, then selection order
    assert (
        data["order"] == order and data["start_id"] == "c" and data["start_index"] == 0
    )
    assert data["selection_order"] == ["a", "b", "c", "d", "e"]
    km = np.array(data["distances_km"])
    assert km.shape == (5, 5)
    assert np.allclose(km, expected_km(order))  # row = origin, column = destination, km
    assert np.all(np.diag(km) == 0)
    assert km[1, 2] != km[2, 1]  # directed distances preserved, not symmetrized
    assert data["complete"] and data["unreachable_pairs"] == []
    assert data["units"] == "km" and data["directed"] is True
    assert data["asymmetric_pairs"] == 10
    assert (
        data["provider"]["name"] == "osrm" and data["provider"]["profile"] == "driving"
    )
    assert [loc["name"] for loc in data["locations"]] == [
        "Charlie",
        "Alpha",
        "Bravo",
        "Delta",
        "Echo",
    ]
    assert data["locations"][0]["snapped"]["distance_m"] == 12.5
    assert client.get(f"/api/distance-matrices/{data['matrix_id']}").json() == data


@pytest.mark.parametrize(
    "places, start, fragment",
    [
        (PLACES[:4], "a", "at least 5"),
        (
            PLACES + [{"id": "f", "name": "F", "lat": 11.5, "lng": 104.8}],
            "a",
            "at most 5",
        ),
        ([*PLACES[:4], {**PLACES[4], "id": "a"}], "a", "unique"),
        ([*PLACES[:4], {**PLACES[0], "id": "z"}], "a", "same coordinates"),
        (PLACES, "zzz", "start_id"),
        ([*PLACES[:4], {**PLACES[4], "lat": 95}], "a", "less than or equal to 90"),
        ([*PLACES[:4], {**PLACES[4], "name": "  "}], "a", "blank"),
    ],
    ids=[
        "four",
        "six",
        "duplicate-id",
        "duplicate-coords",
        "bad-start",
        "bad-lat",
        "blank",
    ],
)
def test_matrix_request_validation(client, http, places, start, fragment):
    r = client.post(
        "/api/distance-matrices", json={"locations": places, "start_id": start}
    )
    assert r.status_code == 422
    error = r.json()["error"]
    assert error["code"] == "validation_error" and fragment in error["message"]
    assert http.calls == []  # nothing was sent to OSRM


def test_unreachable_pairs_are_explicit_and_block_runs(client, http):
    http.unreachable = {(1, 3)}  # Bravo -> Delta has no road route
    data = make_matrix(client, start="a")
    assert data["complete"] is False
    [pair] = data["unreachable_pairs"]
    assert (pair["from_id"], pair["to_id"]) == ("b", "d")
    assert data["distances_km"][pair["from"]][pair["to"]] is None  # never estimated
    assert data["distances_km"][pair["to"]][pair["from"]] is not None
    r = client.post(
        "/api/optimization-runs",
        json={"matrix_id": data["matrix_id"], "algorithms": ["brute_force"]},
    )
    assert r.status_code == 409 and r.json()["error"]["code"] == "matrix_incomplete"


def test_colocated_points_are_rejected(client, http):
    http.colocated = True
    r = client.post(
        "/api/distance-matrices", json={"locations": PLACES, "start_id": "a"}
    )
    assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_matrix"


def test_provider_failure_is_a_502(client, http):
    http.table_status = 500
    r = client.post(
        "/api/distance-matrices", json={"locations": PLACES, "start_id": "a"}
    )
    assert r.status_code == 502 and r.json()["error"]["code"] == "provider_error"


def test_unknown_ids_are_404(client):
    assert client.get("/api/distance-matrices/nope").status_code == 404
    assert client.get("/api/optimization-runs/nope").status_code == 404
    r = client.post(
        "/api/optimization-runs", json={"matrix_id": "nope", "algorithms": ["qaoa"]}
    )
    assert r.status_code == 404 and r.json()["error"]["code"] == "matrix_not_found"


def test_the_stored_dataset_is_never_written(client):
    before = hashlib.sha256(PHNOM_PENH_MATRIX_PATH.read_bytes()).hexdigest()
    make_matrix(client)
    assert hashlib.sha256(PHNOM_PENH_MATRIX_PATH.read_bytes()).hexdigest() == before


def test_brute_force_run(client):
    data = make_matrix(client, start="b")
    result_run = run(client, data["matrix_id"], ["brute_force"])
    assert (
        result_run["status"] == "succeeded"
        and result_run["matrix_id"] == data["matrix_id"]
    )
    result = result_run["steps"]["brute_force"]["result"]
    matrix = np.array(data["distances_km"])
    best_tour, best_cost, _ = solve_brute_force(matrix)
    assert result["route"] == [0, *best_tour, 0]
    assert result["distance_km"] == pytest.approx(best_cost)
    assert result["tours_evaluated"] == 24 == len(result["all_tours"])
    assert result["is_exact"] and result["optimality_gap_percent"] == 0
    assert result["execution_time_s"] >= 0
    distances = [t["distance_km"] for t in result["all_tours"]]
    assert distances == sorted(distances)


def test_compare_all_uses_one_matrix_snapshot(client):
    data = make_matrix(client, start="a")
    result_run = run(
        client, data["matrix_id"], ["brute_force", "qaoa"], {"qaoa": TINY_QAOA}
    )
    assert result_run["status"] == "succeeded"
    assert result_run["matrix_order"] == data["order"]
    matrix = np.array(data["distances_km"])
    brute = result_run["steps"]["brute_force"]["result"]
    qaoa = result_run["steps"]["qaoa"]["result"]
    assert qaoa["reference_optimum_km"] == pytest.approx(brute["distance_km"])
    assert qaoa["qubits"] == 16 and qaoa["p"] == 1
    if qaoa["route"] is not None:  # a valid sampled tour: distance from the matrix
        tour = tuple(qaoa["route"][1:-1])
        assert qaoa["distance_km"] == pytest.approx(tour_cost(tour, matrix))
        assert qaoa["optimality_gap_percent"] >= 0
    # penalized energy is reported separately and is not a distance
    assert "not a route distance" in qaoa["energy"]["units"]
    assert qaoa["energy"]["final"] != qaoa["distance_km"]
    # lambda comes from the penalty analysis of THIS matrix, not a hard-coded 20
    analysis = analyze_penalty(matrix)
    assert qaoa["penalty"]["mode"] == "suggested"
    assert qaoa["penalty"]["weight"] == pytest.approx(analysis.suggested_penalty_weight)
    assert qaoa["penalty"]["weight"] != 20
    assert qaoa["penalty"]["above_sufficient_bound"]
    assert qaoa["penalty"]["bound_source"].startswith("brute force")
    assert qaoa["shots"] == 128 and 0 <= qaoa["valid_rate_percent"] <= 100
    assert (
        len(qaoa["optimizer"]["convergence"]) == qaoa["optimizer"]["nfev_best_restart"]
    )
    assert qaoa["seed"] == 3 and qaoa["seed_source"] == "user"
    assert qaoa["simulator"]["simulator"] == "aer"
    assert qaoa["optimizer"]["name"] == "ADAM"
    assert qaoa["optimizer"]["gradient_kind"] == "finite_difference"
    assert qaoa["optimizer"]["initialization"] == "random"
    assert qaoa["measurement_point"] == "returned"
    assert qaoa["configuration"] == qaoa_profile.describe()


def test_qaoa_fixed_simulator_metadata_and_custom_penalty(client):
    data = make_matrix(client, start="a")
    config = {**TINY_QAOA, "seed": None}
    config["penalty"] = {"mode": "custom", "value": 5.0}
    qaoa = run(client, data["matrix_id"], ["qaoa"], {"qaoa": config})["steps"]["qaoa"][
        "result"
    ]
    meta = qaoa["simulator"]
    assert meta["simulator"] == "aer" and meta["aer_method"] == "statevector"
    assert meta["estimator"] == "qiskit_aer.primitives.EstimatorV2"
    assert meta["sampler"] == "qiskit_aer.primitives.SamplerV2"
    assert {"qiskit", "qiskit_aer"} <= set(meta["versions"])
    assert meta["sampler_seed"] == qaoa["seed"] and qaoa["seed_source"] == "generated"
    assert qaoa["penalty"] == {
        **qaoa["penalty"],
        "mode": "custom",
        "weight": 5.0,
        "above_sufficient_bound": False,  # flagged, not silently accepted as safe
    }


@pytest.mark.parametrize(
    "body",
    [
        {"algorithms": []},
        {"algorithms": ["dijkstra"]},
        {"algorithms": ["qaoa", "qaoa"]},
        {"algorithms": ["qaoa"], "config": {"qaoa": {"optimizer": "GRADIENT_DESCENT"}}},
        {"algorithms": ["qaoa"], "config": {"qaoa": {"p": 0}}},
        {"algorithms": ["qaoa"], "config": {"qaoa": {"lambda": 20}}},
        {"algorithms": ["qaoa"], "config": {"qaoa": {"penalty": {"mode": "custom"}}}},
        {"algorithms": ["qaoa"], "config": {"qaoa": {"simulator": "gpu"}}},
        {"algorithms": ["qaoa"], "config": {"qaoa": {"simulator": "reference"}}},
        {"algorithms": ["qaoa"], "config": {"qaoa": {"initialization": "layerwise"}}},
        {"algorithms": ["grover"], "config": {"grover": {"iterations": 11}}},
        {"algorithms": ["grover"], "config": {"grover": {"iterations": -1}}},
        {"algorithms": ["grover"], "config": {"grover": {"threshold_km": 0}}},
        {"algorithms": ["grover"], "config": {"grover": {"oracle": "lookup"}}},
    ],
    ids=[
        "none",
        "unknown",
        "repeat",
        "optimizer",
        "p0",
        "extra-key",
        "no-value",
        "sim",
        "sim-reference-fixed",
        "layerwise-fixed",
        "grover-iterations-above-10",
        "grover-iterations-negative",
        "grover-threshold-zero",
        "grover-extra-key",
    ],
)
def test_run_request_validation(client, body):
    data = make_matrix(client)
    r = client.post(
        "/api/optimization-runs", json={"matrix_id": data["matrix_id"], **body}
    )
    assert r.status_code == 422, r.text
    assert r.json()["error"]["code"] == "validation_error"


@pytest.mark.parametrize(
    "override",
    [
        {"optimizer": {"name": "SPSA"}},
        {"optimizer": "COBYLA"},  # the former (v1) profile, legacy string form
        {"optimizer": {"name": "COBYLA"}},  # legacy object form
        {"optimizer": {"name": "COBYLA", "rhobeg": 0.5}},
        {"optimizer": {"name": "ADAM", "learning_rate": 0.1}},  # settings are fixed too
        {"optimizer": {"name": "ADAM", "gradient": "parameter_shift"}},
        {"simulator": "reference"},
        {"initialization": "layerwise"},
    ],
    ids=[
        "spsa",
        "legacy-cobyla",
        "legacy-cobyla-object",
        "cobyla-option",
        "adam-option",
        "adam-parameter-shift",
        "reference",
        "layerwise",
    ],
)
def test_requests_cannot_override_the_fixed_configuration(client, override):
    """Normal API requests run only the deployment-selected configuration: an override,
    including the former COBYLA profile, is rejected with a validation error, never silently
    replaced (and never silently falls back to COBYLA)."""
    data = make_matrix(client, start="a")
    r = client.post(
        "/api/optimization-runs",
        json={
            "matrix_id": data["matrix_id"],
            "algorithms": ["qaoa"],
            "config": {"qaoa": {**TINY_QAOA, **override}},
        },
    )
    assert r.status_code == 422, r.text
    error = r.json()["error"]
    assert error["code"] == "validation_error" and "fixed" in error["message"]


def test_selected_configuration_runs_through_the_api(client):
    data = make_matrix(client, start="a")
    budget = 10
    result = run(
        client, data["matrix_id"], ["qaoa"], {"qaoa": {**TINY_QAOA, "maxiter": budget}}
    )
    assert result["status"] == "succeeded", result
    qaoa = result["steps"]["qaoa"]["result"]
    opt = qaoa["optimizer"]
    assert opt["name"] == opt["config"]["name"] == qaoa_profile.OPTIMIZER
    assert opt["config"] == qaoa_profile.optimizer_config().to_dict()
    assert opt["config"]["maxiter"] == 100_000  # Adam's step limit is not the budget
    assert opt["uses_gradient"] and opt["gradient_kind"] == "finite_difference"
    # finite differences: no shift circuits
    assert opt["gradient_circuit_executions"] == 0
    assert opt["initialization"] == qaoa_profile.INITIALIZATION
    assert opt["circuit_executions"] <= opt["evaluation_budget"] == budget
    assert opt["termination"] and opt["message"]
    assert opt["energy_source"] in ("recorded", "verified")
    assert qaoa["simulator"]["simulator"] == qaoa_profile.SIMULATOR
    assert qaoa["simulator"]["aer_method"] == "statevector"
    assert qaoa["simulator"]["estimator_precision"] == 0  # exact optimization
    assert qaoa["configuration"]["benchmark"] == qaoa_profile.BENCHMARK
    assert "optimizer" not in result["config"]["qaoa"]  # not a user setting any more


def test_optimizer_defaults_and_old_request_format(client):
    data = make_matrix(client, start="a")
    for qaoa in (  # clients may still name the selected values; they are accepted as is
        {**TINY_QAOA},
        {**TINY_QAOA, "optimizer": "ADAM"},  # string form
        {**TINY_QAOA, "optimizer": {"name": "ADAM"}},
        {**TINY_QAOA, "simulator": "aer", "initialization": "random"},
    ):
        result = run(client, data["matrix_id"], ["qaoa"], {"qaoa": qaoa})
        opt = result["steps"]["qaoa"]["result"]["optimizer"]
        assert opt["name"] == "ADAM"
        assert opt["config"] == qaoa_profile.optimizer_config().to_dict()


def test_adam_execution_accounting_at_the_minimum_budget():
    """p = 1, budget 6: the start's energy + one step (2 x 2 probes + 1 energy) = 6
    executions, exactly one complete Adam step, all charged to the budget."""
    matrix = load_matrix(PHNOM_PENH_MATRIX_PATH)
    result = algorithms.run_qaoa_adapter(
        matrix, QaoaConfig(p=1, maxiter=6, shots=64, seed=1)
    )
    opt = result["optimizer"]
    assert opt["evaluation_budget"] == 6
    assert opt["circuit_executions"] == opt["nfev_best_restart"] == 6
    assert opt["iterations"] == 1  # Adam steps, not executions
    assert opt["gradient_evaluations"] == 1
    assert opt["gradient_circuit_executions"] == 0
    assert opt["termination"] == "max_evaluations"
    assert opt["energy_source"] == "recorded"  # the returned iterate was evaluated
    assert result["shots"] == 64  # the final measurement is separate from the budget


def test_final_sampling_uses_the_returned_point_and_the_requested_shots(monkeypatch):
    """run_qaoa is called with the fixed Adam profile and samples, once, at the optimizer's
    returned point (optimization.best_params) with the requested shots."""
    from atsp.qaoa import solver

    matrix = load_matrix(PHNOM_PENH_MATRIX_PATH)
    calls, runs = [], []
    original_sample, original_run = solver.sample_counts, algorithms.run_qaoa

    def sample_spy(circuit, params, shots, **kwargs):
        calls.append((np.array(params, dtype=float), shots))
        return original_sample(circuit, params, shots, **kwargs)

    def run_spy(*args, **kwargs):
        runs.append(kwargs)
        result = original_run(*args, **kwargs)
        runs[-1] = {**kwargs, "result": result}
        return result

    monkeypatch.setattr(solver, "sample_counts", sample_spy)
    monkeypatch.setattr(algorithms, "run_qaoa", run_spy)
    out = algorithms.run_qaoa_adapter(
        matrix, QaoaConfig(p=1, maxiter=11, shots=96, seed=2)
    )
    (call,) = runs
    assert call["optimizer"] == qaoa_profile.optimizer_config()
    assert call["simulator"] == qaoa_profile.SIMULATOR
    assert call["initialization"] == qaoa_profile.INITIALIZATION
    assert call["maxiter"] == 11 and call["shots"] == 96 and call["restarts"] == 1
    (sampled,) = calls
    assert sampled[1] == 96
    returned = call["result"].optimization.best_run.params
    assert np.array_equal(sampled[0], returned)
    assert out["measurement_point"] == "returned" and out["shots"] == 96


@pytest.mark.parametrize(
    "optimizer",
    [
        {"name": "ADAM", "learning_rate": 0},
        {"name": "ADAM", "learning_rate": -1},
        {"name": "ADAM", "gradient": "backprop"},
        {"name": "ADAM", "beta1": 1.0},
        {"name": "SPSA", "maxiter": 0},
        {"name": "COBYLA", "learning_rate": 0.1},  # an Adam/SPSA setting: not ignored
        {"name": "COBYLA", "maxiter": 5},  # the budget is QaoaConfig.maxiter
        {"name": "ADAM", "learning_rate": float("nan")},
        {"name": "SPSA", "perturbation": float("inf")},
        {"name": "LBFGS"},
    ],
    ids=[
        "lr0",
        "lr-neg",
        "gradient",
        "beta1",
        "spsa-iter",
        "foreign",
        "cobyla-maxiter",
        "nan",
        "inf",
        "unknown",
    ],
)
def test_invalid_optimizer_settings_are_rejected(client, optimizer):
    data = make_matrix(client)
    body = {
        "matrix_id": data["matrix_id"],
        "algorithms": ["qaoa"],
        "config": {"qaoa": {"optimizer": optimizer}},
    }
    # Raw JSON so non-standard NaN / Infinity literals (which Python's parser accepts) are sent.
    r = client.post(
        "/api/optimization-runs",
        content=json.dumps(body),
        headers={"Content-Type": "application/json"},
    )
    assert r.status_code == 422, r.text
    assert r.json()["error"]["code"] == "validation_error"


def test_failures_are_reported_per_algorithm(caplog):
    def boom(matrix, config):
        raise RuntimeError("simulator crashed")

    def refuse(matrix, config):
        raise ApiError(409, "algorithm_unavailable", "not here")

    manager = RunManager(
        InlineExecutor(),
        {"brute_force": algorithms.run_brute_force, "qaoa": boom, "grover": refuse},
    )
    snapshot = _snapshot()
    mixed = manager.submit(
        snapshot, RunRequest(matrix_id=snapshot.id, algorithms=["brute_force", "qaoa"])
    )
    assert mixed.status == "completed_with_errors"
    assert mixed.steps["brute_force"]["status"] == "succeeded"
    step = mixed.steps["qaoa"]
    assert step["status"] == "failed" and "simulator crashed" in step["error"]
    assert step["error_code"] == "algorithm_failed"
    # the traceback (server paths, internals) is logged, never sent to the client
    assert "traceback" not in step
    assert any(
        r.exc_info and "simulator crashed" in str(r.exc_info[1]) for r in caplog.records
    )
    failed = manager.submit(
        snapshot, RunRequest(matrix_id=snapshot.id, algorithms=["qaoa", "grover"])
    )
    assert failed.status == "failed"
    assert failed.steps["grover"]["error_code"] == "algorithm_unavailable"
    assert {r.id for r in manager.list()} == {mixed.id, failed.id}


def test_background_job_status_polling(http):
    services = build_services(
        FAST, executor=ThreadPoolExecutor(max_workers=1), http_get=http
    )
    client = TestClient(create_app(FAST, services))
    data = make_matrix(client)
    created = run(client, data["matrix_id"], ["brute_force"])
    assert created["status"] in ("queued", "running", "succeeded")
    deadline = time.monotonic() + 30
    while True:
        current = client.get(f"/api/optimization-runs/{created['run_id']}").json()
        if current["status"] in ("succeeded", "failed", "completed_with_errors"):
            break
        assert time.monotonic() < deadline, "job did not finish"
        time.sleep(0.05)
    assert current["status"] == "succeeded"
    assert current["started_at"] and current["finished_at"]
    history = client.get("/api/optimization-runs").json()
    assert history["storage"] == "memory"
    assert history["runs"][0]["run_id"] == created["run_id"]
    assert "result" not in history["runs"][0]["steps"]["brute_force"]  # summary only


# Phnom Penh optimum 0-2-4-3-1-0, 44.085 km, the only optimal tour
GROVER_FUNCTIONS = (
    "grover_circuit",
    "run_circuit",
    "fastest_method",
    "optimal_iterations",
    "theory_success",
    "found_tours",
    "success_probability",
    "transpiled_resources",
    "threshold_oracle",
    "tour_state",
    "tour_diffuser",
)
PP_OPTIMUM = (
    2,
    4,
    3,
    1,
)
# spy values only
SPY_RESOURCES = {
    "qubits": 26,
    "depth": 1234,
    "gates": 5678,
    "cx": 910,
}


class SpyCircuit:
    """Stands in for the built Grover circuit in the spy tests (never simulated)."""

    num_qubits = SPY_RESOURCES["qubits"]

    def remove_final_measurements(self, inplace):
        return self


@pytest.fixture
def grover_spy(monkeypatch):
    """The adapter's real Grover functions, wrapped to record every call. Building and
    simulating the large real circuit is replaced by stand-ins (fast); the iteration formula,
    the theory, decoding and scoring stay the merged implementation. Returns
    {"calls": name -> [(args, kwargs)], "loaded": name -> the function the adapter calls};
    a test may replace an entry of "loaded" after the fixture has run."""
    real = {name: getattr(algorithms, name) for name in GROVER_FUNCTIONS}
    calls: dict[str, list] = {}

    def spy(name, target=None):
        target = target or real[name]

        def wrapper(*args, **kwargs):
            calls.setdefault(name, []).append((args, kwargs))
            return target(*args, **kwargs)

        return wrapper

    def run_circuit(circuit, shots, seed, method):
        return {
            encode_tour(PP_OPTIMUM, 5): shots - 96,
            encode_tour((1, 2, 3, 4), 5): 96,
        }

    loaded = dict(real)
    for name in (
        "optimal_iterations",
        "theory_success",
        "fastest_method",
        "found_tours",
        "success_probability",
    ):
        loaded[name] = spy(name)
    loaded["threshold_oracle"] = spy(
        "threshold_oracle", lambda matrix, K: ("oracle", K)
    )
    loaded["tour_state"] = spy("tour_state", lambda n: ("start", n))
    loaded["tour_diffuser"] = spy("tour_diffuser", lambda n: ("reflect", n))
    loaded["grover_circuit"] = spy("grover_circuit", lambda *a, **k: SpyCircuit())
    loaded["run_circuit"] = spy("run_circuit", run_circuit)
    loaded["transpiled_resources"] = spy(
        "transpiled_resources", lambda c: SPY_RESOURCES
    )
    for name in GROVER_FUNCTIONS:
        monkeypatch.setattr(
            algorithms, name, lambda *a, _name=name, **k: loaded[_name](*a, **k)
        )
    return {"calls": calls, "loaded": loaded}


def test_grover_api_uses_the_real_oracle_and_never_lookup_oracle():
    assert algorithms.threshold_oracle is grover_oracle.threshold_oracle
    assert algorithms.tour_state is grover_start_state.tour_state
    assert algorithms.tour_diffuser is grover_start_state.tour_diffuser
    assert algorithms.grover_circuit is grover_solver.grover_circuit
    # the test-only oracle that is TOLD the good tours is not even imported by the API
    assert not hasattr(algorithms, "lookup_oracle")
    assert not hasattr(algorithms, "good_tours")
    assert algorithms.fastest_method(True) == "matrix_product_state"


def test_grover_config_defaults_and_limits():
    config = GroverConfig()
    assert config.shots == GROVER_SHOTS == grover_solver.SHOTS == 4096
    assert config.iterations is None and config.threshold_km is None
    assert GroverConfig(iterations=0).iterations == 0
    assert GroverConfig(iterations=GROVER_MAX_ITERATIONS).iterations == 10
    for bad in (
        {"iterations": 11},
        {"iterations": -1},
        {"threshold_km": 0},
        {"threshold_km": float("inf")},
        {"shots": 15},
    ):
        with pytest.raises(ValidationError):
            GroverConfig(**bad)


def test_grover_automatic_threshold_and_iterations_on_five_locations(grover_spy):
    matrix = load_matrix(PHNOM_PENH_MATRIX_PATH)
    result = algorithms.run_grover_adapter(matrix, GroverConfig(seed=11))
    calls = grover_spy["calls"]
    # K = the shortest tour; one marked tour of the (5-1)! = 24 valid tours
    assert result["threshold_km"] == pytest.approx(44.085)
    assert result["threshold_source"] == "auto"
    assert result["threshold_km"] == pytest.approx(grover_solver.threshold(matrix, 1))
    assert result["marked_tours"] == 1 and result["total_tours"] == factorial(4) == 24
    # iterations: M marked of N = 24 valid tours, never the 8 route qubits or 2^8 bitstrings
    [(args, _)] = calls["optimal_iterations"]
    assert args == (1, 24)
    assert result["iterations"] == grover_solver.optimal_iterations(1, 24) == 3
    assert result["iterations"] != grover_solver.optimal_iterations(1, 8)
    assert result["iterations_source"] == "automatic"
    assert result["oracle_calls_per_shot"] == 3
    [(args, _)] = calls["theory_success"]
    assert args == (1, 24, 3)
    assert result["theory_success_percent"] == pytest.approx(
        grover_solver.theory_success(1, 24, 3) * 100
    )
    # the real threshold-search circuit: oracle from matrix and K, valid-tour start/diffuser
    [(args, _)] = calls["threshold_oracle"]
    assert np.array_equal(args[0], matrix) and args[1] == pytest.approx(44.085)
    [(args, kwargs)] = calls["grover_circuit"]
    assert args == (("oracle", result["threshold_km"]), 8, 3)
    assert kwargs == {"start": ("start", 5), "reflect": ("reflect", 5)}
    # simulator: default 4,096 shots, the seed, the matrix-product-state method
    [(args, kwargs)] = calls["run_circuit"]
    assert kwargs == {"shots": 4096, "seed": 11, "method": "matrix_product_state"}
    assert calls["fastest_method"][0][0] == (True,)
    # result fields from the measured counts and the transpiled resources
    assert result["route"] == [0, 2, 4, 3, 1, 0] and result["is_valid"] is True
    assert result["distance_km"] == pytest.approx(44.085)
    assert result["optimality_gap_percent"] == 0.0 and result["meets_threshold"] is True
    assert result["shots"] == 4096 and result["seed"] == 11
    assert result["success_probability_percent"] == pytest.approx(4000 / 4096 * 100)
    assert result["valid_rate_percent"] == 100.0 and result["valid_shots"] == 4096
    assert result["simulator"]["method"] == "matrix_product_state"
    assert result["simulator"]["name"] == "aer"
    assert (result["qubits"], result["circuit_depth"]) == (26, 1234)
    assert (result["gate_count"], result["cx_count"]) == (5678, 910)
    assert result["route_qubits"] == 8
    assert result["search_space"] == "valid_tours"
    assert result["oracle"] == "threshold_oracle" and result["stage"] == "B"
    assert result["top_tours"][0] == {
        "route": [0, 2, 4, 3, 1, 0],
        "count": 4000,
        "distance_km": pytest.approx(44.085),
        "meets_threshold": True,
    }
    pre = result["classical_preprocessing"]
    assert pre["tours_evaluated"] == 24 and pre["optimum_km"] == pytest.approx(44.085)
    assert any("default threshold" in use for use in pre["used_for"])
    assert "never the list of tours" in pre["oracle_input"]


def test_grover_runs_brute_force_once(grover_spy, monkeypatch):
    real, count = algorithms.solve_brute_force, []

    def counted(matrix):
        count.append(1)
        return real(matrix)

    monkeypatch.setattr(algorithms, "solve_brute_force", counted)
    algorithms.run_grover_adapter(
        load_matrix(PHNOM_PENH_MATRIX_PATH), GroverConfig(seed=1)
    )
    assert len(count) == 1


def test_grover_manual_iterations(grover_spy):
    matrix = load_matrix(PHNOM_PENH_MATRIX_PATH)
    result = algorithms.run_grover_adapter(matrix, GroverConfig(iterations=2, seed=1))
    calls = grover_spy["calls"]
    assert result["iterations"] == 2 and result["iterations_source"] == "manual"
    assert result["oracle_calls_per_shot"] == 2
    assert "optimal_iterations" not in calls
    assert calls["grover_circuit"][0][0][2] == 2
    assert result["theory_success_percent"] == pytest.approx(
        grover_solver.theory_success(1, 24, 2) * 100
    )


def test_grover_requested_shots_and_seed_reach_the_simulator(grover_spy):
    matrix = load_matrix(PHNOM_PENH_MATRIX_PATH)
    result = algorithms.run_grover_adapter(matrix, GroverConfig(shots=1000, seed=42))
    [(_, kwargs)] = grover_spy["calls"]["run_circuit"]
    assert kwargs == {"shots": 1000, "seed": 42, "method": "matrix_product_state"}
    assert result["shots"] == 1000 and result["seed"] == 42
    assert result["seed_source"] == "user"


def test_grover_user_threshold_and_optimality_gap(grover_spy):
    """A user K above the optimum marks several tours; the most measured tour here is the
    second shortest, so the gap is its distance over the optimum."""
    matrix = load_matrix(PHNOM_PENH_MATRIX_PATH)
    ranked = sorted(solve_brute_force(matrix)[2], key=lambda r: r[1])
    (second, second_km), optimum = ranked[1], ranked[0][1]
    grover_spy["loaded"]["run_circuit"] = lambda circuit, shots, seed, method: {
        encode_tour(second, 5): shots
    }
    result = algorithms.run_grover_adapter(
        matrix, GroverConfig(threshold_km=second_km, seed=3)
    )
    marked = sum(1 for _, cost in ranked if cost <= second_km + 1e-9)
    assert result["threshold_source"] == "user" and result["marked_tours"] == marked
    assert grover_spy["calls"]["optimal_iterations"][0][0] == (marked, 24)
    assert result["route"] == route_of(second) and result["meets_threshold"] is True
    assert result["optimality_gap_percent"] == pytest.approx(
        (second_km - optimum) / optimum * 100
    )
    assert result["optimality_gap_percent"] == pytest.approx(1.2838834070545433)
    assert not any(
        "default threshold" in u for u in result["classical_preprocessing"]["used_for"]
    )


def test_grover_threshold_below_the_optimum_runs_no_circuit(grover_spy):
    matrix = load_matrix(PHNOM_PENH_MATRIX_PATH)
    result = algorithms.run_grover_adapter(
        matrix, GroverConfig(threshold_km=10, seed=1)
    )
    assert result["route"] is None and result["distance_km"] is None
    assert result["is_valid"] is None and result["optimality_gap_percent"] is None
    assert result["marked_tours"] == 0 and result["shots"] == 0
    assert (
        result["iterations"] is None and "No circuit was run" in result["timing_note"]
    )
    for name in ("threshold_oracle", "grover_circuit", "run_circuit"):
        assert name not in grover_spy["calls"]


def route_of(tour):
    return [0, *tour, 0]


def test_grover_gap_does_not_depend_on_running_brute_force_too(grover_spy):
    """Grover's gap is measured against its own brute-force optimum of the same matrix, so it
    is the same, to the last bit, whether or not Brute Force runs in the same job, and equals
    the gap computed from that Brute Force result."""
    snapshot = _snapshot()
    ranked = sorted(solve_brute_force(snapshot.matrix())[2], key=lambda r: r[1])
    # Several tours can tie for the optimum: take the first one that is strictly longer.
    second, second_km = next((t, c) for t, c in ranked if c > ranked[0][1])
    grover_spy["loaded"]["run_circuit"] = lambda circuit, shots, seed, method: {
        encode_tour(second, 5): shots
    }
    manager = RunManager(InlineExecutor(), algorithms.ADAPTERS)
    alone = manager.submit(
        snapshot, RunRequest(matrix_id=snapshot.id, algorithms=["grover"])
    )
    both = manager.submit(
        snapshot,
        RunRequest(matrix_id=snapshot.id, algorithms=["brute_force", "grover"]),
    )
    gap_alone = alone.steps["grover"]["result"]["optimality_gap_percent"]
    gap_both = both.steps["grover"]["result"]["optimality_gap_percent"]
    best_km = both.steps["brute_force"]["result"]["distance_km"]
    assert gap_alone == gap_both == (second_km - best_km) / best_km * 100
    assert gap_alone > 0


def test_compare_brute_force_and_grover_with_the_real_circuit(client):
    """End to end: the real oracle, simulated on Aer (matrix product state), next to Brute
    Force on the same snapshot. Brute Force's result is the same as running it alone."""
    data = make_matrix(client, start="a")
    result = run(
        client, data["matrix_id"], ["brute_force", "grover"], {"grover": {"seed": 5}}
    )
    assert result["status"] == "succeeded", result
    matrix = np.array(data["distances_km"])
    brute = result["steps"]["brute_force"]["result"]
    alone = algorithms.run_brute_force(matrix)
    strip = lambda r: {k: v for k, v in r.items() if k != "execution_time_s"}
    assert strip(brute) == strip(alone)

    grover = result["steps"]["grover"]["result"]
    optimum = brute["distance_km"]
    marked = sum(1 for t in brute["all_tours"] if t["distance_km"] <= optimum + 1e-9)
    assert grover["threshold_km"] == pytest.approx(optimum)
    assert grover["marked_tours"] == marked and grover["total_tours"] == 24
    assert grover["iterations"] == grover_solver.optimal_iterations(marked, 24)
    assert grover["shots"] == 4096 and grover["seed"] == 5
    assert grover["simulator"] == {
        "name": "aer",
        "method": "matrix_product_state",
        "backend": "qiskit_aer.AerSimulator",
    }
    theory = grover_solver.theory_success(marked, 24, grover["iterations"]) * 100
    assert grover["theory_success_percent"] == pytest.approx(theory)
    # 4,096 shots: sd < 1 pt
    assert abs(grover["success_probability_percent"] - theory) < 5
    # valid-tour start state: (nearly) all valid
    assert grover["valid_rate_percent"] >= 99.0
    if grover["meets_threshold"]:  # K = optimum: a tour <= K is optimal
        assert grover["optimality_gap_percent"] == pytest.approx(0.0, abs=1e-9)
    assert grover["route_qubits"] == 8 and grover["qubits"] > 8
    for key in ("circuit_depth", "gate_count", "cx_count"):
        assert isinstance(grover[key], int) and grover[key] > 0


def test_search_maps_results_and_caches(client, http):
    first = client.post(
        "/api/locations/search", json={"query": "Independence  Monument"}
    )
    assert first.status_code == 200
    body = first.json()
    assert body["cached"] is False and body["provider"] == "nominatim"
    [place] = body["results"]
    assert place == {
        "id": "osm:way:42",
        "name": "Independence Monument",
        "display_name": "Independence Monument, Phnom Penh, Cambodia",
        "lat": 11.5564,
        "lng": 104.9282,
        "kind": "monument",
    }
    _url, params, headers = http.calls[0]
    assert params["format"] == "jsonv2" and params["limit"] == 5
    assert params["accept-language"] == "en"
    assert "atsp-route-optimization" in headers["User-Agent"]
    again = client.post(
        "/api/locations/search", json={"query": "independence monument"}
    )
    assert again.json()["cached"] is True and len(http.calls) == 1
    assert (
        client.post("/api/locations/search", json={"query": " a "}).status_code == 422
    )


def test_disabled_geocoder(http):
    settings = Settings(geocoder="disabled", osrm_min_interval_s=0)
    client = TestClient(
        create_app(settings, build_services(settings, InlineExecutor(), http))
    )
    r = client.post("/api/locations/search", json={"query": "market"})
    assert r.status_code == 502 and "disabled" in r.json()["error"]["message"]
    assert client.get("/api/capabilities").json()["geocoder"]["enabled"] is False


def test_throttle_and_cache_expiry():
    now = [100.0]
    slept = []
    throttle = Throttle(
        1.0,
        clock=lambda: now[0],
        sleep=lambda s: (slept.append(s), now.__setitem__(0, now[0] + s)),
    )
    throttle.wait()
    now[0] += 0.25
    throttle.wait()
    assert slept == [pytest.approx(0.75)]
    cache = TTLCache(maxsize=2, ttl_s=10, clock=lambda: now[0])
    cache.set("x", 1)
    cache.set("y", 2)
    cache.set("z", 3)
    assert cache.get("x") is None and cache.get("z") == 3  # least recently used evicted
    now[0] += 11
    assert cache.get("z") is None  # expired


def test_route_geometry(client, http):
    data = make_matrix(client, start="a")
    route = [0, 2, 4, 3, 1, 0]
    r = client.post(
        "/api/routes/geometry", json={"matrix_id": data["matrix_id"], "route": route}
    )
    assert r.status_code == 200, r.text
    geo = r.json()
    ordered = [data["locations"][i] for i in route]
    # lat,lng order
    assert geo["coordinates"] == [[p["lat"], p["lng"]] for p in ordered]
    expected = sum(data["distances_km"][a][b] for a, b in pairwise(route))
    assert geo["matrix_distance_km"] == pytest.approx(expected)
    assert geo["geometry_distance_km"] == pytest.approx(expected)
    assert len(geo["legs_km"]) == 5 and geo["cached"] is False
    calls = len(http.calls)
    assert client.post(
        "/api/routes/geometry", json={"matrix_id": data["matrix_id"], "route": route}
    ).json()["cached"]
    assert len(http.calls) == calls
    for bad in ([0, 1, 2, 3, 4], [1, 2, 3, 4, 0, 1], [0, 1, 1, 3, 4, 0]):
        r = client.post(
            "/api/routes/geometry", json={"matrix_id": data["matrix_id"], "route": bad}
        )
        assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_route"


def _snapshot():
    from atsp.api.matrices import build_snapshot
    from atsp.api.providers import OSRMClient

    osrm = OSRMClient("http://osrm", "driving", "test", FakeHttp(), Throttle(0))
    return build_snapshot(
        MatrixRequest(locations=PLACES, start_id="a"), osrm, snap_warning_m=250
    )
