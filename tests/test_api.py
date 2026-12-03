"""REST API tests (atsp.api). External services are replaced by a fake http_get, so no test
touches the network. Algorithms run for real (Brute Force exactly, QAOA with a tiny budget)."""

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise

import numpy as np
import pytest
import requests
from fastapi.testclient import TestClient

from atsp.api import algorithms, qaoa_profile
from atsp.api.app import build_services, create_app
from atsp.api.config import Settings
from atsp.api.errors import ApiError
from atsp.api.providers import Throttle, TTLCache
from atsp.api.runs import InlineExecutor, RunManager
from atsp.api.schemas import GroverConfig, MatrixRequest, RunRequest
from atsp.bruteforce import solve_brute_force
from atsp.core import PHNOM_PENH_MATRIX_PATH, PROJECT_ROOT, load_matrix, tour_cost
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
    assert r.status_code == 202, r.text
    return r.json()


# ------------------------------------------------------------ health / capabilities


def test_health_and_capabilities(client):
    assert client.get("/api/health").json()["status"] == "ok"
    caps = client.get("/api/capabilities").json()
    assert caps["num_locations"] == 5
    assert caps["algorithms"]["brute_force"]["available"]
    qaoa = caps["algorithms"]["qaoa"]
    # optimizer / simulator / initialization are fixed by the benchmark, not offered as choices
    fixed = qaoa["fixed_configuration"]
    assert fixed["user_configurable"] is False
    assert (fixed["optimizer"], fixed["simulator"], fixed["initialization"]) == (
        "COBYLA",
        "aer",
        "random",
    )
    assert fixed["optimizer_settings"] == {
        "name": "COBYLA",
        "rhobeg": None,
        "tol": None,
    }
    assert fixed["benchmark"] == "results/archive/old_benchmark_v1"
    assert fixed["benchmark_id"] == "benchmark_20261202_134734"
    assert fixed["selection_report"] == "results/archive/old_benchmark_v1/REPORT.md"
    for removed in ("simulators", "optimizers", "optimizer_details", "initializations"):
        assert removed not in qaoa
    for removed in ("optimizer", "simulator", "initialization"):
        assert removed not in qaoa["parameters"]
    assert qaoa["parameters"]["p"] == {"default": 1, "minimum": 1, "maximum": 4}
    grover = caps["algorithms"]["grover"]
    assert grover["available"] is False and "feature/grover-oracle" in grover["reason"]
    assert caps["storage"].startswith("memory")
    assert {"qiskit", "qiskit_aer"} <= set(caps["versions"])


def test_fixed_profile_matches_the_benchmark_selection():
    """The backend constants are the configuration the benchmark selected and documented."""
    selection = json.loads(
        (PROJECT_ROOT / qaoa_profile.SELECTION_FILE).read_text(encoding="utf-8")
    )
    # selected_configuration.json is unchanged since the run, so it still names the folder
    # the benchmark was run in; the benchmark itself is identified by its id.
    assert selection["benchmark"].endswith(qaoa_profile.BENCHMARK_ID)
    assert selection["optimizer"] == qaoa_profile.OPTIMIZER
    assert selection["simulator"] == qaoa_profile.SIMULATOR
    assert selection["initialization"] == qaoa_profile.INITIALIZATION
    assert selection["optimizer_settings"] == qaoa_profile.optimizer_config().to_dict()
    assert (PROJECT_ROOT / qaoa_profile.REPORT_FILE).exists()
    config = json.loads(
        (PROJECT_ROOT / qaoa_profile.CONFIG_FILE).read_text(encoding="utf-8")
    )
    assert config["config_fingerprint"] == selection["config_fingerprint"]
    assert config["created_at"].startswith("2026-12-02T13:47:34")  # = BENCHMARK_ID
    assert config["optimizers"]["COBYLA"] == selection["optimizer_settings"]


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


# ------------------------------------------------------------------- matrices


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


# ----------------------------------------------------------------------- runs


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
    assert qaoa["shots"] == 128 and 0 <= qaoa["valid_rate_percent"] <= 100
    assert (
        len(qaoa["optimizer"]["convergence"]) == qaoa["optimizer"]["nfev_best_restart"]
    )
    assert qaoa["seed"] == 3 and qaoa["seed_source"] == "user"
    assert qaoa["simulator"]["simulator"] == "aer"
    assert qaoa["optimizer"]["name"] == "COBYLA"
    assert qaoa["optimizer"]["initialization"] == "random"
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
        {"optimizer": "ADAM"},
        {"optimizer": {"name": "COBYLA", "rhobeg": 0.5}},  # settings are fixed too
        {"simulator": "reference"},
        {"initialization": "layerwise"},
    ],
    ids=[
        "spsa",
        "adam",
        "cobyla-option",
        "reference",
        "layerwise",
    ],
)
def test_requests_cannot_override_the_fixed_configuration(client, override):
    """Normal API requests run only the benchmark-selected configuration: an override is
    rejected with a validation error, never silently replaced."""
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
    assert opt["initialization"] == qaoa_profile.INITIALIZATION
    assert opt["circuit_executions"] <= opt["evaluation_budget"] == budget
    assert opt["termination"] and opt["message"]
    assert opt["energy_source"] in ("recorded", "verified")
    assert qaoa["simulator"]["simulator"] == qaoa_profile.SIMULATOR
    assert qaoa["configuration"]["benchmark"] == qaoa_profile.BENCHMARK
    assert "optimizer" not in result["config"]["qaoa"]  # not a user setting any more


def test_optimizer_defaults_and_old_request_format(client):
    data = make_matrix(client, start="a")
    for qaoa in (  # older clients may still name the selected values
        {**TINY_QAOA},
        {**TINY_QAOA, "optimizer": "COBYLA"},  # old string form
        {**TINY_QAOA, "optimizer": {"name": "COBYLA"}},
        {**TINY_QAOA, "simulator": "aer", "initialization": "random"},
    ):
        result = run(client, data["matrix_id"], ["qaoa"], {"qaoa": qaoa})
        opt = result["steps"]["qaoa"]["result"]["optimizer"]
        assert opt["name"] == "COBYLA" and opt["config"] == {
            "name": "COBYLA",
            "rhobeg": None,
            "tol": None,
        }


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


def test_grover_is_reported_unavailable(client):
    data = make_matrix(client)
    r = client.post(
        "/api/optimization-runs",
        json={"matrix_id": data["matrix_id"], "algorithms": ["brute_force", "grover"]},
    )
    assert r.status_code == 409 and r.json()["error"]["code"] == "algorithm_unavailable"


def test_failures_are_reported_per_algorithm():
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


# --------------------------------------------------------------------- Grover


def test_grover_adapter_uses_the_teammate_api_when_present(monkeypatch):
    """Wiring check with stand-ins for the functions of feature/grover-oracle."""
    matrix = load_matrix(PHNOM_PENH_MATRIX_PATH)
    calls = {}

    class Circuit:
        def remove_final_measurements(self, inplace):
            return self

    fake = {
        "good_tours": lambda m, k: [(2, 4, 3, 1), (1, 3, 4, 2)],
        "optimal_iterations": lambda marked, qubits: 3,
        "lookup_oracle": lambda tours, n: ("oracle", tuple(tours), n),
        "grover_circuit": lambda oracle, m, r: calls.setdefault("circuit", Circuit()),
        "run_circuit": lambda c, shots, seed: {"00011110": shots - 4, "11111111": 4},
        "found_tours": lambda counts, n: {(2, 4, 3, 1): sum(counts.values()) - 4},
        "success_probability": lambda counts, tours, n: 0.75,
        "theory_success": lambda marked, m, r: 0.8,
        "transpiled_resources": lambda c: {
            "qubits": 8,
            "depth": 99,
            "gates": 300,
            "cx": 120,
        },
    }
    monkeypatch.setattr(algorithms, "_load_grover", lambda: fake)
    assert algorithms.grover_status()["available"]
    result = algorithms.run_grover_adapter(matrix, GroverConfig(shots=100, seed=1))
    assert result["route"] == [0, 2, 4, 3, 1, 0]
    assert result["distance_km"] == pytest.approx(44.085)
    assert result["marked_tours"] == 2 and result["iterations"] == 3
    assert result["success_probability_percent"] == 75.0
    assert result["threshold_source"] == "auto"
    assert result["threshold_km"] == algorithms.default_threshold_km(matrix)
    assert result["qubits"] == 8 and result["stage"] == "A"
    assert "not an independent search" in result["oracle_note"]


# ---------------------------------------------------------- search and geometry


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
    assert geo["coordinates"] == [
        [p["lat"], p["lng"]] for p in ordered
    ]  # lat,lng order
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
