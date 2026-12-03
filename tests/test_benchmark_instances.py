"""atsp.experiments.benchmark_instances: the 5-instance registry, the seeded synthetic
generators and the one-request OSRM fetch. Everything is written to tmp_path; the network is
replaced by a fake (tests must never call the OSRM server)."""

import json

import numpy as np
import pytest

from atsp import data_fetch
from atsp.bruteforce import solve_brute_force
from atsp.core import load_matrix
from atsp.experiments import benchmark_instances as reg


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("tests must not use the network")

    monkeypatch.setattr(data_fetch.requests, "get", refuse)


def synthetic_spec(tmp_path, generator="road_like", seed=4001, instance_id="I4"):
    return reg.InstanceSpec(
        instance_id,
        reg.SYNTHETIC,
        "test instance",
        tmp_path / f"{instance_id}.csv",
        tmp_path / f"{instance_id}.meta.json",
        generator=generator,
        seed=seed,
    )


def sorted_costs(matrix):
    return np.sort([cost for _, cost in solve_brute_force(matrix)[2]])


# ---------------------------------------------------------------- registry


def test_registry_has_five_instances_with_i1_primary():
    ids = [spec.id for spec in reg.INSTANCES]
    assert ids == ["I1", "I2", "I3", "I4", "I5"]
    assert reg.PRIMARY_INSTANCE == "I1"
    kinds = {spec.id: spec.kind for spec in reg.INSTANCES}
    assert kinds == {
        "I1": "real",
        "I2": "real",
        "I3": "real",
        "I4": "synthetic",
        "I5": "synthetic",
    }
    assert reg.instance_by_id("I5").generator == "near_tie"
    with pytest.raises(KeyError):
        reg.instance_by_id("I9")


def test_registry_paths_are_distinct():
    paths = [spec.matrix_path for spec in reg.INSTANCES]
    assert len(set(paths)) == 5


# --------------------------------------------------------------- generators


def test_road_like_is_deterministic_and_asymmetric():
    a, details_a = reg.generate_road_like(4001)
    b, details_b = reg.generate_road_like(4001)
    np.testing.assert_array_equal(a, b)
    assert details_a == details_b
    assert a.shape == (5, 5)
    assert np.all(np.diag(a) == 0)
    off = a[~np.eye(5, dtype=bool)]
    assert np.all(off > 0)
    assert not np.allclose(a, a.T)
    np.testing.assert_array_equal(a, np.round(a, reg.DECIMALS))
    assert not np.array_equal(a, reg.generate_road_like(4002)[0])


def test_near_tie_has_a_unique_optimum_within_one_percent():
    matrix, details = reg.generate_near_tie(5001)
    costs = sorted_costs(matrix)
    gap = (costs[1] - costs[0]) / costs[0]
    assert 0 < gap <= reg.NEAR_TIE_MAX_GAP
    assert details["second_best_gap"] == pytest.approx(gap)
    np.testing.assert_array_equal(matrix, reg.generate_near_tie(5001)[0])


# ------------------------------------------------------------ generate_instance


def test_generate_writes_then_verifies_and_never_overwrites(tmp_path):
    spec = synthetic_spec(tmp_path)
    assert "wrote" in reg.generate_instance(spec)
    expected, _ = reg.generate_road_like(4001)
    np.testing.assert_array_equal(load_matrix(spec.matrix_path), expected)
    meta = json.loads(spec.meta_path.read_text("utf-8"))
    assert meta["seed"] == 4001 and meta["kind"] == "synthetic"
    assert meta["attribution"] is None

    assert "already exists and matches" in reg.generate_instance(spec)

    other = synthetic_spec(tmp_path, seed=4002)  # same file, different seed
    before = spec.matrix_path.read_bytes()
    with pytest.raises(RuntimeError, match="never overwritten"):
        reg.generate_instance(other)
    assert spec.matrix_path.read_bytes() == before


def test_generate_refuses_a_real_instance(tmp_path):
    with pytest.raises(ValueError):
        reg.generate_instance(reg.instance_by_id("I2"))


def test_check_and_describe_a_generated_instance(tmp_path):
    spec = synthetic_spec(tmp_path, generator="near_tie", seed=5001, instance_id="I5")
    reg.generate_instance(spec)
    matrix = reg.check_instance(spec)
    facts = reg.describe_instance(spec, matrix)
    costs = sorted_costs(matrix)
    assert facts["optimal_distance"] == pytest.approx(costs[0])
    assert facts["num_optimal_tours"] == 1
    assert 0 < facts["second_best_gap_percent"] <= 1.0
    assert facts["uniform_p_valid"] == pytest.approx(24 / 2**16)
    assert facts["uniform_p_optimal"] == pytest.approx(1 / 2**16)
    assert facts["penalty"]["penalty_weight"] > 0
    assert len(facts["sha256"]) == 64


def test_check_rejects_missing_and_symmetric(tmp_path):
    spec = synthetic_spec(tmp_path)
    with pytest.raises(FileNotFoundError, match="instances generate"):
        reg.check_instance(spec)
    symmetric = np.array(
        [
            [0, 1, 2, 3, 4],
            [1, 0, 5, 6, 7],
            [2, 5, 0, 8, 9],
            [3, 6, 8, 0, 1],
            [4, 7, 9, 1, 0],
        ],
        dtype=float,
    )
    reg._save_matrix(symmetric, reg.synthetic_names("I4"), spec.matrix_path)
    with pytest.raises(ValueError, match="symmetric"):
        reg.check_instance(spec)


def test_instance_status_reports_missing_files(tmp_path):
    rows = reg.instance_status([synthetic_spec(tmp_path)])
    assert rows[0]["status"] == "missing/invalid"


# ------------------------------------------------------------------- fetch

LOCATIONS = "name,lat,lon\nS,11.60,104.90\nA,11.57,104.92\nB,11.56,104.93\nC,11.55,104.91\nD,11.58,104.95\n"
METERS = [
    [0, 1500, 4200, 3100, 2600],
    [2300, 0, 1250, 1800, 2900],
    [3900, 1300, 0, 1700, 2100],
    [3000, 1900, 1600, 0, 2500],
    [2700, 2800, 2000, 2400, 0],
]


class FakeResponse:
    status_code = 200

    def __init__(self, payload):
        self._payload = payload
        self.text = json.dumps(payload)

    def json(self):
        return self._payload


def real_spec(tmp_path):
    return reg.InstanceSpec(
        "I2",
        reg.REAL,
        "test real instance",
        tmp_path / "I2_real.csv",
        tmp_path / "I2_real.meta.json",
        locations_path=tmp_path / "I2_locations.csv",
    )


def test_fetch_needs_the_locations_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="name,lat,lon"):
        reg.fetch_instance(real_spec(tmp_path))


def test_fetch_needs_exactly_five_locations(tmp_path):
    spec = real_spec(tmp_path)
    spec.locations_path.write_text(
        "name,lat,lon\nS,11.6,104.9\nA,11.5,104.9\n", "utf-8"
    )
    with pytest.raises(ValueError, match="exactly 5"):
        reg.fetch_instance(spec)


def test_fetch_makes_one_request_and_never_refetches(tmp_path, monkeypatch):
    spec = real_spec(tmp_path)
    spec.locations_path.write_text(LOCATIONS, "utf-8")
    urls = []

    def fake_get(url):
        urls.append(url)
        return FakeResponse({"code": "Ok", "distances": METERS})

    monkeypatch.setattr(data_fetch, "http_get", fake_get)
    assert "fetched" in reg.fetch_instance(spec)
    assert len(urls) == 1
    np.testing.assert_allclose(load_matrix(spec.matrix_path), np.array(METERS) / 1000)
    meta = json.loads(spec.meta_path.read_text("utf-8"))
    assert meta["attribution"] == reg.OSM_ATTRIBUTION
    assert meta["license"] == reg.OSM_LICENSE
    assert meta["instance"] == "I2"

    before = spec.matrix_path.read_bytes()
    assert "already exists" in reg.fetch_instance(spec)
    assert len(urls) == 1
    assert spec.matrix_path.read_bytes() == before


def test_real_instance_needs_the_attribution(tmp_path, monkeypatch):
    spec = real_spec(tmp_path)
    spec.locations_path.write_text(LOCATIONS, "utf-8")
    monkeypatch.setattr(
        data_fetch,
        "http_get",
        lambda url: FakeResponse({"code": "Ok", "distances": METERS}),
    )
    reg.fetch_instance(spec)
    meta = json.loads(spec.meta_path.read_text("utf-8"))
    meta["attribution"] = None
    spec.meta_path.write_text(json.dumps(meta), "utf-8")
    with pytest.raises(ValueError, match="attribution"):
        reg.check_instance(spec)
