"""Tests for atsp.data_fetch logic WITHOUT network access: the HTTP call is replaced by a fake.
The real saved files in data/ are checked by test_data_files.py; these tests only write to tmp_path."""

import json
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from atsp import data_fetch
from atsp.core import load_matrix

# Three fake locations. The spaces after the commas mimic the real locations.csv.
LOCATIONS_CSV = (
    "name,lat,lon\nStart,11.60, 104.90\nMarket, 11.57, 104.92\nPalace,11.56,104.93\n"
)
NAMES = ["Start", "Market", "Palace"]

# Asymmetric distances in METERS, row = from, column = to (as OSRM returns them).
# Pairs: 0-1 asymmetric (1500 vs 2300), 0-2 asymmetric (4200 vs 3900), 1-2 symmetric (1250).
METERS = [
    [0, 1500, 4200],
    [2300, 0, 1250],
    [3900, 1250, 0],
]
EXPECTED_KM = np.array(
    [
        [0, 1.5, 4.2],
        [2.3, 0, 1.25],
        [3.9, 1.25, 0],
    ]
)
EXPECTED_URL = (
    "https://router.project-osrm.org/table/v1/driving/"
    "104.9,11.6;104.92,11.57;104.93,11.56?annotations=distance"
)


class FakeResponse:
    """Just enough of requests.Response for data_fetch."""

    def __init__(self, payload=None, status_code=200, text=None):
        self.status_code = status_code
        self._payload = payload
        self.text = text if text is not None else json.dumps(payload)

    def json(self):
        if self._payload is None:
            raise ValueError("not JSON")
        return self._payload


def ok_payload(distances):
    return {"code": "Ok", "distances": distances, "sources": [], "destinations": []}


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Any real HTTP request in these tests is a bug: fail loudly instead of calling the server."""

    def refuse(*args, **kwargs):
        raise AssertionError("tests must not use the network")

    monkeypatch.setattr(data_fetch.requests, "get", refuse)


@pytest.fixture
def paths(tmp_path):
    locations = tmp_path / "locations.csv"
    locations.write_text(LOCATIONS_CSV, encoding="utf-8")
    return {
        "locations_path": locations,
        "matrix_path": tmp_path / "matrix.csv",
        "meta_path": tmp_path / "matrix.meta.json",
    }


@pytest.fixture
def fake_server(monkeypatch):
    """Replace data_fetch.http_get; set .response before fetching. Records every requested URL."""

    class Server:
        def __init__(self):
            self.response = FakeResponse(ok_payload(METERS))
            self.urls = []

        def get(self, url):
            self.urls.append(url)
            return self.response

    server = Server()
    monkeypatch.setattr(data_fetch, "http_get", server.get)
    return server


# ------------------------------------------------------------------ request


def test_build_url_uses_lon_lat_order(paths):
    locations = data_fetch.read_locations(paths["locations_path"])
    assert data_fetch.build_url(locations) == EXPECTED_URL


def test_fetch_makes_one_request_with_lon_lat(paths, fake_server):
    data_fetch.fetch_matrix(**paths)
    assert fake_server.urls == [EXPECTED_URL]


def test_http_get_is_one_get_with_timeout(monkeypatch):
    calls = []

    def fake_get(url, **kwargs):
        calls.append((url, kwargs))
        return FakeResponse(ok_payload(METERS))

    monkeypatch.setattr(data_fetch.requests, "get", fake_get)
    data_fetch.http_get(EXPECTED_URL)
    assert len(calls) == 1
    url, kwargs = calls[0]
    assert url == EXPECTED_URL
    assert kwargs["timeout"] == 30


# ------------------------------------------------------------------- matrix


def test_meters_to_km_without_transpose(paths, fake_server):
    table = data_fetch.fetch_matrix(**paths)
    saved = load_matrix(paths["matrix_path"])
    np.testing.assert_allclose(saved, EXPECTED_KM)
    np.testing.assert_allclose(table.to_numpy(), EXPECTED_KM)
    # Row = from, column = to: Start -> Market is 1.5 km, Market -> Start is 2.3 km.
    assert saved[0][1] == 1.5
    assert saved[1][0] == 2.3


def test_saved_csv_format(paths, fake_server):
    data_fetch.fetch_matrix(**paths)
    table = pd.read_csv(paths["matrix_path"], index_col=0)
    assert table.index.name == "from/to"
    assert list(table.index) == NAMES
    assert list(table.columns) == NAMES


def test_counts_asymmetric_pairs(paths, fake_server, capsys):
    data_fetch.fetch_matrix(**paths)
    assert "2 of 3 pairs are asymmetric" in capsys.readouterr().out


def test_symmetric_matrix_warns_but_saves(paths, fake_server):
    fake_server.response = FakeResponse(
        ok_payload([[0, 1000, 2000], [1000, 0, 3000], [2000, 3000, 0]])
    )
    with pytest.warns(UserWarning, match="symmetric"):
        data_fetch.fetch_matrix(**paths)
    assert paths["matrix_path"].exists()


# ------------------------------------------------------------------- errors


@pytest.mark.parametrize(
    "response, expected_in_message",
    [
        (
            FakeResponse({"code": "InvalidQuery", "message": "Query string malformed"}),
            "InvalidQuery",
        ),
        (FakeResponse({"code": "NoTable", "message": "No table found"}), "NoTable"),
        (
            FakeResponse(None, status_code=429, text="Too Many Requests"),
            "Too Many Requests",
        ),
        (FakeResponse({"code": "InvalidUrl"}, status_code=400), "400"),
        (
            FakeResponse(None, status_code=200, text="<html>oops</html>"),
            "<html>oops</html>",
        ),
    ],
    ids=["invalid-query", "no-table", "http-429", "http-400", "not-json"],
)
def test_bad_response_raises_and_saves_nothing(
    paths, fake_server, response, expected_in_message
):
    fake_server.response = response
    with pytest.raises(data_fetch.OSRMError, match=expected_in_message):
        data_fetch.fetch_matrix(**paths)
    assert not paths["matrix_path"].exists()
    assert not paths["meta_path"].exists()


def test_null_distance_raises(paths, fake_server):
    fake_server.response = FakeResponse(
        ok_payload([[0, None, 4200], [2300, 0, 1250], [3900, 1250, 0]])
    )
    with pytest.raises(ValueError, match="move that point closer to a road") as error:
        data_fetch.fetch_matrix(**paths)
    assert "'Start' -> 'Market'" in str(error.value)
    assert not paths["matrix_path"].exists()


def test_nonzero_diagonal_raises(paths, fake_server):
    fake_server.response = FakeResponse(
        ok_payload([[0, 1500, 4200], [2300, 7, 1250], [3900, 1250, 0]])
    )
    with pytest.raises(ValueError, match="Diagonal"):
        data_fetch.fetch_matrix(**paths)
    assert not paths["matrix_path"].exists()


def test_wrong_shape_raises(paths, fake_server):
    fake_server.response = FakeResponse(ok_payload([[0, 1500], [2300, 0]]))
    with pytest.raises(ValueError, match="3 x 3"):
        data_fetch.fetch_matrix(**paths)


def test_zero_distance_between_different_locations_raises(paths, fake_server):
    fake_server.response = FakeResponse(
        ok_payload([[0, 0, 4200], [2300, 0, 1250], [3900, 1250, 0]])
    )
    with pytest.raises(ValueError, match="same road point"):
        data_fetch.fetch_matrix(**paths)


# --------------------------------------------------------------------- meta


def test_meta_contents(paths, fake_server):
    data_fetch.fetch_matrix(**paths)
    meta = json.loads(paths["meta_path"].read_text(encoding="utf-8"))

    assert meta["source"] == "OSRM demo server, OpenStreetMap data"
    assert meta["attribution"] == "© OpenStreetMap contributors"
    assert meta["profile"] == "driving"
    assert meta["metric"] == "distance"
    assert meta["units"] == "km"
    # Request URL is stored without the coordinates.
    assert meta["request_url"].startswith(
        "https://router.project-osrm.org/table/v1/driving/"
    )
    assert "104.9" not in meta["request_url"] and "11.6" not in meta["request_url"]
    # fetched_at is an ISO timestamp with a timezone offset.
    assert datetime.fromisoformat(meta["fetched_at"]).tzinfo is not None
    # A copy of locations.csv, in order, with the spaces stripped.
    assert meta["locations"] == [
        {"name": "Start", "lat": 11.60, "lon": 104.90},
        {"name": "Market", "lat": 11.57, "lon": 104.92},
        {"name": "Palace", "lat": 11.56, "lon": 104.93},
    ]
    # Same keys that tests/test_data_files.py requires of the real file.
    assert {
        "source",
        "attribution",
        "fetched_at",
        "profile",
        "metric",
        "units",
        "locations",
    } <= meta.keys()


def test_real_locations_file_builds_a_valid_url():
    """The committed data/locations.csv parses and gives a lon,lat URL (no request is made)."""
    locations = data_fetch.read_locations()
    url = data_fetch.build_url(locations)
    coordinates = url.split("/driving/")[1].split("?")[0].split(";")
    assert len(coordinates) == len(locations)
    for pair in coordinates:
        lon, lat = map(float, pair.split(","))
        assert 104.6 < lon < 105.2 and 11.3 < lat < 11.8, "lon,lat swapped?"
