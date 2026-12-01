"""Consistency checks for the files in data/ (formats in data/README.md).

Location i must be row i of locations.csv, row/column i of the matrix and entry i of the metadata.
Checks for files that do not exist yet are skipped; they run automatically once the data is fetched.
"""

import json

import numpy as np
import pandas as pd
import pytest

from atsp.core import (
    LOCATIONS_PATH,
    PHNOM_PENH_MATRIX_PATH,
    PHNOM_PENH_META_PATH,
    TOY_MATRIX_PATH,
    load_matrix,
)

NUM_LOCATIONS = 5  # 1 fixed start + 4 stops
LAT_RANGE = (11.3, 11.8)  # box around Phnom Penh; catches swapped lat/lon
LON_RANGE = (104.6, 105.2)
META_KEYS = {
    "source",
    "attribution",
    "fetched_at",
    "profile",
    "metric",
    "units",
    "locations",
}


@pytest.fixture
def locations() -> pd.DataFrame:
    table = pd.read_csv(LOCATIONS_PATH)
    if table.empty:
        pytest.skip("data/locations.csv has no rows yet")
    return table


@pytest.fixture
def real_matrix() -> pd.DataFrame:
    if not PHNOM_PENH_MATRIX_PATH.exists():
        pytest.skip("real matrix not fetched yet")
    return pd.read_csv(PHNOM_PENH_MATRIX_PATH, index_col=0)


# Always checked.


def test_locations_header():
    assert list(pd.read_csv(LOCATIONS_PATH).columns) == ["name", "lat", "lon"]


def test_toy_matrix_header_cell():
    assert pd.read_csv(TOY_MATRIX_PATH, index_col=0).index.name == "from/to"


# Checked once locations.csv has rows.


def test_locations_rows(locations):
    assert len(locations) == NUM_LOCATIONS
    assert locations["name"].notna().all(), "every location needs a name"
    assert locations["name"].is_unique, "location names must be unique"
    assert locations["lat"].between(*LAT_RANGE).all(), (
        "lat outside Phnom Penh: lat/lon swapped?"
    )
    assert locations["lon"].between(*LON_RANGE).all(), (
        "lon outside Phnom Penh: lat/lon swapped?"
    )


# Checked once the real matrix is fetched.


def test_real_matrix_format(real_matrix):
    assert real_matrix.index.name == "from/to"
    matrix = load_matrix(
        PHNOM_PENH_MATRIX_PATH
    )  # square, no gaps, zero diagonal, labels match
    off_diagonal = matrix[~np.eye(len(matrix), dtype=bool)]
    assert (off_diagonal > 0).all(), "distances between different locations must be > 0"
    assert not np.allclose(matrix, matrix.T), (
        "matrix is symmetric; expected d[i][j] != d[j][i]"
    )


def test_real_matrix_labels_match_locations(real_matrix, locations):
    names = list(locations["name"])
    stale = "locations.csv changed after fetching: re-run data_fetch"
    assert list(real_matrix.index) == names, stale
    assert list(real_matrix.columns) == names, stale


def test_real_matrix_metadata(real_matrix, locations):
    assert PHNOM_PENH_META_PATH.exists(), "every fetched matrix needs its .meta.json"
    meta = json.loads(PHNOM_PENH_META_PATH.read_text(encoding="utf-8"))
    assert META_KEYS <= meta.keys()
    assert meta["metric"] == "distance"
    assert meta["units"] == "km"
    stored = meta["locations"]
    assert [loc["name"] for loc in stored] == list(locations["name"])
    assert [loc["lat"] for loc in stored] == pytest.approx(list(locations["lat"]))
    assert [loc["lon"] for loc in stored] == pytest.approx(list(locations["lon"]))
