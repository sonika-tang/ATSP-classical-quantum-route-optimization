# Fetch a directed road-distance matrix for the locations in data/locations.csv from the OSRM public demo server

import json
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from atsp.core import (
    LOCATIONS_PATH,
    PHNOM_PENH_MATRIX_PATH,
    PHNOM_PENH_META_PATH,
    load_matrix,
)

OSRM_BASE_URL = "https://router.project-osrm.org"
PROFILE = "driving"
# The request URL without coordinates; the coordinates go where {coordinates} is.
REQUEST_URL_TEMPLATE = (
    f"{OSRM_BASE_URL}/table/v1/{PROFILE}/{{coordinates}}?annotations=distance"
)
TIMEOUT_SECONDS = 30
USER_AGENT = "atsp-quantum course project (python-requests)"

SOURCE = "OSRM demo server, OpenStreetMap data"
ATTRIBUTION = "© OpenStreetMap contributors"
DECIMALS = 3  # km rounded to 3 decimals = 1 m resolution


class OSRMError(RuntimeError):
    """The OSRM server did not answer with a usable distance table."""


# ----------------------------------------------------------------- locations


def read_locations(path: str | Path = LOCATIONS_PATH) -> pd.DataFrame:
    """Read locations.csv (columns name,lat,lon; first row = the start) and check it is usable."""
    table = pd.read_csv(path, skipinitialspace=True, encoding="utf-8")
    if list(table.columns) != ["name", "lat", "lon"]:
        raise ValueError(
            f"{path} must have the header name,lat,lon, got {list(table.columns)}."
        )
    if len(table) < 2:
        raise ValueError(f"{path} needs at least 2 locations, got {len(table)}.")
    table["name"] = table["name"].astype(str).str.strip()
    if not table["name"].is_unique:
        raise ValueError(
            f"Location names in {path} must be unique: {list(table['name'])}."
        )
    table["lat"] = table["lat"].astype(float)
    table["lon"] = table["lon"].astype(float)
    return table


def build_url(locations: pd.DataFrame) -> str:
    """OSRM table URL for all locations. OSRM wants lon,lat, so the CSV's lat,lon is swapped here."""
    coordinates = ";".join(
        f"{float(lon)},{float(lat)}"
        for lat, lon in zip(locations["lat"], locations["lon"])
    )
    return REQUEST_URL_TEMPLATE.format(coordinates=coordinates)


# ------------------------------------------------------------------- network


def http_get(url: str) -> requests.Response:
    """The only network call in this module (tests replace it). One GET, no retries."""
    return requests.get(
        url, timeout=TIMEOUT_SECONDS, headers={"User-Agent": USER_AGENT}
    )


def parse_response(response: requests.Response) -> dict:
    """Return the JSON body, or raise OSRMError if the status is not 200 or "code" is not "Ok"."""
    if response.status_code != 200:
        raise OSRMError(
            f"OSRM returned HTTP {response.status_code} (expected 200). Response: {response.text[:1000]}"
        )
    try:
        payload = response.json()
    except ValueError as error:
        raise OSRMError(
            f"OSRM did not return JSON. Response: {response.text[:1000]}"
        ) from error
    if payload.get("code") != "Ok":
        raise OSRMError(
            f'OSRM answered with code {payload.get("code")!r} (expected "Ok"). Response: {payload}'
        )
    if "distances" not in payload:
        raise OSRMError(
            f'OSRM response has no "distances" (was annotations=distance sent?). Response: {payload}'
        )
    return payload


# ---------------------------------------------------------------- validation


def distances_to_km(distances: list, names: list[str]) -> np.ndarray:
    """Turn OSRM's "distances" (meters, row = from, column = to) into a validated km matrix.

    OSRM already uses row = source, column = destination, so the array is NOT transposed.
    Raises ValueError for a wrong shape, a null (unroutable) entry, a non-zero diagonal or a
    zero distance between two different locations.
    """
    n = len(names)
    rows = [list(row) for row in distances]
    if len(rows) != n or any(len(row) != n for row in rows):
        raise ValueError(
            f"Expected a {n} x {n} distance table (one row/column per location), got {len(rows)} "
            f"rows with lengths {[len(row) for row in rows]}."
        )

    unroutable = [(i, j) for i in range(n) for j in range(n) if rows[i][j] is None]
    if unroutable:
        pairs = ", ".join(f"{names[i]!r} -> {names[j]!r}" for i, j in unroutable)
        raise ValueError(
            f"OSRM could not find a route for: {pairs}. One of these locations is probably not "
            "near a drivable road: move that point closer to a road in data/locations.csv."
        )

    matrix = np.round(np.array(rows, dtype=float) / 1000.0, DECIMALS)  # meters -> km
    if np.isnan(matrix).any():
        raise ValueError(
            "Distance table has NaN values: move that point closer to a road."
        )
    if not np.all(np.diag(matrix) == 0):
        raise ValueError(
            f"Diagonal must be 0 (distance from a place to itself), got {np.diag(matrix)} km."
        )
    off_diagonal = ~np.eye(n, dtype=bool)
    if not (matrix[off_diagonal] > 0).all():
        i, j = np.argwhere(off_diagonal & (matrix <= 0))[0]
        raise ValueError(
            f"Distance {names[i]!r} -> {names[j]!r} is {matrix[i, j]} km. Two locations snap to the same "
            "road point: move them further apart."
        )
    return matrix


def count_asymmetric_pairs(matrix: np.ndarray) -> int:
    """How many of the n(n-1)/2 pairs i < j have d[i][j] != d[j][i]."""
    upper = np.triu_indices(len(matrix), k=1)
    return int(np.count_nonzero(matrix[upper] != matrix.T[upper]))


# -------------------------------------------------------------------- saving


def build_meta(locations: pd.DataFrame, fetched_at: datetime) -> dict:
    """Metadata for phnom_penh_matrix.meta.json (format in data/README.md)."""
    return {
        "source": SOURCE,
        "attribution": ATTRIBUTION,
        "request_url": REQUEST_URL_TEMPLATE,
        "fetched_at": fetched_at.isoformat(timespec="seconds"),
        "profile": PROFILE,
        "metric": "distance",
        "units": "km",
        "locations": [
            {"name": name, "lat": float(lat), "lon": float(lon)}
            for name, lat, lon in zip(
                locations["name"], locations["lat"], locations["lon"]
            )
        ],
    }


def save_matrix(matrix: np.ndarray, names: list[str], path: str | Path) -> pd.DataFrame:
    """Write the matrix CSV: top-left cell "from/to", row labels = column labels = names."""
    table = pd.DataFrame(matrix, index=pd.Index(names, name="from/to"), columns=names)
    table.to_csv(path, encoding="utf-8", lineterminator="\n")
    return table


def save_meta(meta: dict, path: str | Path) -> None:
    Path(path).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


# ---------------------------------------------------------------- main steps


def fetch_matrix(
    locations_path: str | Path = LOCATIONS_PATH,
    matrix_path: str | Path = PHNOM_PENH_MATRIX_PATH,
    meta_path: str | Path = PHNOM_PENH_META_PATH,
) -> pd.DataFrame:
    """Fetch, validate and save the distance matrix. Returns it as a labelled DataFrame (km).

    Nothing is written unless the response and the matrix pass every check.
    """
    locations = read_locations(locations_path)
    names = list(locations["name"])
    n = len(names)

    url = build_url(locations)
    print(f"Requesting {n} x {n} driving distances from {OSRM_BASE_URL} ...")
    payload = parse_response(http_get(url))
    fetched_at = datetime.now().astimezone()

    matrix = distances_to_km(payload["distances"], names)

    pairs = n * (n - 1) // 2
    asymmetric = count_asymmetric_pairs(matrix)
    print(f"{asymmetric} of {pairs} pairs are asymmetric (d[i][j] != d[j][i]).")
    if asymmetric == 0:
        warnings.warn(
            "The matrix is symmetric: no pair has d[i][j] != d[j][i]. The ATSP needs at least one "
            "asymmetric pair (tests/test_data_files.py will fail). Consider other locations.",
            stacklevel=2,
        )

    table = save_matrix(matrix, names, matrix_path)
    save_meta(build_meta(locations, fetched_at), meta_path)
    load_matrix(
        matrix_path
    )  # re-read with the shared loader to make sure the file is valid
    print(f"Saved {matrix_path} and {meta_path}.")
    return table


def main() -> None:
    table = fetch_matrix()
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print("\nDistance matrix in km (row = from, column = to):")
        print(table.round(2))
    print(f"\nData: {SOURCE}. {ATTRIBUTION}")


if __name__ == "__main__":
    main()
