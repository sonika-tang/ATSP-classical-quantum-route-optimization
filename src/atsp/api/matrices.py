"""Distance-matrix snapshots built from the OSRM Table API for five user-selected locations.

Order: index 0 is the chosen start (the solvers' fixed start city, core.START), followed by the
other locations in the order the user selected them. Row = origin, column = destination, in km.

A missing road distance (OSRM returns null) is NEVER replaced by a straight-line estimate: the
snapshot is stored with that cell as null, `complete = false` and the pair listed in
`unreachable_pairs`, and no algorithm may run on it. Complete tables are validated with
atsp.data_fetch.distances_to_km, the same check used for data/phnom_penh_matrix.csv (which this
module never reads or writes).
"""

import threading
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import numpy as np

from atsp.api.errors import ApiError
from atsp.api.providers import OSRMClient
from atsp.api.schemas import MatrixRequest
from atsp.core import START
from atsp.data_fetch import DECIMALS, count_asymmetric_pairs, distances_to_km


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass
class MatrixSnapshot:
    id: str
    created_at: str
    start_id: str
    selection_order: list[str]  # location ids as the user selected them
    locations: list[dict]  # matrix order: index, id, name, lat, lng, snapped
    distances_km: list[list[float | None]]
    unreachable_pairs: list[dict]
    provider: dict
    warnings: list[str] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return not self.unreachable_pairs

    @property
    def order(self) -> list[str]:
        return [location["id"] for location in self.locations]

    def matrix(self) -> np.ndarray:
        """The km matrix for the solvers. Raises ApiError if a road distance is missing."""
        if not self.complete:
            raise ApiError(
                409,
                "matrix_incomplete",
                "This matrix has unreachable location pairs; replace those locations and "
                "generate a new matrix.",
                self.unreachable_pairs,
            )
        return np.array(self.distances_km, dtype=float)

    def to_json(self) -> dict[str, Any]:
        matrix = None if not self.complete else self.matrix()
        return {
            "matrix_id": self.id,
            "created_at": self.created_at,
            "start_id": self.start_id,
            "start_index": START,
            "order": self.order,
            "selection_order": self.selection_order,
            "locations": self.locations,
            "distances_km": self.distances_km,
            "units": "km",
            "directed": True,
            "complete": self.complete,
            "unreachable_pairs": self.unreachable_pairs,
            "asymmetric_pairs": None
            if matrix is None
            else count_asymmetric_pairs(matrix),
            "provider": self.provider,
            "warnings": self.warnings,
        }


def build_snapshot(
    request: MatrixRequest, osrm: OSRMClient, snap_warning_m: float
) -> MatrixSnapshot:
    """Call the OSRM Table API once and turn the answer into a validated snapshot."""
    by_id = {location.id: location for location in request.locations}
    ordered = [by_id[request.start_id]] + [
        location for location in request.locations if location.id != request.start_id
    ]
    names = [location.name for location in ordered]
    payload = osrm.table([(location.lat, location.lng) for location in ordered])

    n = len(ordered)
    rows = [list(row) for row in payload["distances"]]
    if len(rows) != n or any(len(row) != n for row in rows):
        raise ApiError(
            502, "provider_error", f"OSRM returned a table that is not {n} x {n}."
        )

    unreachable = [
        {
            "from": i,
            "to": j,
            "from_id": ordered[i].id,
            "to_id": ordered[j].id,
            "from_name": names[i],
            "to_name": names[j],
        }
        for i in range(n)
        for j in range(n)
        if i != j and rows[i][j] is None
    ]
    if unreachable:
        distances: list[list[float | None]] = [
            [
                0.0 if i == j else (None if v is None else round(v / 1000.0, DECIMALS))
                for j, v in enumerate(row)
            ]
            for i, row in enumerate(rows)
        ]
    else:
        try:
            distances = distances_to_km(rows, names).tolist()
        except ValueError as error:  # e.g. two points snap to the same road position
            raise ApiError(422, "invalid_matrix", str(error)) from error

    sources = payload.get("sources") or [{}] * n
    locations, warnings = [], []
    for index, (location, source) in enumerate(zip(ordered, sources, strict=True)):
        snapped = None
        if source.get("location"):
            lng, lat = source["location"]
            snapped = {
                "lat": float(lat),
                "lng": float(lng),
                "distance_m": float(source.get("distance") or 0.0),
                "road": source.get("name") or None,
            }
            if snapped["distance_m"] > snap_warning_m:
                warnings.append(
                    f"{location.name} is {snapped['distance_m']:.0f} m from the nearest "
                    "road; distances are measured from that road point."
                )
        locations.append(
            {
                "index": index,
                "id": location.id,
                "name": location.name,
                "lat": location.lat,
                "lng": location.lng,
                "snapped": snapped,
            }
        )

    return MatrixSnapshot(
        id=f"mx_{uuid.uuid4().hex[:12]}",
        created_at=now_iso(),
        start_id=request.start_id,
        selection_order=[location.id for location in request.locations],
        locations=locations,
        distances_km=distances,
        unreachable_pairs=unreachable,
        provider={
            "name": "osrm",
            "service": "table",
            "base_url": osrm.base_url,
            "profile": osrm.profile,
            "metric": "distance",
            "attribution": osrm.attribution,
        },
        warnings=warnings,
    )


class MatrixStore:
    """In-memory snapshots (lost when the server restarts)."""

    def __init__(self) -> None:
        self._items: dict[str, MatrixSnapshot] = {}
        self._lock = threading.Lock()

    def add(self, snapshot: MatrixSnapshot) -> None:
        with self._lock:
            self._items[snapshot.id] = snapshot

    def get(self, matrix_id: str) -> MatrixSnapshot:
        with self._lock:
            snapshot = self._items.get(matrix_id)
        if snapshot is None:
            raise ApiError(
                404, "matrix_not_found", f"No distance matrix {matrix_id!r}."
            )
        return snapshot
