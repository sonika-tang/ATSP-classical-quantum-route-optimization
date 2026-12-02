"""Adapters for the external OpenStreetMap services: geocoding (Nominatim) and road routing
(OSRM Table and Route APIs).

Every outgoing request goes through one injectable `http_get(url, params, headers)` function,
so tests replace it and never touch the network. Each service has a Throttle (minimum interval
between calls) because the public servers allow about one request per second, and geocoding
results are cached so a repeated search costs nothing. Searches are only sent when the user
submits them (no live autocomplete), as the Nominatim usage policy requires.
"""

import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from typing import Any

import requests

from atsp.data_fetch import ATTRIBUTION, OSRMError, parse_response

HttpGet = Callable[[str, dict | None, dict | None], requests.Response]
Coordinate = tuple[float, float]  # (lat, lng)


class ProviderError(RuntimeError):
    """An external service failed or returned something unusable."""


def make_http_get(timeout_s: float) -> HttpGet:
    """The real network call: one GET, no retries."""

    def http_get(url: str, params: dict | None, headers: dict | None):
        try:
            return requests.get(url, params=params, headers=headers, timeout=timeout_s)
        except requests.RequestException as error:
            raise ProviderError(f"Request to {url} failed: {error}") from error

    return http_get


class Throttle:
    """Blocks so that consecutive calls are at least `min_interval_s` apart (thread-safe)."""

    def __init__(
        self,
        min_interval_s: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.min_interval_s = min_interval_s
        self.clock, self.sleep = clock, sleep
        self._last: float | None = None
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            now = self.clock()
            if self._last is not None:
                remaining = self.min_interval_s - (now - self._last)
                if remaining > 0:
                    self.sleep(remaining)
                    now = self.clock()
            self._last = now


class TTLCache:
    """Small least-recently-used cache whose entries expire after `ttl_s` seconds."""

    def __init__(
        self,
        maxsize: int = 256,
        ttl_s: float = 24 * 3600,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.maxsize, self.ttl_s, self.clock = maxsize, ttl_s, clock
        self._items: OrderedDict[Any, tuple[float, Any]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: Any) -> Any | None:
        with self._lock:
            item = self._items.get(key)
            if item is None:
                return None
            stored_at, value = item
            if self.clock() - stored_at > self.ttl_s:
                del self._items[key]
                return None
            self._items.move_to_end(key)
            return value

    def set(self, key: Any, value: Any) -> None:
        with self._lock:
            self._items[key] = (self.clock(), value)
            self._items.move_to_end(key)
            while len(self._items) > self.maxsize:
                self._items.popitem(last=False)


# ------------------------------------------------------------------ geocoding


class DisabledGeocoder:
    name = "disabled"
    enabled = False

    def search(self, query: str, limit: int) -> tuple[list[dict], bool]:
        raise ProviderError(
            "Location search is disabled (ATSP_GEOCODER=disabled). Click the map instead."
        )


class NominatimGeocoder:
    """Forward geocoding with Nominatim's /search endpoint."""

    name = "nominatim"
    enabled = True

    def __init__(
        self,
        base_url: str,
        user_agent: str,
        http_get: HttpGet,
        throttle: Throttle,
        cache: TTLCache | None = None,
        email: str | None = None,
        language: str | None = "en",
    ):
        self.base_url = base_url.rstrip("/")
        self.user_agent, self.email, self.language = user_agent, email, language
        self.http_get, self.throttle = http_get, throttle
        self.cache = cache or TTLCache()

    def search(self, query: str, limit: int) -> tuple[list[dict], bool]:
        """(results, served_from_cache). Results: id, name, display_name, lat, lng, kind."""
        key = (" ".join(query.lower().split()), limit)
        cached = self.cache.get(key)
        if cached is not None:
            return cached, True
        params = {"q": query, "format": "jsonv2", "limit": limit}
        if (
            self.language
        ):  # names in this language when OSM has them (else the local name)
            params["accept-language"] = self.language
        if self.email:
            params["email"] = self.email
        self.throttle.wait()
        response = self.http_get(
            f"{self.base_url}/search", params, {"User-Agent": self.user_agent}
        )
        if response.status_code != 200:
            raise ProviderError(
                f"Nominatim returned HTTP {response.status_code}: {response.text[:300]}"
            )
        try:
            items = response.json()
        except ValueError as error:
            raise ProviderError("Nominatim did not return JSON.") from error
        results = [_nominatim_result(item) for item in items]
        self.cache.set(key, results)
        return results, False


def _nominatim_result(item: dict) -> dict:
    display = str(item.get("display_name", ""))
    name = str(item.get("name") or display.split(",")[0]).strip() or display
    osm_type, osm_id = item.get("osm_type"), item.get("osm_id")
    ident = (
        f"osm:{osm_type}:{osm_id}"
        if osm_type and osm_id
        else f"nominatim:{item.get('place_id')}"
    )
    return {
        "id": ident,
        "name": name,
        "display_name": display,
        "lat": float(item["lat"]),
        "lng": float(item["lon"]),
        "kind": item.get("type") or item.get("category"),
    }


# -------------------------------------------------------------------- routing


class OSRMClient:
    """OSRM Table (distance matrix) and Route (road geometry) APIs."""

    def __init__(
        self,
        base_url: str,
        profile: str,
        user_agent: str,
        http_get: HttpGet,
        throttle: Throttle,
    ):
        self.base_url, self.profile = base_url.rstrip("/"), profile
        self.user_agent, self.http_get, self.throttle = user_agent, http_get, throttle
        self.attribution = ATTRIBUTION

    def _coordinates(self, points: Sequence[Coordinate]) -> str:
        return ";".join(f"{lng:.6f},{lat:.6f}" for lat, lng in points)  # OSRM: lon,lat

    def _get(self, service: str, points: Sequence[Coordinate], params: dict):
        url = f"{self.base_url}/{service}/v1/{self.profile}/{self._coordinates(points)}"
        self.throttle.wait()
        return self.http_get(url, params, {"User-Agent": self.user_agent})

    def table(self, points: Sequence[Coordinate]) -> dict:
        """Distances in meters, row = origin, column = destination (null = no route)."""
        response = self._get("table", points, {"annotations": "distance"})
        try:
            return parse_response(response)  # shared with atsp.data_fetch
        except OSRMError as error:
            raise ProviderError(str(error)) from error

    def route(self, points: Sequence[Coordinate]) -> dict:
        """Driving route through the points in order: GeoJSON geometry, distance and legs."""
        response = self._get(
            "route",
            points,
            {"overview": "full", "geometries": "geojson", "steps": "false"},
        )
        if response.status_code != 200:
            raise ProviderError(
                f"OSRM route returned HTTP {response.status_code}: {response.text[:300]}"
            )
        try:
            payload = response.json()
        except ValueError as error:
            raise ProviderError("OSRM route did not return JSON.") from error
        if payload.get("code") != "Ok" or not payload.get("routes"):
            raise ProviderError(
                f"OSRM found no road route (code {payload.get('code')!r})."
            )
        return payload["routes"][0]
