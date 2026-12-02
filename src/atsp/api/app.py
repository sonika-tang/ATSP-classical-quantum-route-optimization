"""FastAPI application: the REST layer between the React frontend and the Python solvers.

Endpoints (all JSON; errors are {"error": {"code", "message", "details"}}):

    GET  /api/health                         liveness
    GET  /api/capabilities                   algorithms, parameters, limits, providers
    POST /api/locations/search               geocode a submitted query (cached, throttled)
    POST /api/distance-matrices              OSRM 5 x 5 directed matrix snapshot
    GET  /api/distance-matrices/{matrix_id}
    POST /api/optimization-runs              start a job (one or more algorithms, one matrix)
    GET  /api/optimization-runs              run history (this server process only)
    GET  /api/optimization-runs/{run_id}     job status and results (poll this)
    POST /api/routes/geometry                OSRM road geometry for a solved route
"""

from concurrent.futures import Executor, ThreadPoolExecutor
from dataclasses import dataclass
from itertools import pairwise

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from atsp.api import algorithms
from atsp.api.config import Settings
from atsp.api.errors import ApiError
from atsp.api.matrices import MatrixStore, build_snapshot, now_iso
from atsp.api.providers import (
    DisabledGeocoder,
    HttpGet,
    NominatimGeocoder,
    OSRMClient,
    ProviderError,
    Throttle,
    TTLCache,
    make_http_get,
)
from atsp.api.runs import RunManager
from atsp.api.schemas import (
    NUM_LOCATIONS,
    OPTIMIZER_MODELS,
    GeometryRequest,
    GroverConfig,
    MatrixRequest,
    QaoaConfig,
    RunRequest,
    SearchRequest,
)
from atsp.core import START, is_valid_tour
from atsp.qaoa.primitives import DEFAULT_SIMULATOR, SIMULATORS, library_versions


@dataclass
class Services:
    settings: Settings
    geocoder: NominatimGeocoder | DisabledGeocoder
    osrm: OSRMClient
    matrices: MatrixStore
    runs: RunManager
    geometry_cache: TTLCache


def build_services(
    settings: Settings,
    executor: Executor | None = None,
    http_get: HttpGet | None = None,
) -> Services:
    """Wire the providers and stores. Tests pass a fake http_get and an InlineExecutor."""
    http_get = http_get or make_http_get(settings.http_timeout_s)
    geocoder = (
        NominatimGeocoder(
            settings.nominatim_url,
            settings.user_agent,
            http_get,
            Throttle(settings.geocoder_min_interval_s),
            email=settings.nominatim_email,
            language=settings.geocoder_language,
        )
        if settings.geocoder == "nominatim"
        else DisabledGeocoder()
    )
    osrm = OSRMClient(
        settings.osrm_url,
        settings.osrm_profile,
        settings.user_agent,
        http_get,
        Throttle(settings.osrm_min_interval_s),
    )
    executor = executor or ThreadPoolExecutor(
        max_workers=settings.run_workers, thread_name_prefix="atsp-run"
    )
    return Services(
        settings=settings,
        geocoder=geocoder,
        osrm=osrm,
        matrices=MatrixStore(),
        runs=RunManager(executor, algorithms.ADAPTERS),
        geometry_cache=TTLCache(maxsize=512),
    )


def _schema_limits(model) -> dict:
    """Default and bounds of every numeric field, straight from the pydantic schema."""
    schema = model.model_json_schema()
    out = {}
    for name, prop in schema["properties"].items():
        entry = {k: prop[k] for k in ("default", "minimum", "maximum") if k in prop}
        if "anyOf" in prop:
            for option in prop["anyOf"]:
                entry.update(
                    {k: option[k] for k in ("minimum", "maximum") if k in option}
                )
        if "enum" in prop:
            entry["options"] = prop["enum"]
        if entry:
            out[name] = entry
    return out


OPTIMIZER_INFO = {
    "COBYLA": ("COBYLA", "Derivative-free, linear trust region (scipy)", None),
    "SPSA": (
        "SPSA",
        "Stochastic gradient approximation",
        "2-point random-direction estimate",
    ),
    "ADAM": (
        "Adam",
        "Adaptive first-order (gradient-based)",
        "exact parameter shift or FD",
    ),
    "NELDER_MEAD": ("Nelder-Mead", "Derivative-free simplex (scipy)", None),
    "POWELL": ("Powell", "Derivative-free direction set (scipy)", None),
}


def _option_schema(model) -> dict:
    """Every configurable option of an optimizer model, for the frontend to render."""
    schema = model.model_json_schema()
    options = {}
    for name, prop in schema["properties"].items():
        if name == "name":
            continue
        variants = prop.get("anyOf", [prop])
        typed = next((v for v in variants if v.get("type") != "null"), prop)
        entry = {
            "type": typed.get("type", "string"),
            "nullable": any(v.get("type") == "null" for v in variants),
            "default": prop.get("default"),
            "description": prop.get("description", ""),
        }
        for key in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"):
            if key in typed:
                entry[key] = typed[key]
        if "enum" in typed:
            entry["options"] = typed["enum"]
        options[name] = entry
    return options


def capabilities(services: Services) -> dict:
    settings = services.settings
    grover = algorithms.grover_status()
    return {
        "num_locations": NUM_LOCATIONS,
        "start_index": START,
        "algorithms": {
            "brute_force": {
                "available": True,
                "label": "Brute Force",
                "kind": "classical exact search",
                "parameters": {},
            },
            "qaoa": {
                "available": True,
                "label": "QAOA",
                "kind": "quantum-classical (simulated)",
                "qubits": (NUM_LOCATIONS - 1) ** 2,
                "simulators": list(SIMULATORS),
                "default_simulator": DEFAULT_SIMULATOR,
                "optimizers": list(OPTIMIZER_MODELS),
                "default_optimizer": "COBYLA",
                "optimizer_details": {
                    name: {
                        "label": OPTIMIZER_INFO[name][0],
                        "kind": OPTIMIZER_INFO[name][1],
                        "gradient": OPTIMIZER_INFO[name][2],
                        "options": _option_schema(model),
                    }
                    for name, model in OPTIMIZER_MODELS.items()
                },
                "budget_unit": "circuit executions per restart (maxiter)",
                "initializations": ["random", "layerwise"],
                "penalty_modes": ["suggested", "custom"],
                "parameters": _schema_limits(QaoaConfig),
            },
            "grover": {
                "label": "Grover's Algorithm",
                "kind": "quantum threshold search (simulated)",
                "parameters": _schema_limits(GroverConfig),
                **grover,
            },
        },
        "geocoder": {
            "provider": services.geocoder.name,
            "enabled": services.geocoder.enabled,
            "mode": "submitted searches only (no autocomplete)",
        },
        "routing": {
            "provider": "osrm",
            "base_url": settings.osrm_url,
            "profile": settings.osrm_profile,
            "attribution": services.osrm.attribution,
        },
        "storage": "memory (runs and matrices are lost when the API restarts)",
        "versions": library_versions(),
    }


def create_app(settings: Settings | None = None, services: Services | None = None):
    settings = settings or (services.settings if services else Settings.from_env())
    services = services or build_services(settings)
    app = FastAPI(title="ATSP Route Optimization API", version="0.1.0")
    app.state.services = services
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.exception_handler(ApiError)
    async def _api_error(request: Request, error: ApiError):
        return JSONResponse(error.body(), status_code=error.status)

    @app.exception_handler(ProviderError)
    async def _provider_error(request: Request, error: ProviderError):
        return JSONResponse(
            ApiError(502, "provider_error", str(error)).body(), status_code=502
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, error: RequestValidationError):
        errors = error.errors()
        first = errors[0] if errors else {}
        where = ".".join(str(part) for part in first.get("loc", ()) if part != "body")
        message = first.get("msg", "Invalid request.").removeprefix("Value error, ")
        details = [
            {"loc": list(e.get("loc", ())), "msg": e.get("msg"), "type": e.get("type")}
            for e in errors
        ]
        return JSONResponse(
            ApiError(
                422,
                "validation_error",
                f"{where}: {message}" if where else message,
                details,
            ).body(),
            status_code=422,
        )

    @app.get("/api/health")
    def health():
        return {"status": "ok", "time": now_iso()}

    @app.get("/api/capabilities")
    def get_capabilities():
        return capabilities(services)

    @app.post("/api/locations/search")
    def search(body: SearchRequest):
        results, cached = services.geocoder.search(body.query, body.limit)
        return {
            "query": body.query,
            "provider": services.geocoder.name,
            "cached": cached,
            "results": results,
            "attribution": "Data © OpenStreetMap contributors, ODbL",
        }

    @app.post("/api/distance-matrices", status_code=201)
    def create_matrix(body: MatrixRequest):
        snapshot = build_snapshot(body, services.osrm, settings.snap_warning_m)
        services.matrices.add(snapshot)
        return snapshot.to_json()

    @app.get("/api/distance-matrices/{matrix_id}")
    def get_matrix(matrix_id: str):
        return services.matrices.get(matrix_id).to_json()

    @app.post("/api/optimization-runs", status_code=202)
    def create_run(body: RunRequest):
        snapshot = services.matrices.get(body.matrix_id)
        status = algorithms.grover_status()
        if "grover" in body.algorithms and not status["available"]:
            raise ApiError(409, "algorithm_unavailable", status["reason"])
        return services.runs.submit(snapshot, body).to_json()

    @app.get("/api/optimization-runs")
    def list_runs():
        return {
            "storage": "memory",
            "runs": [
                run.to_json(include_results=False) for run in services.runs.list()
            ],
        }

    @app.get("/api/optimization-runs/{run_id}")
    def get_run(run_id: str):
        return services.runs.get(run_id).to_json()

    @app.post("/api/routes/geometry")
    def route_geometry(body: GeometryRequest):
        snapshot = services.matrices.get(body.matrix_id)
        n, route = len(snapshot.locations), body.route
        if (
            len(route) != n + 1
            or route[0] != START
            or route[-1] != START
            or not is_valid_tour(route[1:-1], n)
        ):
            raise ApiError(
                422,
                "invalid_route",
                f"route must start and end at {START} and visit 1..{n - 1} exactly once.",
            )
        key = (snapshot.id, tuple(route))
        cached = services.geometry_cache.get(key)
        if cached is not None:
            return {**cached, "cached": True}
        points = [
            (snapshot.locations[i]["lat"], snapshot.locations[i]["lng"]) for i in route
        ]
        osrm_route = services.osrm.route(points)
        legs = [leg["distance"] / 1000.0 for leg in osrm_route.get("legs", [])]
        matrix_km = (
            sum(snapshot.distances_km[a][b] for a, b in pairwise(route))
            if snapshot.complete
            else None
        )
        result = {
            "matrix_id": snapshot.id,
            "route": route,
            "coordinates": [
                [lat, lng] for lng, lat in osrm_route["geometry"]["coordinates"]
            ],
            "geometry_distance_km": osrm_route["distance"] / 1000.0,
            "legs_km": legs,
            "matrix_distance_km": matrix_km,
            "provider": {
                "name": "osrm",
                "service": "route",
                "profile": services.osrm.profile,
                "attribution": services.osrm.attribution,
            },
            "cached": False,
        }
        services.geometry_cache.set(key, result)
        return result

    return app


def main() -> None:
    import uvicorn

    settings = Settings.from_env()
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port)


if __name__ == "__main__":
    main()
