"""API settings, read from environment variables (all optional).

| Variable                     | Default                                   | Meaning                                  |
|------------------------------|-------------------------------------------|------------------------------------------|
| ATSP_API_HOST                | 127.0.0.1                                 | Address uvicorn binds to                 |
| ATSP_API_PORT                | 8000                                      | Port                                     |
| ATSP_CORS_ORIGINS            | http://localhost:5173,http://127.0.0.1:5173 | Comma-separated browser origins        |
| ATSP_GEOCODER                | nominatim                                 | "nominatim" or "disabled"                |
| ATSP_NOMINATIM_URL           | https://nominatim.openstreetmap.org       | Nominatim base URL (self-host if heavy)  |
| ATSP_NOMINATIM_EMAIL         | (unset)                                   | Contact e-mail sent to Nominatim         |
| ATSP_USER_AGENT              | atsp-route-optimization/0.1 (...)         | Identifies this app to OSM services      |
| ATSP_GEOCODER_MIN_INTERVAL_S | 1.0                                       | Minimum seconds between geocoder calls   |
| ATSP_GEOCODER_LANGUAGE       | en                                        | Preferred language of place names        |
| ATSP_OSRM_URL                | https://router.project-osrm.org           | OSRM base URL                            |
| ATSP_OSRM_PROFILE            | driving                                   | OSRM routing profile                     |
| ATSP_OSRM_MIN_INTERVAL_S     | 1.0                                       | Minimum seconds between OSRM calls       |
| ATSP_HTTP_TIMEOUT_S          | 20                                        | Timeout of every outgoing request        |
| ATSP_SNAP_WARNING_M          | 250                                       | Warn if OSRM moves a point this far      |
| ATSP_RUN_WORKERS             | 1                                         | Parallel optimization jobs               |

The public Nominatim and OSRM demo servers are shared, rate-limited services: their usage
policies ask for an identifying User-Agent, at most about one request per second and no bulk
use. Point ATSP_NOMINATIM_URL / ATSP_OSRM_URL at your own instances for anything heavier.
"""

import os
from dataclasses import dataclass

DEFAULT_USER_AGENT = (
    "atsp-route-optimization/0.1 (classical and quantum ATSP course project)"
)
DEFAULT_CORS = ("http://localhost:5173", "http://127.0.0.1:5173")


def _env(name: str, default: str) -> str:
    value = os.environ.get(name, "").strip()
    return value or default


@dataclass(frozen=True)
class Settings:
    host: str = "127.0.0.1"
    port: int = 8000
    cors_origins: tuple[str, ...] = DEFAULT_CORS
    geocoder: str = "nominatim"
    nominatim_url: str = "https://nominatim.openstreetmap.org"
    nominatim_email: str | None = None
    user_agent: str = DEFAULT_USER_AGENT
    geocoder_min_interval_s: float = 1.0
    geocoder_language: str = "en"
    osrm_url: str = "https://router.project-osrm.org"
    osrm_profile: str = "driving"
    osrm_min_interval_s: float = 1.0
    http_timeout_s: float = 20.0
    snap_warning_m: float = 250.0
    run_workers: int = 1
    frontend_dir: str = "frontend/dist"

    @classmethod
    def from_env(cls) -> "Settings":
        origins = tuple(
            origin.strip()
            for origin in _env("ATSP_CORS_ORIGINS", ",".join(DEFAULT_CORS)).split(",")
            if origin.strip()
        )
        geocoder = _env("ATSP_GEOCODER", "nominatim").lower()
        if geocoder not in ("nominatim", "disabled"):
            raise ValueError(
                f"ATSP_GEOCODER must be 'nominatim' or 'disabled', got {geocoder!r}."
            )
        return cls(
            host=_env("ATSP_API_HOST", "127.0.0.1"),
            port=int(_env("ATSP_API_PORT", "8000")),
            cors_origins=origins,
            geocoder=geocoder,
            nominatim_url=_env(
                "ATSP_NOMINATIM_URL", "https://nominatim.openstreetmap.org"
            ).rstrip("/"),
            nominatim_email=os.environ.get("ATSP_NOMINATIM_EMAIL") or None,
            user_agent=_env("ATSP_USER_AGENT", DEFAULT_USER_AGENT),
            geocoder_min_interval_s=float(_env("ATSP_GEOCODER_MIN_INTERVAL_S", "1.0")),
            geocoder_language=_env("ATSP_GEOCODER_LANGUAGE", "en"),
            osrm_url=_env("ATSP_OSRM_URL", "https://router.project-osrm.org").rstrip(
                "/"
            ),
            osrm_profile=_env("ATSP_OSRM_PROFILE", "driving"),
            osrm_min_interval_s=float(_env("ATSP_OSRM_MIN_INTERVAL_S", "1.0")),
            http_timeout_s=float(_env("ATSP_HTTP_TIMEOUT_S", "20")),
            snap_warning_m=float(_env("ATSP_SNAP_WARNING_M", "250")),
            run_workers=max(1, int(_env("ATSP_RUN_WORKERS", "1"))),
            frontend_dir=_env("ATSP_FRONTEND_DIR", "frontend/dist"),
        )
