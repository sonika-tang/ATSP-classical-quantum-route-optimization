"""Request bodies of the REST API (pydantic). Validation here is the server-side half of every
rule the UI also enforces, e.g. exactly five distinct locations."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from atsp.api import qaoa_profile

NUM_LOCATIONS = 5  # 5 locations -> 24 tours; QAOA needs 16 qubits
COORDINATE_DECIMALS = 6  # ~0.1 m; two points closer than this count as the same place

Algorithm = Literal["brute_force", "qaoa", "grover"]


class Location(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str = Field(min_length=1, max_length=200)
    name: str = Field(min_length=1, max_length=200)
    lat: float = Field(ge=-90, le=90)
    lng: float = Field(ge=-180, le=180)

    @field_validator("id", "name")
    @classmethod
    def _strip(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be blank")
        return value


class MatrixRequest(BaseModel):
    locations: list[Location] = Field(
        min_length=NUM_LOCATIONS, max_length=NUM_LOCATIONS
    )
    start_id: str

    @model_validator(mode="after")
    def _distinct_and_start(self) -> "MatrixRequest":
        ids = [location.id for location in self.locations]
        if len(set(ids)) != len(ids):
            raise ValueError("location ids must be unique")
        points = {
            (round(loc.lat, COORDINATE_DECIMALS), round(loc.lng, COORDINATE_DECIMALS))
            for loc in self.locations
        }
        if len(points) != len(self.locations):
            raise ValueError("two locations have the same coordinates")
        if self.start_id not in ids:
            raise ValueError("start_id must be one of the selected locations")
        return self


class SearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=200)
    limit: int = Field(default=5, ge=1, le=10)

    @field_validator("query")
    @classmethod
    def _strip(cls, value: str) -> str:
        value = " ".join(value.split())
        if len(value) < 2:
            raise ValueError("query must have at least 2 characters")
        return value


class PenaltyConfig(BaseModel):
    """ "suggested" = penalty.analyze_penalty(matrix).suggested_penalty_weight for THIS matrix."""

    mode: Literal["suggested", "custom"] = "suggested"
    value: float | None = Field(default=None, gt=0, le=1e6)

    @model_validator(mode="after")
    def _custom_needs_value(self) -> "PenaltyConfig":
        if self.mode == "custom" and self.value is None:
            raise ValueError("a custom penalty needs a value")
        return self


# ------------------------------------------------------------- QAOA (fixed profile)
# The optimizer, its settings, the simulator and the initialization are fixed by the
# benchmark (atsp.api.qaoa_profile). A request may still name them (older clients send
# "optimizer": "COBYLA" and "simulator": "aer"), but only with the selected values; any other
# value or optimizer option is rejected, never silently replaced.

FIXED_QAOA_FIELDS = ("optimizer", "simulator", "initialization")


def _check_fixed(field: str, value) -> None:
    expected = {
        "optimizer": qaoa_profile.OPTIMIZER,
        "simulator": qaoa_profile.SIMULATOR,
        "initialization": qaoa_profile.INITIALIZATION,
    }[field]
    if field == "optimizer" and isinstance(value, dict):
        if value != {"name": expected}:
            raise ValueError(
                f"optimizer is fixed to {expected} with its benchmarked settings; "
                f"optimizer options cannot be set (got {value!r}). See "
                f"{qaoa_profile.REPORT_FILE}."
            )
        return
    if value != expected:
        raise ValueError(
            f"{field} is fixed to {expected!r} by the optimizer/simulator benchmark "
            f"(got {value!r}). See {qaoa_profile.REPORT_FILE}."
        )


class QaoaConfig(BaseModel):
    """Only parameters solver.run_qaoa accepts that a user may change.

    maxiter is the per-restart budget of circuit executions. The optimizer, simulator and
    initialization come from atsp.api.qaoa_profile.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    p: int = Field(default=1, ge=1, le=4)
    restarts: int = Field(default=1, ge=1, le=10)
    maxiter: int = Field(default=60, ge=4, le=5000)
    shots: int = Field(default=1024, ge=16, le=20000)
    seed: int | None = Field(default=None, ge=0, le=2**31 - 1)
    penalty: PenaltyConfig = Field(default_factory=PenaltyConfig)

    @model_validator(mode="before")
    @classmethod
    def _fixed_profile(cls, data):
        """Accept the selected optimizer / simulator / initialization, reject anything else."""
        if isinstance(data, dict):
            data = dict(data)
            for field in FIXED_QAOA_FIELDS:
                if field in data:
                    _check_fixed(field, data.pop(field))
        return data


class GroverConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    threshold_km: float | None = Field(default=None, gt=0)
    iterations: int | None = Field(default=None, ge=0, le=100)
    shots: int = Field(default=1024, ge=16, le=20000)
    seed: int | None = Field(default=None, ge=0, le=2**31 - 1)


class RunConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    qaoa: QaoaConfig = Field(default_factory=QaoaConfig)
    grover: GroverConfig = Field(default_factory=GroverConfig)


class RunRequest(BaseModel):
    matrix_id: str
    algorithms: list[Algorithm] = Field(min_length=1, max_length=3)
    config: RunConfig = Field(default_factory=RunConfig)

    @field_validator("algorithms")
    @classmethod
    def _unique(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("algorithms must not repeat")
        return value


class GeometryRequest(BaseModel):
    matrix_id: str
    route: list[int] = Field(min_length=2, max_length=NUM_LOCATIONS + 1)
