"""Request bodies of the REST API (pydantic). Validation here is the server-side half of every
rule the UI also enforces, e.g. exactly five distinct locations."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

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


# ---------------------------------------------------------------- optimizers
# One model per optimizer (extra="forbid"): a setting of another optimizer is rejected, not
# ignored. Bounds are sanity limits for the web app; atsp.qaoa.optimizers validates again.
# allow_inf_nan=False rejects NaN / Infinity in any numeric option.

_OPTIONS = ConfigDict(extra="forbid", allow_inf_nan=False)


class CobylaOptions(BaseModel):
    """scipy COBYLA, the original optimizer. Unset values keep scipy's defaults."""

    model_config = _OPTIONS
    name: Literal["COBYLA"] = "COBYLA"
    rhobeg: float | None = Field(
        default=None, gt=0, le=10, description="Initial trust radius"
    )
    tol: float | None = Field(
        default=None, gt=0, le=1, description="Final trust radius"
    )


class NelderMeadOptions(BaseModel):
    model_config = _OPTIONS
    name: Literal["NELDER_MEAD"]
    maxiter: int | None = Field(
        default=None, ge=1, le=10_000, description="Simplex iterations"
    )
    xatol: float = Field(default=1e-4, gt=0, le=1, description="Parameter tolerance")
    fatol: float = Field(default=1e-4, gt=0, le=100, description="Energy tolerance")
    adaptive: bool = Field(default=False, description="Dimension-adapted coefficients")


class PowellOptions(BaseModel):
    model_config = _OPTIONS
    name: Literal["POWELL"]
    maxiter: int | None = Field(
        default=None, ge=1, le=10_000, description="Direction sweeps"
    )
    xtol: float = Field(default=1e-4, gt=0, le=1, description="Line-search tolerance")
    ftol: float = Field(
        default=1e-4, gt=0, le=1, description="Relative energy tolerance"
    )


class SpsaOptions(BaseModel):
    model_config = _OPTIONS
    name: Literal["SPSA"]
    maxiter: int = Field(default=100, ge=1, le=10_000, description="SPSA steps")
    learning_rate: float | None = Field(
        default=None, gt=0, le=100, description="a; empty = calibrate automatically"
    )
    perturbation: float = Field(default=0.2, gt=0, le=3.2, description="c")
    alpha: float = Field(default=0.602, gt=0, le=1, description="Learning-rate decay")
    gamma: float = Field(default=0.101, gt=0, le=1, description="Perturbation decay")
    stability_constant: float = Field(default=0.0, ge=0, le=10_000, description="A")
    blocking: bool = Field(
        default=False, description="Reject steps that raise the energy"
    )
    seed: int | None = Field(
        default=None,
        ge=0,
        le=2**31 - 1,
        description="Empty = derived from the run seed",
    )


class AdamOptions(BaseModel):
    model_config = _OPTIONS
    name: Literal["ADAM"]
    maxiter: int = Field(default=100, ge=1, le=10_000, description="Adam steps")
    learning_rate: float = Field(default=0.05, gt=0, le=10)
    beta1: float = Field(default=0.9, ge=0, lt=1)
    beta2: float = Field(default=0.999, ge=0, lt=1)
    epsilon: float = Field(default=1e-8, gt=0, le=1)
    tol: float = Field(
        default=1e-6, ge=0, le=1, description="Stop when a step is smaller"
    )
    gradient: Literal["parameter_shift", "finite_difference"] = Field(
        default="parameter_shift", description="parameter_shift is exact"
    )
    finite_difference_step: float = Field(
        default=1e-4, gt=0, le=0.1, description="Only for finite_difference"
    )


OptimizerOptions = Annotated[
    CobylaOptions | NelderMeadOptions | PowellOptions | SpsaOptions | AdamOptions,
    Field(discriminator="name"),
]
OPTIMIZER_MODELS = {
    "COBYLA": CobylaOptions,
    "SPSA": SpsaOptions,
    "ADAM": AdamOptions,
    "NELDER_MEAD": NelderMeadOptions,
    "POWELL": PowellOptions,
}


class QaoaConfig(BaseModel):
    """Only parameters solver.run_qaoa accepts.

    maxiter is the per-restart budget of circuit executions, shared by every optimizer (one
    exact Adam gradient alone costs 2 x 116 executions at p = 1 on 16 qubits).
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    p: int = Field(default=1, ge=1, le=4)
    restarts: int = Field(default=1, ge=1, le=10)
    maxiter: int = Field(default=60, ge=4, le=5000)
    shots: int = Field(default=1024, ge=16, le=20000)
    seed: int | None = Field(default=None, ge=0, le=2**31 - 1)
    simulator: Literal["aer", "reference"] = "aer"
    initialization: Literal["random", "layerwise"] = "random"
    optimizer: OptimizerOptions = Field(default_factory=CobylaOptions)
    penalty: PenaltyConfig = Field(default_factory=PenaltyConfig)

    @field_validator("optimizer", mode="before")
    @classmethod
    def _optimizer_name_only(cls, value):
        """Old requests send "optimizer": "COBYLA"; treat a bare name as default options."""
        return {"name": value} if isinstance(value, str) else value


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
