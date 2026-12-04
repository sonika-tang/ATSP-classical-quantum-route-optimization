"""Simulator selection: which Estimator and Sampler run the QAOA circuits.

Two named simulators, both exact and noise-free (ideal statevector simulation):

    AER        "aer"        qiskit_aer.primitives EstimatorV2 / SamplerV2, method "statevector".
                            The default: about 15x faster than REFERENCE on 16 qubits.
    REFERENCE  "reference"  qiskit.primitives StatevectorEstimator / StatevectorSampler
                            (qiskit.quantum_info.Statevector). The ideal baseline.

Both estimators compute <H_C> exactly (precision EXACT_PRECISION = 0, set explicitly); they agree
to about 1e-11. They evaluate whatever operator they are given: the QAOA code always passes the
UNSCALED H_C with its identity term, so the offset is included exactly once. Sampled counts and
optimizer paths do NOT agree between simulators, even with the same seed: each sampler has its
own random generator, and COBYLA turns 1e-12 energy differences into different angles. Energy
agreement measures numerical accuracy; count differences are finite-sample variation. To
reproduce a recorded result, use the simulator that produced it.

One interface for both:
    SimulatorConfig(simulator=AER | REFERENCE, shots=..., seed=...)   what to run (validated)
        .build() -> SimulatorPrimitives                               the primitives to use
    SimulatorPrimitives: estimator, sampler, name, mode, method, sampler_seed, shots, and
        .metadata() -> the JSON provenance saved with every QAOA run.
Optimizers only ever receive `estimator` (any BaseEstimatorV2) and the solver only `sampler`
(any BaseSamplerV2); neither needs to know which simulator built them. Simulator settings are
separate from optimizer settings (optimizers.<Name>Config) and are not user-selectable in the
application (atsp.api.qaoa_profile fixes them).

Injection: a caller may pass any V2 estimator / sampler instead of a simulator name
(resolve_primitives). An explicit primitive and an explicit simulator name are mutually
exclusive (resolve_simulator raises), so a configuration can never say one simulator and run
another. A primitive that is not passed is built from the default simulator (AER). Whenever a
primitive was injected, the run is labelled CUSTOM, never "aer" or "reference", and the metadata
says which primitive was injected.

Seeds: the sampler seed is the only simulator seed (both estimators are exact, so they draw no
random numbers). A seed given together with an injected sampler is not applied to it (that
sampler keeps its own seed): solver.sample_counts rejects the combination, and run_qaoa uses the
seed only for the optimizer's start points and records sampler_seed = None.
"""

import platform
from dataclasses import dataclass
from numbers import Integral
from typing import Any

import numpy as np
import qiskit
import qiskit_aer
import scipy
from qiskit.primitives import (
    BaseEstimatorV2,
    BaseSamplerV2,
    StatevectorEstimator,
    StatevectorSampler,
)
from qiskit_aer.primitives import EstimatorV2 as AerEstimator
from qiskit_aer.primitives import SamplerV2 as AerSampler

AER = "aer"
REFERENCE = "reference"
SIMULATORS = (AER, REFERENCE)
DEFAULT_SIMULATOR = AER
CUSTOM = "custom"  # metadata label when the caller injected a primitive
AER_METHOD = "statevector"  # Aer simulation method (exact, noise-free)
REFERENCE_METHOD = (
    "qiskit.quantum_info.Statevector"  # what the reference primitives use
)
SIMULATION_METHODS = {AER: AER_METHOD, REFERENCE: REFERENCE_METHOD}
IDEAL = (
    "ideal_statevector"  # simulation mode of both named simulators: exact, noise-free
)
EXACT_PRECISION = (
    0.0  # estimator precision: 0 = exact expectation values, no shot noise
)


def check_simulator(simulator: str) -> str:
    """Return simulator unchanged if it is one of SIMULATORS, else raise ValueError."""
    if simulator not in SIMULATORS:
        raise ValueError(f"simulator must be one of {SIMULATORS}, got {simulator!r}.")
    return simulator


def check_shots(shots: int) -> int:
    """shots as an int; raises ValueError unless it is an integer >= 1."""
    if isinstance(shots, bool) or not isinstance(shots, Integral) or shots < 1:
        raise ValueError(f"shots must be at least 1, got {shots!r}.")
    return int(shots)


def check_seed(seed: int | None) -> int | None:
    """seed as an int or None; raises ValueError unless it is None or an integer >= 0."""
    if seed is None:
        return None
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError(f"seed must be None or an integer >= 0, got {seed!r}.")
    return int(seed)


def make_estimator(simulator: str = DEFAULT_SIMULATOR) -> BaseEstimatorV2:
    """Exact (precision EXACT_PRECISION) estimator of the named simulator."""
    if check_simulator(simulator) == AER:
        return AerEstimator(
            options={
                "default_precision": EXACT_PRECISION,
                "backend_options": {"method": AER_METHOD},
            }
        )
    return StatevectorEstimator(default_precision=EXACT_PRECISION)


def make_sampler(
    simulator: str = DEFAULT_SIMULATOR, seed: int | None = None
) -> BaseSamplerV2:
    """Sampler of the named simulator; the same seed gives the same counts (per simulator).

    Shots are given per call (sampler.run(..., shots=...)), never through a default here.
    """
    if check_simulator(simulator) == AER:
        return AerSampler(
            seed=seed, options={"backend_options": {"method": AER_METHOD}}
        )
    return StatevectorSampler(seed=seed)


def resolve_simulator(
    simulator: str | None,
    estimator: BaseEstimatorV2 | None = None,
    sampler: BaseSamplerV2 | None = None,
) -> str:
    """Name of the simulator that builds any primitive the caller did not pass.

    Raises ValueError if a simulator name is given together with an explicit primitive
    (contradictory configuration) or if the name is unknown.
    """
    if simulator is not None and (estimator is not None or sampler is not None):
        raise ValueError(
            "Pass either a simulator name or explicit estimator / sampler objects, not both."
        )
    return check_simulator(DEFAULT_SIMULATOR if simulator is None else simulator)


# ------------------------------------------------------------------ configuration


@dataclass(frozen=True, kw_only=True)
class SimulatorConfig:
    """One named simulator configuration: everything needed to rebuild its primitives.

    simulator  AER or REFERENCE
    shots      measurement shots per sampling call (required: no hidden default)
    seed       sampler seed (None: the sampler draws a fresh random seed)
    The mode (IDEAL), method and estimator precision (EXACT_PRECISION) follow from the name;
    they are fixed in this phase (no noise models, no finite-shot objective).
    """

    simulator: str = DEFAULT_SIMULATOR
    shots: int
    seed: int | None = None

    def __post_init__(self):
        check_simulator(self.simulator)
        object.__setattr__(self, "shots", check_shots(self.shots))
        object.__setattr__(self, "seed", check_seed(self.seed))

    @property
    def mode(self) -> str:
        return IDEAL

    @property
    def method(self) -> str:
        return SIMULATION_METHODS[self.simulator]

    @property
    def precision(self) -> float:
        return EXACT_PRECISION

    def build(self) -> "SimulatorPrimitives":
        """The estimator and sampler of this configuration (fresh objects on every call)."""
        return SimulatorPrimitives(
            name=self.simulator,
            estimator=make_estimator(self.simulator),
            sampler=make_sampler(self.simulator, self.seed),
            sampler_seed=self.seed,
            shots=self.shots,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "simulator": self.simulator,
            "mode": self.mode,
            "method": self.method,
            "estimator_precision": self.precision,
            "shots": self.shots,
            "sampler_seed": self.seed,
        }


@dataclass(frozen=True)
class SimulatorPrimitives:
    """The Estimator and Sampler one QAOA run uses, and where they came from.

    name is the simulator that built every primitive the caller did NOT inject; `label`
    (what metadata reports) is CUSTOM as soon as anything was injected.
    """

    name: str  # AER or REFERENCE
    estimator: BaseEstimatorV2
    sampler: BaseSamplerV2
    sampler_seed: (
        int | None
    )  # the seed this package gave the sampler (None if injected)
    shots: int | None = None
    injected_estimator: bool = False
    injected_sampler: bool = False

    @property
    def injected(self) -> bool:
        return self.injected_estimator or self.injected_sampler

    @property
    def label(self) -> str:
        return CUSTOM if self.injected else self.name

    @property
    def mode(self) -> str | None:
        """IDEAL for a named simulator; None (unknown) once a primitive was injected."""
        return None if self.injected else IDEAL

    @property
    def method(self) -> str | None:
        return None if self.injected else SIMULATION_METHODS[self.name]

    def metadata(self) -> dict[str, Any]:
        """JSON-friendly provenance (simulator_metadata) of these primitives."""
        return simulator_metadata(
            self.name,
            self.estimator,
            self.sampler,
            self.sampler_seed,
            self.injected,
            shots=self.shots,
            injected_estimator=self.injected_estimator,
            injected_sampler=self.injected_sampler,
        )


def resolve_primitives(
    simulator: str | None = None,
    estimator: BaseEstimatorV2 | None = None,
    sampler: BaseSamplerV2 | None = None,
    *,
    seed: int | None = None,
    shots: int | None = None,
) -> SimulatorPrimitives:
    """The primitives a run uses: a named simulator, or injected objects (not both).

    Without injected primitives this is SimulatorConfig(simulator, shots, seed).build(). A
    primitive that is injected is used as it is; the other one is built from the default
    simulator. The seed goes only to a sampler built here; an injected sampler keeps its own
    seed and sampler_seed is then None.
    """
    name = resolve_simulator(simulator, estimator, sampler)
    if estimator is None and sampler is None and shots is not None:
        return SimulatorConfig(simulator=name, shots=shots, seed=seed).build()
    seed = check_seed(seed)
    return SimulatorPrimitives(
        name=name,
        estimator=make_estimator(name) if estimator is None else estimator,
        sampler=make_sampler(name, seed) if sampler is None else sampler,
        sampler_seed=seed if sampler is None else None,
        shots=None if shots is None else check_shots(shots),
        injected_estimator=estimator is not None,
        injected_sampler=sampler is not None,
    )


# ------------------------------------------------------------------ metadata


def class_path(obj: object) -> str:
    """Fully qualified class name, e.g. "qiskit.primitives.StatevectorEstimator"."""
    cls = type(obj)
    module = cls.__module__
    # Report the public package path (qiskit.primitives.statevector_estimator -> qiskit.primitives)
    for public in ("qiskit_aer.primitives", "qiskit.primitives"):
        if module.startswith(public + "."):
            module = public
            break
    return f"{module}.{cls.__qualname__}"


def estimator_precision(estimator: BaseEstimatorV2) -> float | None:
    """The default precision an estimator runs with, read from the object itself.

    StatevectorEstimator exposes `default_precision`; Aer's EstimatorV2 keeps it in
    `options.default_precision`. None if the estimator exposes neither (custom primitives).
    """
    precision = getattr(estimator, "default_precision", None)
    if precision is None:
        options = getattr(estimator, "options", None)
        precision = getattr(options, "default_precision", None)
    if isinstance(precision, bool) or not isinstance(precision, int | float):
        return None
    return float(precision)


def library_versions() -> dict[str, str]:
    """Versions that decide whether a stored result can be reproduced bit for bit.

    Keep these keys unchanged: the frozen benchmark configuration (and its fingerprint)
    records exactly this dictionary.
    """
    return {
        "python": platform.python_version(),
        "qiskit": qiskit.__version__,
        "qiskit_aer": qiskit_aer.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }


def simulator_metadata(
    simulator: str,
    estimator: BaseEstimatorV2,
    sampler: BaseSamplerV2 | None,
    sampler_seed: int | None,
    injected: bool,
    *,
    shots: int | None = None,
    injected_estimator: bool | None = None,
    injected_sampler: bool | None = None,
) -> dict[str, Any]:
    """JSON-friendly provenance of the primitives a run used.

    simulator is the resolved name; it is reported as CUSTOM when any primitive was injected,
    because the run then no longer follows a named configuration. sampler_seed is the seed this
    package gave the sampler (None for an injected sampler, which keeps its own seed).

    The first six keys are the original ones (unchanged values). Added: mode and method of the
    named simulator (None when anything was injected), the estimator precision read from the
    estimator object, the shot count, and which primitives were injected (None = not stated).
    """
    named = not injected
    return {
        "simulator": CUSTOM if injected else simulator,
        "estimator": class_path(estimator),
        "sampler": None if sampler is None else class_path(sampler),
        "aer_method": AER_METHOD if simulator == AER and named else None,
        "sampler_seed": sampler_seed,
        "versions": library_versions(),
        "mode": IDEAL if named else None,
        "method": SIMULATION_METHODS.get(simulator) if named else None,
        "estimator_precision": estimator_precision(estimator),
        "shots": shots,
        "injected": {"estimator": injected_estimator, "sampler": injected_sampler},
    }
