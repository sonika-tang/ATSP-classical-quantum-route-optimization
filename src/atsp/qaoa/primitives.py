"""Simulator selection: which Estimator and Sampler run the QAOA circuits.

Two named simulators, both exact and noise-free (statevector simulation):

    AER        "aer"        qiskit_aer.primitives EstimatorV2 / SamplerV2, method "statevector".
                            The default: about 15x faster than REFERENCE on 16 qubits.
    REFERENCE  "reference"  qiskit.primitives StatevectorEstimator / StatevectorSampler.
                            These produced the historical results in results/qaoa_real/.

Both estimators compute <H_C> exactly (precision 0); they agree to about 1e-11. Sampled counts
and optimizer paths do NOT agree between them, even with the same seed: each simulator has its
own random generator, and COBYLA turns 1e-12 energy differences into different angles. To
reproduce a historical result, use the simulator that produced it.

Injection: a caller may pass any V2 estimator / sampler instead of a simulator name. An explicit
primitive and an explicit simulator name are mutually exclusive (resolve_simulator raises), so a
configuration can never say one simulator and run another. A primitive that is not passed is
built from the simulator name (default AER).
"""

import platform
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


def check_simulator(simulator: str) -> str:
    """Return simulator unchanged if it is one of SIMULATORS, else raise ValueError."""
    if simulator not in SIMULATORS:
        raise ValueError(f"simulator must be one of {SIMULATORS}, got {simulator!r}.")
    return simulator


def make_estimator(simulator: str = DEFAULT_SIMULATOR) -> BaseEstimatorV2:
    """Exact (precision 0) estimator of the named simulator."""
    if check_simulator(simulator) == AER:
        return AerEstimator(options={"backend_options": {"method": AER_METHOD}})
    return StatevectorEstimator()


def make_sampler(
    simulator: str = DEFAULT_SIMULATOR, seed: int | None = None
) -> BaseSamplerV2:
    """Sampler of the named simulator; the same seed gives the same counts (per simulator)."""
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


def library_versions() -> dict[str, str]:
    """Versions that decide whether a stored result can be reproduced bit for bit."""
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
) -> dict[str, Any]:
    """JSON-friendly provenance of the primitives a run used.

    simulator is the resolved name; it is reported as CUSTOM when any primitive was injected,
    because the run then no longer follows a named configuration. sampler_seed is the seed this
    package gave the sampler (None for an injected sampler, which keeps its own seed).
    """
    return {
        "simulator": CUSTOM if injected else simulator,
        "estimator": class_path(estimator),
        "sampler": None if sampler is None else class_path(sampler),
        "aer_method": AER_METHOD if simulator == AER and not injected else None,
        "sampler_seed": sampler_seed,
        "versions": library_versions(),
    }
