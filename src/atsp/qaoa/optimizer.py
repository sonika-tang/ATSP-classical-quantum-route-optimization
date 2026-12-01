"""Classical outer loop of QAOA: tune (beta, gamma) with COBYLA to minimize <H_C>.

The optimizer minimizes the physical <H_C> (UNSCALED cost_op, identity offset included), while
the circuit itself is built from cost_op / scale (see circuit.py). Because scale > 0 is constant,
both have the same minimizer.

Every restart is kept as an OptimizerRun, including how it ended (converged, hit the
evaluation limit, or something else), so a returned result is never mistaken for convergence.

Layerwise initialization (optimize_layerwise): optimize p = 1 from random starts, then start
each deeper level from the previous level's best angles, stretched to one more layer with the
INTERP rule of Zhou et al., Phys. Rev. X 10, 021067 (2020):

    angle'_i = (i - 1)/p * angle_{i-1} + (p - i + 1)/p * angle_i,   i = 1 .. p+1,
    with angle_0 = angle_{p+1} = 0          (p = 1 -> 2 simply repeats the angle)

The interpolated start is NOT guaranteed to be as good as the previous level (two copies of a
layer are a different circuit). Padding with zeros would reproduce it exactly, but INTERP
usually starts closer to a good optimum of the deeper circuit.

Simulator: Qiskit Aer's EstimatorV2 with the statevector method. Its default precision is 0, so
<H_C> is computed exactly (no shot noise), identical to qiskit.primitives.StatevectorEstimator
but about 15x faster on the 16-qubit circuit.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit
from qiskit.primitives import BaseEstimatorV2
from qiskit.quantum_info import SparsePauliOp
from qiskit_aer.primitives import EstimatorV2 as AerEstimator
from scipy.optimize import OptimizeResult, minimize

from atsp.qaoa.circuit import (
    BETA_NAME,
    build_qaoa_circuit,
    check_params,
    join_params,
    parameter_kind,
    split_params,
)

SIMULATOR_METHOD = "statevector"  # Aer simulation method (exact, noise-free)
OPTIMIZER = "COBYLA"
BETA_RANGE = (0.0, np.pi)  # the RX(2 beta) mixer repeats every pi in beta
GAMMA_RANGE = (0.0, 2 * np.pi)

# Where the angles of a depth-p run start (solver.run_qaoa(initialization=...)).
RANDOM_INIT = "random"  # seeded random starts at depth p directly
LAYERWISE_INIT = "layerwise"  # optimize_layerwise: p = 1, 2, ..., each from INTERP of the last
INITIALIZATIONS = (RANDOM_INIT, LAYERWISE_INIT)

# How an optimizer run ended (OptimizerRun.termination).
CONVERGED = "converged"
MAX_EVALUATIONS = "max_evaluations"
OTHER_TERMINATION = "other"


def make_estimator() -> AerEstimator:
    """Exact (precision 0) Aer statevector estimator."""
    return AerEstimator(options={"backend_options": {"method": SIMULATOR_METHOD}})


def expected_energy(
    circuit: QuantumCircuit,
    params: np.ndarray,
    cost_op: SparsePauliOp,
    estimator: BaseEstimatorV2 | None = None,
) -> float:
    """<psi(params)| cost_op |psi(params)>. Pass the UNSCALED cost_op to get real cost units.

    params follow circuit.parameters order ([betas..., gammas...]). Any V2 estimator works;
    the default is make_estimator().
    """
    params = check_params(circuit, params)
    estimator = estimator or make_estimator()
    result = estimator.run([(circuit, cost_op, params)]).result()
    return float(result[0].data.evs)


@dataclass
class OptimizerRun:
    """One COBYLA run (one restart). Returning parameters does NOT mean it converged."""

    initial_params: np.ndarray  # circuit.parameters order
    params: np.ndarray  # circuit.parameters order
    initial_energy: float
    energy: float  # final objective value (physical units)
    nfev: int
    success: bool  # as reported by scipy
    status: int
    message: str
    termination: str  # CONVERGED, MAX_EVALUATIONS or OTHER_TERMINATION


def classify_termination(
    result: OptimizeResult, maxiter: int, history: Sequence[float]
) -> str:
    """CONVERGED only if scipy reports success and every evaluated energy was finite."""
    if result.success and np.isfinite(history).all():
        return CONVERGED
    if not result.success and result.nfev >= maxiter:
        return MAX_EVALUATIONS
    return OTHER_TERMINATION


@dataclass
class QAOAOptimizationResult:
    """All restarts of one optimize call. Everything else is derived from `runs`."""

    runs: list[OptimizerRun]  # one per restart
    energy_history: list[list[float]]  # per restart, every evaluated energy in order

    @property
    def best_run(self) -> OptimizerRun:
        """The restart with the lowest final energy (the first one on a tie)."""
        return self.runs[int(np.argmin([run.energy for run in self.runs]))]

    @property
    def best_params(self) -> np.ndarray:
        """Angles of best_run, in circuit.parameters order."""
        return self.best_run.params

    @property
    def best_energy(self) -> float:
        return self.best_run.energy

    @property
    def num_evaluations(self) -> int:
        """Objective evaluations summed over all restarts."""
        return sum(len(history) for history in self.energy_history)


def _random_initial_point(
    circuit: QuantumCircuit, rng: np.random.Generator
) -> np.ndarray:
    """beta from BETA_RANGE, gamma from GAMMA_RANGE, in circuit.parameters order."""
    point = []
    for parameter in circuit.parameters:
        low, high = BETA_RANGE if parameter_kind(parameter) == BETA_NAME else GAMMA_RANGE
        point.append(rng.uniform(low, high))
    return np.array(point)


def optimize(
    circuit: QuantumCircuit,
    cost_op: SparsePauliOp,
    *,
    restarts: int = 5,
    maxiter: int = 200,
    seed: int | None = None,
    estimator: BaseEstimatorV2 | None = None,
    initial_betas: Sequence[float] | None = None,
    initial_gammas: Sequence[float] | None = None,
) -> QAOAOptimizationResult:
    """Minimize expected_energy with COBYLA from `restarts` seeded random starts; keep the best.

    Pass the UNSCALED cost_op so energies are in real cost units. maxiter is COBYLA's limit on
    objective evaluations per restart. With initial_betas and initial_gammas (one per layer,
    normalized gammas) the first restart starts there; later restarts are random.
    """
    if restarts < 1:
        raise ValueError(f"restarts must be at least 1, got {restarts}.")
    if (initial_betas is None) != (initial_gammas is None):
        raise ValueError("Pass both initial_betas and initial_gammas, or neither.")
    start = None
    if initial_betas is not None and initial_gammas is not None:
        start = join_params(circuit, initial_betas, initial_gammas)
    rng = np.random.default_rng(seed)
    estimator = estimator or make_estimator()

    histories: list[list[float]] = []
    runs: list[OptimizerRun] = []

    for restart in range(restarts):
        history: list[float] = []

        def objective(params: np.ndarray, history: list[float] = history) -> float:
            energy = expected_energy(circuit, params, cost_op, estimator)
            history.append(energy)
            return energy

        if restart == 0 and start is not None:
            x0 = start
        else:
            x0 = _random_initial_point(circuit, rng)
        result = minimize(objective, x0, method=OPTIMIZER, options={"maxiter": maxiter})

        histories.append(history)
        runs.append(
            OptimizerRun(
                initial_params=np.array(x0, dtype=float),
                params=np.array(result.x, dtype=float),
                initial_energy=history[0],
                energy=float(result.fun),
                nfev=int(result.nfev),
                success=bool(result.success),
                status=int(result.status),
                message=str(result.message),
                termination=classify_termination(result, maxiter, history),
            )
        )

    return QAOAOptimizationResult(runs=runs, energy_history=histories)


# ------------------------------------------------------- layerwise initialization


def interpolate_angles(
    betas: Sequence[float], gammas: Sequence[float]
) -> tuple[np.ndarray, np.ndarray]:
    """INTERP: p angles per kind -> p + 1 angles per kind (see module docstring)."""
    betas, gammas = np.asarray(betas, dtype=float), np.asarray(gammas, dtype=float)
    if betas.ndim != 1 or betas.shape != gammas.shape or len(betas) < 1:
        raise ValueError(
            f"Need equal, non-empty 1-D betas and gammas, got {betas.shape} and {gammas.shape}."
        )

    def stretch(angles: np.ndarray) -> np.ndarray:
        p = len(angles)
        padded = np.concatenate(([0.0], angles, [0.0]))  # angle_0 = angle_{p+1} = 0
        i = np.arange(1, p + 2)
        return (i - 1) / p * padded[i - 1] + (p - i + 1) / p * padded[i]

    return stretch(betas), stretch(gammas)


@dataclass
class LayerwiseStep:
    """One depth of a layerwise run: its circuit and the optimization at that depth."""

    reps: int
    circuit: QuantumCircuit
    scale: float
    optimization: QAOAOptimizationResult


def optimize_layerwise(
    cost_op: SparsePauliOp,
    max_reps: int,
    *,
    restarts: int = 5,
    maxiter: int = 200,
    seed: int | None = None,
    estimator: BaseEstimatorV2 | None = None,
    deeper_restarts: int | None = None,
) -> list[LayerwiseStep]:
    """Optimize p = 1 .. max_reps, starting each p > 1 from INTERP of the previous best angles.

    p = 1 uses `restarts` random starts and keeps the best. Every deeper level uses the
    interpolated start as its first start, plus `deeper_restarts - 1` random starts
    (default: the same number as `restarts`). deeper_restarts = 1 means pure transfer: one start
    per deeper level, the interpolated one. Returns one LayerwiseStep per depth, in order.
    """
    if max_reps < 1:
        raise ValueError(f"max_reps must be at least 1, got {max_reps}.")
    deeper_restarts = restarts if deeper_restarts is None else deeper_restarts
    estimator = estimator or make_estimator()
    steps: list[LayerwiseStep] = []
    start: tuple[np.ndarray, np.ndarray] | None = None
    for reps in range(1, max_reps + 1):
        circuit, scale = build_qaoa_circuit(cost_op, reps)
        optimization = optimize(
            circuit,
            cost_op,
            restarts=restarts if reps == 1 else deeper_restarts,
            maxiter=maxiter,
            seed=seed,
            estimator=estimator,
            initial_betas=None if start is None else start[0],
            initial_gammas=None if start is None else start[1],
        )
        steps.append(LayerwiseStep(reps, circuit, scale, optimization))
        start = interpolate_angles(*split_params(circuit, optimization.best_params))
    return steps
