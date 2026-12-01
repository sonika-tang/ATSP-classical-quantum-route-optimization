"""Classical outer loop of QAOA: tune (beta, gamma) with COBYLA to minimize <H_C>.

The optimizer minimizes the physical <H_C> (UNSCALED cost_op, identity offset included), while
the circuit itself is built from cost_op / scale (see circuit.py). Because scale > 0 is constant,
both have the same minimizer.

Every restart is kept as an OptimizerRun, including how it ended (converged, hit the
evaluation limit, or something else), so a returned result is never mistaken for convergence.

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

from atsp.qaoa.circuit import BETA_NAME, check_params, join_params, parameter_kind

SIMULATOR_METHOD = "statevector"  # Aer simulation method (exact, noise-free)
OPTIMIZER = "COBYLA"
BETA_RANGE = (0.0, np.pi)  # the RX(2 beta) mixer repeats every pi in beta
GAMMA_RANGE = (0.0, 2 * np.pi)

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
