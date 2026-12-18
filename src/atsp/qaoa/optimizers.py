"""Classical optimizers for the QAOA angles, all driving ONE shared objective.

The objective is unchanged: E(theta) = <psi(theta)| H_C |psi(theta)> of the transpiled circuit
(circuit.build_qaoa_circuit) with the UNSCALED cost operator, theta in circuit.parameters order
([betas..., gammas...], gammas normalized by the circuit scale). Every optimizer below gets the
same circuit, operator, estimator and starting point; only the update rule differs.

| Name        | Kind                                   | Gradient                          |
|-------------|----------------------------------------|-----------------------------------|
| COBYLA      | derivative-free, linear trust region   | none (scipy, the original path)   |
| SPSA        | stochastic gradient approximation      | 2-point random-direction ESTIMATE |
| ADAM        | adaptive first-order                   | exact parameter shift (default) or central finite differences |

Budget and counters (ObjectiveEvaluator). The common currency is the CIRCUIT EXECUTION: one
expectation value of one circuit at one parameter point. Every optimizer gets the same
`max_evaluations` budget of circuit executions per restart; the evaluator refuses to exceed it
(BudgetExhausted), so no optimizer can overspend silently. Counted separately:
    objective_evaluations         E(theta) at a parameter vector (incl. SPSA / FD perturbations)
    gradient_circuit_executions   gate-shifted circuits of the parameter-shift rule
    gradient_evaluations          gradient vectors (exact, finite-difference or SPSA estimates)
    primitive_calls               estimator.run calls (a batch counts once)
    iterations                    optimizer steps (scipy's nit, SPSA / Adam steps)
    circuit_executions = objective_evaluations + gradient_circuit_executions  <= budget

Angles are never wrapped or clipped: beta has period pi and the normalized gamma has no simple
period (it multiplies non-integer coefficients), so optimizers move freely in R^P.

Interface (one for all three optimizers):
    config     an immutable <Name>Config (CobylaConfig, SpsaConfig, AdamConfig); validated on
               construction; config.to_dict() is what results record; config.stochastic says
               whether the optimizer draws random numbers (SPSA only).
    run        run_optimizer(config, evaluator, x0, rng) -> Outcome dispatches to the runner
               registered in RUNNERS (run_cobyla, run_spsa, run_adam). Every runner has that
               signature, touches the objective ONLY through the evaluator, and reports how
               it ended in an Outcome. optimizer.optimize turns an Outcome plus the
               evaluator's counters into an OptimizerRun.
    objective  ObjectiveEvaluator(circuit, cost_op, estimator, budget). `cost_op` is a
               qiskit_operator.CostHamiltonian (preferred) or a bare SparsePauliOp; either way
               the UNSCALED operator (identity offset included once, circuit.cost_operator)
               is evaluated, so every energy is in real cost units.
"""

import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import ClassVar

import numpy as np
from qiskit import QuantumCircuit
from qiskit.primitives import BaseEstimatorV2
from scipy.optimize import minimize

from atsp.qaoa.circuit import HamiltonianInput, check_params, cost_operator
from atsp.qaoa.gradients import (
    FINITE_DIFFERENCE,
    GRADIENT_METHODS,
    PARAMETER_SHIFT,
    finite_difference_gradient,
    gate_parameter_map,
    parameter_shift_gradient,
)

# Why a parameter vector was evaluated (ObjectiveEvaluator.roles; measurement only, it never
# changes what is evaluated or charged):
#   CANDIDATE    a point the optimizer proposes as a solution (COBYLA's trial points, the start,
#                Adam's iterates, SPSA's baseline, its blocking checks and, with
#                SpsaConfig.evaluate_iterates, every SPSA iterate theta_k)
#   PROBE        a point evaluated only to estimate a gradient (SPSA's theta +- c_k delta,
#                Adam's central finite-difference points theta +- h e_i)
#   CALIBRATION  SPSA's learning-rate calibration pairs at the start point
CANDIDATE, PROBE, CALIBRATION = "candidate", "probe", "calibration"

# How a run ended (OptimizerRun.termination).
CONVERGED = "converged"
MAX_EVALUATIONS = "max_evaluations"  # the shared circuit-execution budget ran out
MAX_ITERATIONS = "max_iterations"  # the optimizer's own iteration limit
OTHER_TERMINATION = "other"


class OptimizerName(StrEnum):
    COBYLA = "COBYLA"
    SPSA = "SPSA"
    ADAM = "ADAM"


DEFAULT_OPTIMIZER = OptimizerName.COBYLA


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class _Config:
    name: ClassVar[OptimizerName]
    uses_gradient: ClassVar[bool] = False
    # True if the runner draws from its rng; optimizer.optimize then gives it its own seeded
    # stream (recorded as OptimizerRun.optimizer_seed), separate from the start-point stream.
    stochastic: ClassVar[bool] = False

    def __post_init__(self):
        for key, value in asdict(self).items():
            if isinstance(value, float | int) and not isinstance(value, bool):
                _check(math.isfinite(value), f"{key} must be finite, got {value}.")

    def to_dict(self) -> dict:
        return {"name": str(self.name), **asdict(self)}


@dataclass(frozen=True)
class CobylaConfig(_Config):
    """scipy COBYLA. The budget is its maxiter (= function evaluations). Unset options keep
    scipy's defaults, so the default config reproduces the original runs exactly."""

    name: ClassVar = OptimizerName.COBYLA
    rhobeg: float | None = None  # initial trust-region radius (scipy default 1.0)
    tol: float | None = None  # final trust-region radius (scipy default 1e-4)

    def __post_init__(self):
        super().__post_init__()
        _check(self.rhobeg is None or self.rhobeg > 0, "rhobeg must be > 0.")
        _check(self.tol is None or self.tol > 0, "tol must be > 0.")


@dataclass(frozen=True)
class SpsaConfig(_Config):
    """Spall's SPSA with gains a_k = a / (k + 1 + A)^alpha, c_k = c / (k + 1)^gamma.

    learning_rate None = calibrate a so the first step moves each angle by about 2 pi / 10
    (Spall 1998; as in Qiskit's SPSA), using CALIBRATION_STEPS extra perturbation pairs.
    """

    name: ClassVar = OptimizerName.SPSA
    stochastic: ClassVar = True
    maxiter: int = 100
    learning_rate: float | None = None  # a
    perturbation: float = 0.2  # c
    alpha: float = 0.602
    gamma: float = 0.101
    stability_constant: float = 0.0  # A
    # reject a step that raises the energy (+1 evaluation per step)
    blocking: bool = False
    seed: int | None = None  # perturbation directions; None: derived from the run seed
    # Measure every new iterate theta_{k+1} once (role CANDIDATE, charged to the budget):
    # 1 extra execution per step. Measurement only: the value never enters the update, so
    # the iterates are the same as without it. A step is started only if its 3 executions
    # (2 probes + the iterate) still fit in the budget. Off by default (original behaviour).
    evaluate_iterates: bool = False

    CALIBRATION_STEPS: ClassVar[int] = 5
    TARGET_MAGNITUDE: ClassVar[float] = 2 * np.pi / 10

    def to_dict(self) -> dict:
        data = super().to_dict()
        if not self.evaluate_iterates:
            # omitted when off: older stored configs unchanged
            data.pop("evaluate_iterates")
        return data

    def __post_init__(self):
        super().__post_init__()
        _check(self.maxiter >= 1, "maxiter must be >= 1.")
        _check(
            self.learning_rate is None or self.learning_rate > 0,
            "learning_rate must be > 0.",
        )
        _check(self.perturbation > 0, "perturbation must be > 0.")
        _check(
            0 < self.alpha <= 1 and 0 < self.gamma <= 1,
            "alpha, gamma must be in (0, 1].",
        )
        _check(self.stability_constant >= 0, "stability_constant must be >= 0.")
        _check(self.seed is None or self.seed >= 0, "seed must be >= 0.")


@dataclass(frozen=True)
class AdamConfig(_Config):
    """Adam (Kingma & Ba 2015) on the exact gradient of E (see gradients.py)."""

    name: ClassVar = OptimizerName.ADAM
    uses_gradient: ClassVar = True
    maxiter: int = 100
    learning_rate: float = 0.05
    beta1: float = 0.9
    beta2: float = 0.999
    epsilon: float = 1e-8
    # converged when a step moves the angles by less than this (2-norm)
    tol: float = 1e-6
    gradient: str = PARAMETER_SHIFT
    finite_difference_step: float = 1e-4  # only for gradient = "finite_difference"

    def __post_init__(self):
        super().__post_init__()
        _check(self.maxiter >= 1, "maxiter must be >= 1.")
        _check(self.learning_rate > 0, "learning_rate must be > 0.")
        _check(
            0 <= self.beta1 < 1 and 0 <= self.beta2 < 1,
            "beta1, beta2 must be in [0, 1).",
        )
        _check(self.epsilon > 0 and self.tol >= 0, "epsilon must be > 0 and tol >= 0.")
        _check(
            self.gradient in GRADIENT_METHODS,
            f"gradient must be one of {GRADIENT_METHODS}.",
        )
        _check(self.finite_difference_step > 0, "finite_difference_step must be > 0.")


OptimizerConfig = CobylaConfig | SpsaConfig | AdamConfig
CONFIG_TYPES: dict[OptimizerName, type] = {
    OptimizerName.COBYLA: CobylaConfig,
    OptimizerName.SPSA: SpsaConfig,
    OptimizerName.ADAM: AdamConfig,
}


def make_optimizer_config(name: str = DEFAULT_OPTIMIZER, **options) -> OptimizerConfig:
    """Validated config from a name and options. Unknown names or options raise ValueError."""
    try:
        kind = CONFIG_TYPES[OptimizerName(name)]
    except ValueError as error:
        raise ValueError(
            f"Unknown optimizer {name!r}; choose one of {[str(n) for n in OptimizerName]}."
        ) from error
    try:
        return kind(**options)
    except TypeError as error:
        raise ValueError(f"Unsupported option for {name}: {error}") from error


class BudgetExhausted(RuntimeError):
    """The shared circuit-execution budget would be exceeded."""


class NonFiniteGradientError(ValueError):
    """A gradient component is NaN or infinite; Adam stops without applying that step."""


@dataclass
class ObjectiveEvaluator:
    """The one QAOA objective every optimizer calls, with budget and counters.

    E(theta) = <psi(theta)| H_C |psi(theta)> of `circuit` (the estimator circuit from
    circuit.build_qaoa_circuit, theta in circuit.parameters order). `cost_op` may be given as
    a CostHamiltonian or a SparsePauliOp; it is stored as the UNSCALED operator
    (circuit.cost_operator), identity offset included, so the offset is counted exactly once
    and never added again. Every objective value, batch and gradient goes through here, so
    the budget check and the counters cannot be bypassed by an optimizer.
    """

    circuit: QuantumCircuit
    cost_op: HamiltonianInput
    estimator: BaseEstimatorV2
    max_evaluations: int
    history: list[float] = field(default_factory=list)  # every E(theta), in order
    points: list[np.ndarray] = field(default_factory=list)
    # CANDIDATE / PROBE / CALIBRATION per point
    roles: list[str] = field(default_factory=list)
    objective_evaluations: int = 0
    gradient_evaluations: int = 0
    gradient_circuit_executions: int = 0
    primitive_calls: int = 0
    budget_exhausted: bool = False
    # Wall-clock seconds spent inside estimator calls (simulation time on this computer, not
    # quantum hardware time). Measurement only: it never changes what is evaluated.
    estimator_time_s: float = 0.0
    _gate_map: object = None

    def __post_init__(self):
        self.cost_op = cost_operator(self.cost_op)  # always the bare, unscaled operator

    @property
    def circuit_executions(self) -> int:
        """Charged against max_evaluations: objective evaluations + gradient circuits."""
        return self.objective_evaluations + self.gradient_circuit_executions

    def record_gradient_estimate(self) -> None:
        """Count a gradient estimated by the optimizer itself from objective values it has
        already paid for (SPSA's two-point estimate); costs no extra circuit execution."""
        self.gradient_evaluations += 1

    def _reserve(self, executions: int) -> None:
        if self.circuit_executions + executions > self.max_evaluations:
            self.budget_exhausted = True
            raise BudgetExhausted(
                f"Evaluation budget of {self.max_evaluations} circuit executions reached."
            )

    def require(self, executions: int) -> None:
        """Raise BudgetExhausted unless `executions` more circuit executions fit (reserves
        nothing, counts nothing)."""
        self._reserve(executions)

    def _record(self, points: np.ndarray, values: np.ndarray, role: str) -> None:
        for point, value in zip(points, values, strict=True):
            self.points.append(np.array(point, dtype=float))
            self.history.append(float(value))
            self.roles.append(role)
        self.objective_evaluations += len(points)

    def energy(self, params: np.ndarray, role: str = CANDIDATE) -> float:
        params = check_params(self.circuit, params)
        self._reserve(1)
        started = time.perf_counter()
        result = self.estimator.run([(self.circuit, self.cost_op, params)]).result()
        self.estimator_time_s += time.perf_counter() - started
        self.primitive_calls += 1
        value = float(np.asarray(result[0].data.evs).reshape(-1)[0])
        self._record(params[None, :], np.array([value]), role)
        return value

    def energies(self, points: np.ndarray, role: str = CANDIDATE) -> np.ndarray:
        """E at several parameter vectors in ONE primitive call."""
        points = np.asarray(points, dtype=float)
        for point in points:
            check_params(self.circuit, point)
        self._reserve(len(points))
        started = time.perf_counter()
        result = self.estimator.run([(self.circuit, self.cost_op, points)]).result()
        self.estimator_time_s += time.perf_counter() - started
        self.primitive_calls += 1
        values = np.asarray(result[0].data.evs, dtype=float).reshape(-1)
        self._record(points, values, role)
        return values

    def gradient(self, params: np.ndarray, method: str, step: float) -> np.ndarray:
        """dE/dtheta; raises NonFiniteGradientError if any component is not finite."""
        params = check_params(self.circuit, params)
        if method == PARAMETER_SHIFT:
            if self._gate_map is None:
                self._gate_map = gate_parameter_map(self.circuit)
            self._reserve(2 * self._gate_map.num_gates)
            started = time.perf_counter()
            grad, executions = parameter_shift_gradient(
                self._gate_map, params, self.cost_op, self.estimator
            )
            self.estimator_time_s += time.perf_counter() - started
            self.primitive_calls += 1
            self.gradient_circuit_executions += executions
        elif method == FINITE_DIFFERENCE:
            grad, _ = finite_difference_gradient(
                lambda points: self.energies(points, role=PROBE), params, step
            )
        else:
            raise ValueError(f"Unknown gradient method {method!r}.")
        self.gradient_evaluations += 1
        if not np.isfinite(grad).all():
            raise NonFiniteGradientError(f"Non-finite gradient {grad.tolist()}.")
        return grad

    def recorded_energy(self, params: np.ndarray) -> float | None:
        for point, value in zip(
            reversed(self.points), reversed(self.history), strict=True
        ):
            if np.array_equal(point, params):
                return value
        return None


@dataclass
class Outcome:
    """What a runner returns; optimizer.optimize turns it into an OptimizerRun.

    Only how the run ended: the energies and counters come from the ObjectiveEvaluator, never
    from the optimizer's own report. status: 0 converged, 1 iteration limit, 2 failure
    (non-finite values), -1 budget stop; COBYLA keeps scipy's status codes.
    """

    params: np.ndarray  # returned angles, circuit.parameters order
    success: bool
    status: int
    message: str
    termination: str  # CONVERGED, MAX_EVALUATIONS, MAX_ITERATIONS or OTHER_TERMINATION
    iterations: int | None  # completed optimizer steps (None if unknown)


Runner = Callable[
    [OptimizerConfig, ObjectiveEvaluator, np.ndarray, np.random.Generator], Outcome
]


def _best_evaluated(ev: ObjectiveEvaluator, fallback: np.ndarray) -> np.ndarray:
    finite = [k for k, v in enumerate(ev.history) if math.isfinite(v)]
    if not finite:
        return fallback
    return ev.points[min(finite, key=lambda k: ev.history[k])]


def _budget_outcome(ev: ObjectiveEvaluator, params: np.ndarray, iterations) -> Outcome:
    return Outcome(
        params=params,
        success=False,
        status=-1,
        message=f"Stopped: evaluation budget of {ev.max_evaluations} circuit executions "
        "reached.",
        termination=MAX_EVALUATIONS,
        iterations=iterations,
    )


def _failure_outcome(params: np.ndarray, message: str, iterations: int) -> Outcome:
    """A run stopped by a non-finite value; the offending step is never applied."""
    return Outcome(
        params=params,
        success=False,
        status=2,
        message=message,
        termination=OTHER_TERMINATION,
        iterations=iterations,
    )


def classify_termination(result, maxiter: int, history) -> str:
    """CONVERGED only if scipy reports success and every evaluated energy was finite."""
    if result.success and np.isfinite(history).all():
        return CONVERGED
    if not result.success and result.nfev >= maxiter:
        return MAX_EVALUATIONS
    return OTHER_TERMINATION


def run_cobyla(cfg: CobylaConfig, ev: ObjectiveEvaluator, x0, rng) -> Outcome:
    """The original QAOA optimizer path: same call, same options, same classification."""
    options = {"maxiter": ev.max_evaluations}
    if cfg.rhobeg is not None:
        options["rhobeg"] = cfg.rhobeg
    try:
        result = minimize(ev.energy, x0, method="COBYLA", options=options, tol=cfg.tol)
    except BudgetExhausted:  # COBYLA honours maxiter, so this is only a safety net
        return _budget_outcome(ev, _best_evaluated(ev, x0), None)
    return Outcome(
        params=np.array(result.x, dtype=float),
        success=bool(result.success),
        status=int(result.status),
        message=str(result.message),
        termination=classify_termination(result, ev.max_evaluations, ev.history),
        iterations=int(result.nit) if "nit" in result else None,
    )


def run_spsa(cfg: SpsaConfig, ev: ObjectiveEvaluator, x0, rng) -> Outcome:
    theta = np.array(x0, dtype=float)
    n = len(theta)
    c, A, alpha, gamma = cfg.perturbation, cfg.stability_constant, cfg.alpha, cfg.gamma
    done = 0  # completed steps (a blocked step counts: it was evaluated and decided)
    try:
        current = ev.energy(theta)  # baseline (and blocking reference)
        a = cfg.learning_rate
        if a is None:  # calibration: average |g_i| from a few pairs at x0
            magnitudes = []
            for _ in range(SpsaConfig.CALIBRATION_STEPS):
                delta = rng.choice([-1.0, 1.0], size=n)
                plus, minus = ev.energies(
                    np.stack([theta + c * delta, theta - c * delta]), role=CALIBRATION
                )
                magnitudes.append(abs(plus - minus) / (2 * c))
            mean = float(np.mean(magnitudes))
            a = (
                SpsaConfig.TARGET_MAGNITUDE * (A + 1) ** alpha / mean
                if mean > 0
                else 0.1
            )
        measure_iterates = cfg.evaluate_iterates and not cfg.blocking
        for k in range(1, cfg.maxiter + 1):
            if measure_iterates:
                ev.require(3)  # 2 probes + the new iterate; never a half-paid step
            a_k = a / (k + A) ** alpha
            c_k = c / k**gamma
            delta = rng.choice([-1.0, 1.0], size=n)  # Rademacher directions
            plus, minus = ev.energies(
                np.stack([theta + c_k * delta, theta - c_k * delta]), role=PROBE
            )
            ev.record_gradient_estimate()  # one stochastic gradient ESTIMATE
            with np.errstate(invalid="ignore"):  # non-finite values are rejected below
                estimate = (plus - minus) / (2 * c_k) * delta  # 1 / delta_i == delta_i
            if not np.isfinite(estimate).all():
                return _failure_outcome(
                    theta, "Non-finite SPSA gradient estimate.", done
                )
            candidate = theta - a_k * estimate
            if cfg.blocking:
                value = ev.energy(candidate)
                if value > current:
                    done = k
                    continue  # rejected: keep theta
                current = value
            theta = candidate
            done = k
            if measure_iterates:
                # the actual iterate, role CANDIDATE (not used by SPSA)
                ev.energy(theta)
    except BudgetExhausted:
        return _budget_outcome(ev, theta, done)
    return Outcome(
        params=theta,
        success=False,
        status=1,
        message=f"SPSA finished its {cfg.maxiter} iterations (SPSA has no convergence "
        "test).",
        termination=MAX_ITERATIONS,
        iterations=cfg.maxiter,
    )


def run_adam(cfg: AdamConfig, ev: ObjectiveEvaluator, x0, rng) -> Outcome:
    theta = np.array(x0, dtype=float)
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    done = 0  # completed (applied) steps
    try:
        ev.energy(theta)
        for k in range(1, cfg.maxiter + 1):
            grad = ev.gradient(theta, cfg.gradient, cfg.finite_difference_step)
            m = cfg.beta1 * m + (1 - cfg.beta1) * grad
            v = cfg.beta2 * v + (1 - cfg.beta2) * grad**2
            m_hat = m / (1 - cfg.beta1**k)
            v_hat = v / (1 - cfg.beta2**k)
            step = cfg.learning_rate * m_hat / (np.sqrt(v_hat) + cfg.epsilon)
            theta = theta - step
            done = k
            ev.energy(theta)  # monitor every iterate (it is also the returned point)
            if np.linalg.norm(step) < cfg.tol:
                return Outcome(
                    params=theta,
                    success=True,
                    status=0,
                    message=f"Step norm below tol = {cfg.tol}.",
                    termination=CONVERGED,
                    iterations=k,
                )
    except BudgetExhausted:
        return _budget_outcome(ev, theta, done)
    # Only a non-finite gradient is a normal stop (that step is never applied); any other
    # error, e.g. a wrong parameter shape, is a bug and propagates.
    except NonFiniteGradientError as error:
        return _failure_outcome(theta, str(error), done)
    return Outcome(
        params=theta,
        success=False,
        status=1,
        message=f"Reached maxiter = {cfg.maxiter} Adam steps.",
        termination=MAX_ITERATIONS,
        iterations=cfg.maxiter,
    )


RUNNERS: dict[OptimizerName, Runner] = {
    OptimizerName.COBYLA: run_cobyla,
    OptimizerName.SPSA: run_spsa,
    OptimizerName.ADAM: run_adam,
}


def run_optimizer(
    config: OptimizerConfig,
    evaluator: ObjectiveEvaluator,
    x0: np.ndarray,
    rng: np.random.Generator,
) -> Outcome:
    """Run one optimizer from x0 through the shared evaluator: the single entry point.

    Raises TypeError for anything that is not one of the three supported configs.
    """
    if not isinstance(config, tuple(CONFIG_TYPES.values())):
        raise TypeError(
            f"Expected one of {[t.__name__ for t in CONFIG_TYPES.values()]}, "
            f"got {type(config).__name__}."
        )
    return RUNNERS[config.name](config, evaluator, np.array(x0, dtype=float), rng)
