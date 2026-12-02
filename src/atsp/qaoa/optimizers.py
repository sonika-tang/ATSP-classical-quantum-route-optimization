"""Classical optimizers for the QAOA angles, all driving ONE shared objective.

The objective is unchanged: E(theta) = <psi(theta)| H_C |psi(theta)> of the transpiled circuit
(circuit.build_qaoa_circuit) with the UNSCALED cost operator, theta in circuit.parameters order
([betas..., gammas...], gammas normalized by the circuit scale). Every optimizer below gets the
same circuit, operator, estimator and starting point; only the update rule differs.

| Name        | Kind                                   | Gradient                          |
|-------------|----------------------------------------|-----------------------------------|
| COBYLA      | derivative-free, linear trust region   | none (scipy, the original path)   |
| NELDER_MEAD | derivative-free simplex                | none (scipy)                      |
| POWELL      | derivative-free direction set          | none (scipy)                      |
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
"""

import math
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import ClassVar

import numpy as np
from qiskit import QuantumCircuit
from qiskit.primitives import BaseEstimatorV2
from qiskit.quantum_info import SparsePauliOp
from scipy.optimize import minimize

from atsp.qaoa.circuit import check_params
from atsp.qaoa.gradients import (
    FINITE_DIFFERENCE,
    GRADIENT_METHODS,
    PARAMETER_SHIFT,
    finite_difference_gradient,
    gate_parameter_map,
    parameter_shift_gradient,
)

# How a run ended (OptimizerRun.termination).
CONVERGED = "converged"
MAX_EVALUATIONS = "max_evaluations"  # the shared circuit-execution budget ran out
MAX_ITERATIONS = "max_iterations"  # the optimizer's own iteration limit
OTHER_TERMINATION = "other"


class OptimizerName(StrEnum):
    COBYLA = "COBYLA"
    SPSA = "SPSA"
    ADAM = "ADAM"
    NELDER_MEAD = "NELDER_MEAD"
    POWELL = "POWELL"


DEFAULT_OPTIMIZER = OptimizerName.COBYLA


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _finite(value: float | None) -> bool:
    return value is None or (isinstance(value, int | float) and math.isfinite(value))


@dataclass(frozen=True)
class _Config:
    name: ClassVar[OptimizerName]
    uses_gradient: ClassVar[bool] = False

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
class NelderMeadConfig(_Config):
    name: ClassVar = OptimizerName.NELDER_MEAD
    maxiter: int | None = None  # simplex iterations (None: limited by the budget only)
    xatol: float = 1e-4  # absolute parameter tolerance
    fatol: float = 1e-4  # absolute energy tolerance
    adaptive: bool = False  # dimension-adapted coefficients (Gao & Han 2012)

    def __post_init__(self):
        super().__post_init__()
        _check(self.maxiter is None or self.maxiter >= 1, "maxiter must be >= 1.")
        _check(self.xatol > 0 and self.fatol > 0, "xatol and fatol must be > 0.")


@dataclass(frozen=True)
class PowellConfig(_Config):
    name: ClassVar = OptimizerName.POWELL
    maxiter: int | None = None  # direction-set sweeps
    xtol: float = 1e-4  # line-search parameter tolerance
    ftol: float = 1e-4  # relative energy tolerance

    def __post_init__(self):
        super().__post_init__()
        _check(self.maxiter is None or self.maxiter >= 1, "maxiter must be >= 1.")
        _check(self.xtol > 0 and self.ftol > 0, "xtol and ftol must be > 0.")


@dataclass(frozen=True)
class SpsaConfig(_Config):
    """Spall's SPSA with gains a_k = a / (k + 1 + A)^alpha, c_k = c / (k + 1)^gamma.

    learning_rate None = calibrate a so the first step moves each angle by about 2 pi / 10
    (Spall 1998; as in Qiskit's SPSA), using CALIBRATION_STEPS extra perturbation pairs.
    """

    name: ClassVar = OptimizerName.SPSA
    maxiter: int = 100
    learning_rate: float | None = None  # a
    perturbation: float = 0.2  # c
    alpha: float = 0.602
    gamma: float = 0.101
    stability_constant: float = 0.0  # A
    blocking: bool = (
        False  # reject a step that raises the energy (+1 evaluation per step)
    )
    seed: int | None = None  # perturbation directions; None: derived from the run seed

    CALIBRATION_STEPS: ClassVar[int] = 5
    TARGET_MAGNITUDE: ClassVar[float] = 2 * np.pi / 10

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
    tol: float = (
        1e-6  # converged when a step moves the angles by less than this (2-norm)
    )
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


OptimizerConfig = (
    CobylaConfig | NelderMeadConfig | PowellConfig | SpsaConfig | AdamConfig
)
CONFIG_TYPES: dict[OptimizerName, type] = {
    OptimizerName.COBYLA: CobylaConfig,
    OptimizerName.NELDER_MEAD: NelderMeadConfig,
    OptimizerName.POWELL: PowellConfig,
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


# ------------------------------------------------------------------ objective


class BudgetExhausted(RuntimeError):
    """The shared circuit-execution budget would be exceeded."""


@dataclass
class ObjectiveEvaluator:
    """The one QAOA objective every optimizer calls, with budget and counters."""

    circuit: QuantumCircuit
    cost_op: SparsePauliOp
    estimator: BaseEstimatorV2
    max_evaluations: int
    history: list[float] = field(default_factory=list)  # every E(theta), in order
    points: list[np.ndarray] = field(default_factory=list)
    objective_evaluations: int = 0
    gradient_evaluations: int = 0
    gradient_circuit_executions: int = 0
    primitive_calls: int = 0
    budget_exhausted: bool = False
    _gate_map: object = None

    @property
    def circuit_executions(self) -> int:
        return self.objective_evaluations + self.gradient_circuit_executions

    def _reserve(self, executions: int) -> None:
        if self.circuit_executions + executions > self.max_evaluations:
            self.budget_exhausted = True
            raise BudgetExhausted(
                f"Evaluation budget of {self.max_evaluations} circuit executions reached."
            )

    def _record(self, points: np.ndarray, values: np.ndarray) -> None:
        for point, value in zip(points, values, strict=True):
            self.points.append(np.array(point, dtype=float))
            self.history.append(float(value))
        self.objective_evaluations += len(points)

    def energy(self, params: np.ndarray) -> float:
        params = check_params(self.circuit, params)
        self._reserve(1)
        result = self.estimator.run([(self.circuit, self.cost_op, params)]).result()
        self.primitive_calls += 1
        value = float(np.asarray(result[0].data.evs).reshape(-1)[0])
        self._record(params[None, :], np.array([value]))
        return value

    def energies(self, points: np.ndarray) -> np.ndarray:
        """E at several parameter vectors in ONE primitive call."""
        points = np.asarray(points, dtype=float)
        for point in points:
            check_params(self.circuit, point)
        self._reserve(len(points))
        result = self.estimator.run([(self.circuit, self.cost_op, points)]).result()
        self.primitive_calls += 1
        values = np.asarray(result[0].data.evs, dtype=float).reshape(-1)
        self._record(points, values)
        return values

    def gradient(self, params: np.ndarray, method: str, step: float) -> np.ndarray:
        """dE/dtheta; raises ValueError if any component is not finite."""
        params = check_params(self.circuit, params)
        if method == PARAMETER_SHIFT:
            if self._gate_map is None:
                self._gate_map = gate_parameter_map(self.circuit)
            self._reserve(2 * self._gate_map.num_gates)
            grad, executions = parameter_shift_gradient(
                self._gate_map, params, self.cost_op, self.estimator
            )
            self.primitive_calls += 1
            self.gradient_circuit_executions += executions
        elif method == FINITE_DIFFERENCE:
            grad, _ = finite_difference_gradient(self.energies, params, step)
        else:
            raise ValueError(f"Unknown gradient method {method!r}.")
        self.gradient_evaluations += 1
        if not np.isfinite(grad).all():
            raise ValueError(f"Non-finite gradient {grad.tolist()}.")
        return grad

    def recorded_energy(self, params: np.ndarray) -> float | None:
        for point, value in zip(
            reversed(self.points), reversed(self.history), strict=True
        ):
            if np.array_equal(point, params):
                return value
        return None


# ------------------------------------------------------------------- adapters


@dataclass
class Outcome:
    """What an adapter returns; optimizer.optimize turns it into an OptimizerRun."""

    params: np.ndarray
    success: bool
    status: int
    message: str
    termination: str
    iterations: int | None
    seed: int | None = None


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


def _run_scipy(
    method: str, options: dict, ev: ObjectiveEvaluator, x0: np.ndarray, tol=None
) -> Outcome:
    try:
        result = minimize(ev.energy, x0, method=method, options=options, tol=tol)
    except BudgetExhausted:
        # scipy's internal state is lost; its best point is the best one it evaluated.
        return _budget_outcome(ev, _best_evaluated(ev, x0), None)
    if result.success and np.isfinite(ev.history).all():
        termination = CONVERGED
    elif not result.success and ev.objective_evaluations >= ev.max_evaluations:
        termination = MAX_EVALUATIONS
    elif not result.success and "iteration" in str(result.message).lower():
        termination = MAX_ITERATIONS
    else:
        termination = OTHER_TERMINATION
    return Outcome(
        params=np.array(result.x, dtype=float),
        success=bool(result.success),
        status=int(result.status),
        message=str(result.message),
        termination=termination,
        iterations=int(result.nit) if "nit" in result else None,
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


def run_nelder_mead(cfg: NelderMeadConfig, ev, x0, rng) -> Outcome:
    options = {
        "maxfev": ev.max_evaluations,
        "xatol": cfg.xatol,
        "fatol": cfg.fatol,
        "adaptive": cfg.adaptive,
    }
    if cfg.maxiter is not None:
        options["maxiter"] = cfg.maxiter
    return _run_scipy("Nelder-Mead", options, ev, x0)


def run_powell(cfg: PowellConfig, ev, x0, rng) -> Outcome:
    options = {"maxfev": ev.max_evaluations, "xtol": cfg.xtol, "ftol": cfg.ftol}
    if cfg.maxiter is not None:
        options["maxiter"] = cfg.maxiter
    return _run_scipy("Powell", options, ev, x0)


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
                    np.stack([theta + c * delta, theta - c * delta])
                )
                magnitudes.append(abs(plus - minus) / (2 * c))
            mean = float(np.mean(magnitudes))
            a = (
                SpsaConfig.TARGET_MAGNITUDE * (A + 1) ** alpha / mean
                if mean > 0
                else 0.1
            )
        for k in range(1, cfg.maxiter + 1):
            a_k = a / (k + A) ** alpha
            c_k = c / k**gamma
            delta = rng.choice([-1.0, 1.0], size=n)  # Rademacher directions
            plus, minus = ev.energies(
                np.stack([theta + c_k * delta, theta - c_k * delta])
            )
            ev.gradient_evaluations += 1  # one stochastic gradient ESTIMATE
            with np.errstate(invalid="ignore"):  # non-finite values are rejected below
                estimate = (plus - minus) / (2 * c_k) * delta  # 1 / delta_i == delta_i
            if not np.isfinite(estimate).all():
                return Outcome(
                    theta,
                    False,
                    2,
                    "Non-finite SPSA gradient estimate.",
                    OTHER_TERMINATION,
                    done,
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
                    theta, True, 0, f"Step norm below tol = {cfg.tol}.", CONVERGED, k
                )
    except BudgetExhausted:
        return _budget_outcome(ev, theta, done)
    except ValueError as error:  # non-finite gradient: that step is never applied
        return Outcome(theta, False, 2, str(error), OTHER_TERMINATION, done)
    return Outcome(
        theta,
        False,
        1,
        f"Reached maxiter = {cfg.maxiter} Adam steps.",
        MAX_ITERATIONS,
        cfg.maxiter,
    )


RUNNERS = {
    OptimizerName.COBYLA: run_cobyla,
    OptimizerName.NELDER_MEAD: run_nelder_mead,
    OptimizerName.POWELL: run_powell,
    OptimizerName.SPSA: run_spsa,
    OptimizerName.ADAM: run_adam,
}
