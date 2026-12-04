"""Classical outer loop of QAOA: tune (beta, gamma) with COBYLA (default), SPSA or Adam to
minimize <H_C>.

The optimizer minimizes the physical <H_C> (UNSCALED cost_op, identity offset included), while
the circuit itself is built from cost_op / scale (see circuit.py). Because scale > 0 is constant,
both have the same minimizer. The Hamiltonian may be passed as a qiskit_operator.CostHamiltonian
(preferred) or a bare SparsePauliOp; circuit.cost_operator turns either into the unscaled
operator, so the result is identical.

One restart = one optimizers.run_optimizer call through a fresh optimizers.ObjectiveEvaluator
(the shared objective, budget and counters); _run_once turns its Outcome and counters into an
OptimizerRun. What a run records, for every optimizer alike:
    initial_params / params       start and returned angles (circuit.parameters order)
    initial_energy / energy       objective at those angles, real cost units
    iterations, nfev (= objective_evaluations), gradient_evaluations,
    gradient_circuit_executions, circuit_executions (charged), primitive_calls, budget
    termination / success / status / message, execution_time_s (optimizer loop only)
    energy_history                every evaluated energy, per restart (QAOAOptimizationResult)
Budget: circuit_executions <= budget always. Not charged: one independent check of the final
energy when the optimizer never evaluated its own answer (energy_source = "verified"; SPSA,
budget stops), made outside the evaluator and so not counted in primitive_calls either.

Every restart is kept as an OptimizerRun, including how it ended (converged, hit the
evaluation limit, or something else), so a returned result is never mistaken for convergence.
The best restart is the one with the lowest FINITE energy; NaN and +/-inf are never selected,
and NonFiniteEnergyError is raised if no restart produced a finite energy. A run's energy is
the value this module evaluated at the returned angles, never scipy's result.fun, which
COBYLA silently replaces by a finite number when the objective is NaN or infinite.

Layerwise initialization (optimize_layerwise): optimize p = 1 from random starts, then start
each deeper level from the previous level's best angles, stretched to one more layer with the
INTERP rule of Zhou et al., Phys. Rev. X 10, 021067 (2020):

    angle'_i = (i - 1)/p * angle_{i-1} + (p - i + 1)/p * angle_i,   i = 1 .. p+1,
    with angle_0 = angle_{p+1} = 0          (p = 1 -> 2 simply repeats the angle)

The interpolated start is NOT guaranteed to be as good as the previous level (two copies of a
layer are a different circuit). Padding with zeros would reproduce it exactly, but INTERP
usually starts closer to a good optimum of the deeper circuit.

Random streams of a layerwise run (depth_seed_sequences): depth 1 uses the master seed itself,
so it equals a plain optimize(seed=seed) at p = 1; every deeper depth gets its own child of
np.random.SeedSequence(seed). The same master seed reproduces the whole run, and no two depths
share random draws.

Simulator: see primitives.py. The default estimator is Aer's EstimatorV2 (statevector method,
precision 0, so <H_C> is exact); simulator="reference" selects qiskit's StatevectorEstimator,
or pass any V2 estimator explicitly.
"""

import math
import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from qiskit import QuantumCircuit
from qiskit.primitives import BaseEstimatorV2

from atsp.qaoa.circuit import (
    BETA_NAME,
    HamiltonianInput,
    build_qaoa_circuit,
    check_params,
    cost_operator,
    join_params,
    parameter_kind,
    split_params,
)
from atsp.qaoa.optimizers import (
    CONVERGED,
    MAX_EVALUATIONS,
    MAX_ITERATIONS,
    OTHER_TERMINATION,
    CobylaConfig,
    ObjectiveEvaluator,
    OptimizerConfig,
    classify_termination,
    run_optimizer,
)
from atsp.qaoa.primitives import make_estimator, resolve_simulator

__all__ = [
    "CONVERGED",
    "MAX_EVALUATIONS",
    "MAX_ITERATIONS",
    "OTHER_TERMINATION",
    "classify_termination",
]

OPTIMIZER = "COBYLA"  # the default optimizer (see optimizers.OptimizerName for all)
BETA_RANGE = (0.0, np.pi)  # the RX(2 beta) mixer repeats every pi in beta
GAMMA_RANGE = (0.0, 2 * np.pi)

# Where the angles of a depth-p run start (solver.run_qaoa(initialization=...)).
RANDOM_INIT = "random"  # seeded random starts at depth p directly
LAYERWISE_INIT = (
    "layerwise"  # optimize_layerwise: p = 1, 2, ..., each from INTERP of the last
)
INITIALIZATIONS = (RANDOM_INIT, LAYERWISE_INIT)

Seed = int | np.random.SeedSequence | None


class NonFiniteEnergyError(ValueError):
    """No restart of an optimization produced a finite energy."""


def expected_energy(
    circuit: QuantumCircuit,
    params: np.ndarray,
    cost_op: HamiltonianInput,
    estimator: BaseEstimatorV2 | None = None,
) -> float:
    """<psi(params)| cost_op |psi(params)>. Pass the UNSCALED cost_op to get real cost units.

    cost_op: a CostHamiltonian (its unscaled operator is used) or any SparsePauliOp, used as
    given. params follow circuit.parameters order ([betas..., gammas...]). Any V2 estimator
    works; the default is primitives.make_estimator() (Aer).
    """
    params = check_params(circuit, params)
    estimator = make_estimator() if estimator is None else estimator
    result = estimator.run([(circuit, cost_operator(cost_op), params)]).result()
    return float(result[0].data.evs)


@dataclass(frozen=True)
class OptimizerRun:
    """One optimizer run (one restart). Returning parameters does NOT mean it converged.

    energy is the shared objective at `params`: the value recorded when the optimizer
    evaluated that point, or, if it never did (SPSA, Adam or a budget stop), an independent
    evaluation after the run (energy_source = "verified"). The optimizer's own report of its
    best value is never used.
    """

    initial_params: np.ndarray  # circuit.parameters order
    params: np.ndarray  # circuit.parameters order
    initial_energy: float
    energy: float  # final objective value (physical units)
    nfev: int  # objective evaluations E(theta)
    success: bool  # as reported by the optimizer
    status: int
    message: str
    termination: str  # CONVERGED, MAX_EVALUATIONS, MAX_ITERATIONS or OTHER_TERMINATION
    optimizer: str = OPTIMIZER
    config: dict = field(default_factory=dict)  # optimizers.<Name>Config.to_dict()
    iterations: int | None = None
    gradient_evaluations: int = 0
    gradient_circuit_executions: int = 0
    circuit_executions: int | None = None  # charged against `budget`
    primitive_calls: int | None = None
    budget: int | None = None
    energy_source: str = "recorded"  # or "verified"
    optimizer_seed: int | None = None  # SPSA's perturbation seed
    execution_time_s: float | None = None
    # Measurement only (benchmark v2): seconds inside estimator calls during the optimizer
    # loop, and every parameter vector the objective was evaluated at, in evaluation order
    # (row k belongs to energy_history[k]; shape (nfev, P)). Parameter-shift gradient
    # circuits are not objective evaluations and have no row.
    estimator_time_s: float | None = None
    evaluated_points: np.ndarray | None = field(default=None, repr=False)
    # Why each row of evaluated_points was evaluated: optimizers.CANDIDATE, PROBE or
    # CALIBRATION (measurement only; see ObjectiveEvaluator.roles).
    evaluation_roles: tuple[str, ...] | None = field(default=None, repr=False)

    @property
    def objective_evaluations(self) -> int:
        """Same as nfev: objective evaluations E(theta), incl. SPSA / FD perturbations."""
        return self.nfev


@dataclass
class QAOAOptimizationResult:
    """All restarts of one optimize call. Everything else is derived from `runs`."""

    runs: list[OptimizerRun]  # one per restart
    energy_history: list[list[float]]  # per restart, every evaluated energy in order

    @property
    def best_index(self) -> int:
        """Index in `runs` of the lowest finite energy (the first one on a tie).

        Raises NonFiniteEnergyError if every restart ended at NaN or +/-inf.
        """
        energies = np.array([run.energy for run in self.runs], dtype=float)
        finite = np.flatnonzero(np.isfinite(energies))
        if finite.size == 0:
            raise NonFiniteEnergyError(
                f"No restart produced a finite energy: {energies.tolist()}."
            )
        return int(finite[np.argmin(energies[finite])])

    @property
    def best_run(self) -> OptimizerRun:
        """The restart with the lowest finite final energy (see best_index)."""
        return self.runs[self.best_index]

    @property
    def best_params(self) -> np.ndarray:
        """Angles of best_run, in circuit.parameters order."""
        return self.best_run.params

    @property
    def best_energy(self) -> float:
        return self.best_run.energy

    @property
    def best_history(self) -> list[float]:
        """Every energy evaluated by best_run, in order."""
        return self.energy_history[self.best_index]

    @property
    def num_evaluations(self) -> int:
        """Objective evaluations summed over all restarts."""
        return sum(len(history) for history in self.energy_history)

    @property
    def restart_energies(self) -> list[float]:
        """Deprecated: use [run.energy for run in result.runs]."""
        warnings.warn(
            "restart_energies is deprecated; use [run.energy for run in result.runs].",
            DeprecationWarning,
            stacklevel=2,
        )
        return [run.energy for run in self.runs]

    @property
    def restart_evaluations(self) -> list[int]:
        """Deprecated: use [len(h) for h in result.energy_history]."""
        warnings.warn(
            "restart_evaluations is deprecated; use [len(h) for h in result.energy_history].",
            DeprecationWarning,
            stacklevel=2,
        )
        return [len(history) for history in self.energy_history]


def random_initial_point(
    circuit: QuantumCircuit, rng: np.random.Generator
) -> np.ndarray:
    """beta from BETA_RANGE, gamma from GAMMA_RANGE, in circuit.parameters order.

    optimize draws restart starts with this from default_rng(seed); experiments that must give
    several optimizers the same start draw it the same way.
    """
    point = []
    for parameter in circuit.parameters:
        low, high = (
            BETA_RANGE if parameter_kind(parameter) == BETA_NAME else GAMMA_RANGE
        )
        point.append(rng.uniform(low, high))
    return np.array(point)


_random_initial_point = random_initial_point  # former private name (tests import it)


def stochastic_seed(
    config: OptimizerConfig, root: np.random.SeedSequence
) -> int | None:
    """Seed of a stochastic optimizer's own random stream for one restart (None otherwise).

    The config's explicit seed if it has one, else a fresh child of `root` (each call spawns
    the next child). The start points use `root` itself, so they never depend on this.
    """
    if not config.stochastic:
        return None
    if config.seed is not None:
        return config.seed
    return int(root.spawn(1)[0].generate_state(1)[0])


def optimize(
    circuit: QuantumCircuit,
    cost_op: HamiltonianInput,
    *,
    restarts: int = 5,
    maxiter: int = 200,
    seed: Seed = None,
    estimator: BaseEstimatorV2 | None = None,
    simulator: str | None = None,
    initial_betas: Sequence[float] | None = None,
    initial_gammas: Sequence[float] | None = None,
    optimizer: OptimizerConfig | None = None,
) -> QAOAOptimizationResult:
    """Minimize expected_energy from `restarts` seeded starts; keep the best.

    optimizer: an optimizers.<Name>Config (default CobylaConfig(), the original behaviour).
    maxiter is the per-restart budget of CIRCUIT EXECUTIONS shared by every optimizer (for
    COBYLA: its maximum number of objective evaluations, as before).

    cost_op: a CostHamiltonian (preferred; its unscaled operator is used) or the UNSCALED
    SparsePauliOp, so energies are in real cost units. `circuit` is the estimator circuit
    from circuit.build_qaoa_circuit. With initial_betas and initial_gammas (one per layer,
    normalized gammas) the first restart starts there; later restarts are random. Start points depend only on `seed`, never on the optimizer, so every
    optimizer gets the same starts. seed may be an int or a np.random.SeedSequence. Give either
    an estimator or a simulator name (primitives.SIMULATORS), not both; neither means Aer.
    """
    if restarts < 1:
        raise ValueError(f"restarts must be at least 1, got {restarts}.")
    if maxiter < 1:
        raise ValueError(f"maxiter (evaluation budget) must be >= 1, got {maxiter}.")
    if (initial_betas is None) != (initial_gammas is None):
        raise ValueError("Pass both initial_betas and initial_gammas, or neither.")
    config = CobylaConfig() if optimizer is None else optimizer
    operator = cost_operator(cost_op)
    name = resolve_simulator(simulator, estimator)
    start = None
    if initial_betas is not None and initial_gammas is not None:
        start = join_params(circuit, initial_betas, initial_gammas)
    root = (
        seed
        if isinstance(seed, np.random.SeedSequence)
        else np.random.SeedSequence(seed)
    )
    rng = np.random.default_rng(
        root
    )  # start points: the same stream as default_rng(seed)
    estimator = make_estimator(name) if estimator is None else estimator

    histories: list[list[float]] = []
    runs: list[OptimizerRun] = []

    for restart in range(restarts):
        if restart == 0 and start is not None:
            x0 = start
        else:
            x0 = _random_initial_point(circuit, rng)
        # After x0 and from its own stream: start points never depend on the optimizer.
        run_seed = stochastic_seed(config, root)
        run, history = _run_once(
            circuit, operator, estimator, config, x0, maxiter, run_seed
        )
        runs.append(run)
        histories.append(history)

    return QAOAOptimizationResult(runs=runs, energy_history=histories)


def _run_once(
    circuit, cost_op, estimator, config, x0, budget, run_seed
) -> tuple[OptimizerRun, list[float]]:
    """One restart through the shared ObjectiveEvaluator: (run, every evaluated energy).

    cost_op is the bare unscaled operator (optimize resolves a CostHamiltonian first).
    execution_time_s covers the optimizer loop only, not the final verification.
    """
    evaluator = ObjectiveEvaluator(circuit, cost_op, estimator, budget)
    started = time.perf_counter()
    outcome = run_optimizer(
        config, evaluator, np.array(x0, dtype=float), np.random.default_rng(run_seed)
    )
    elapsed = time.perf_counter() - started

    params = np.asarray(outcome.params, dtype=float)
    termination, message, success = (
        outcome.termination,
        outcome.message,
        outcome.success,
    )
    energy_source = "recorded"
    if params.shape != (circuit.num_parameters,) or not np.isfinite(params).all():
        energy = (
            math.nan
        )  # never selected as best (best_run ignores non-finite energies)
        termination, success = OTHER_TERMINATION, False
        message = f"Invalid final parameters {params.tolist()}. {message}"
    else:
        energy = evaluator.recorded_energy(params)
        if energy is None:  # the optimizer never evaluated its own answer: check it now
            energy = expected_energy(circuit, params, cost_op, estimator)
            energy_source = "verified"
    initial_energy = evaluator.recorded_energy(np.array(x0, dtype=float))
    if initial_energy is None:
        initial_energy = evaluator.history[0] if evaluator.history else math.nan

    run = OptimizerRun(
        initial_params=np.array(x0, dtype=float),
        params=params,
        initial_energy=initial_energy,
        energy=energy,
        nfev=evaluator.objective_evaluations,
        success=success,
        status=outcome.status,
        message=message,
        termination=termination,
        optimizer=str(config.name),
        config=config.to_dict(),
        iterations=outcome.iterations,
        gradient_evaluations=evaluator.gradient_evaluations,
        gradient_circuit_executions=evaluator.gradient_circuit_executions,
        circuit_executions=evaluator.circuit_executions,
        primitive_calls=evaluator.primitive_calls,
        budget=budget,
        energy_source=energy_source,
        optimizer_seed=run_seed,
        execution_time_s=elapsed,
        estimator_time_s=evaluator.estimator_time_s,
        evaluated_points=(
            np.array(evaluator.points, dtype=float)
            if evaluator.points
            else np.empty((0, circuit.num_parameters))
        ),
        evaluation_roles=tuple(evaluator.roles),
    )
    return run, evaluator.history


# ------------------------------------------------------- layerwise initialization


def interpolate_angles(
    betas: Sequence[float], gammas: Sequence[float]
) -> tuple[np.ndarray, np.ndarray]:
    """INTERP: p angles per kind -> p + 1 angles per kind (see module docstring)."""
    betas, gammas = np.asarray(betas, dtype=float), np.asarray(gammas, dtype=float)
    if betas.ndim != 1 or betas.shape != gammas.shape or len(betas) < 1:
        raise ValueError(
            "Need equal, non-empty 1-D betas and gammas, "
            f"got {betas.shape} and {gammas.shape}."
        )

    def stretch(angles: np.ndarray) -> np.ndarray:
        p = len(angles)
        padded = np.concatenate(([0.0], angles, [0.0]))  # angle_0 = angle_{p+1} = 0
        i = np.arange(1, p + 2)
        return (i - 1) / p * padded[i - 1] + (p - i + 1) / p * padded[i]

    return stretch(betas), stretch(gammas)


def depth_seed_sequences(
    seed: int | None, max_reps: int
) -> list[np.random.SeedSequence]:
    """One independent, reproducible random stream per depth 1 .. max_reps.

    Depth 1 uses SeedSequence(seed) itself (the stream np.random.default_rng(seed) uses), so a
    layerwise p = 1 equals a plain optimize(seed=seed). Depth k > 1 uses child k - 2 of it,
    which never overlaps the parent's or another child's stream.
    """
    if max_reps < 1:
        raise ValueError(f"max_reps must be at least 1, got {max_reps}.")
    root = np.random.SeedSequence(seed)
    return [root, *root.spawn(max_reps - 1)]


@dataclass(frozen=True)
class LayerwiseStep:
    """One depth of a layerwise run: its circuit and the optimization at that depth."""

    reps: int
    circuit: QuantumCircuit
    scale: float
    optimization: QAOAOptimizationResult


def optimize_layerwise(
    cost_op: HamiltonianInput,
    max_reps: int,
    *,
    restarts: int = 5,
    maxiter: int = 200,
    seed: int | None = None,
    estimator: BaseEstimatorV2 | None = None,
    simulator: str | None = None,
    deeper_restarts: int | None = None,
    optimizer: OptimizerConfig | None = None,
) -> list[LayerwiseStep]:
    """Optimize p = 1 .. max_reps, starting each p > 1 from INTERP of the previous best angles.

    p = 1 uses `restarts` random starts and keeps the best. Every deeper level uses the
    interpolated start as its first start, plus `deeper_restarts - 1` random starts
    (default: the same number as `restarts`). deeper_restarts = 1 means pure transfer: one start
    per deeper level, the interpolated one. Each depth draws its random starts from its own
    stream (depth_seed_sequences). Returns one LayerwiseStep per depth, in order.
    cost_op: a CostHamiltonian (preferred) or the unscaled SparsePauliOp; both give the same
    circuits and energies.
    """
    seeds = depth_seed_sequences(seed, max_reps)
    deeper_restarts = restarts if deeper_restarts is None else deeper_restarts
    name = resolve_simulator(simulator, estimator)
    estimator = make_estimator(name) if estimator is None else estimator
    steps: list[LayerwiseStep] = []
    start: tuple[np.ndarray, np.ndarray] | None = None
    for reps in range(1, max_reps + 1):
        circuit, scale = build_qaoa_circuit(cost_op, reps)
        optimization = optimize(
            circuit,
            cost_op,
            restarts=restarts if reps == 1 else deeper_restarts,
            maxiter=maxiter,
            seed=seeds[reps - 1],
            estimator=estimator,
            initial_betas=None if start is None else start[0],
            initial_gammas=None if start is None else start[1],
            optimizer=optimizer,
        )
        steps.append(LayerwiseStep(reps, circuit, scale, optimization))
        start = interpolate_angles(*split_params(circuit, optimization.best_params))
    return steps
