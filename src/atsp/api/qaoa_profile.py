"""The fixed QAOA configuration of the web application: the deployment selection made from
QAOA benchmark v2 (benchmark_20261203_221222) and recorded in
results/qaoa_benchmark_v2/benchmark_20261203_221222/analysis/deployment_selection.json.

Two separate decisions exist for that benchmark, and both stay as recorded:
- the research selection (analysis/selection.json, pre-registered 1,024-shot validity rule):
  NO optimizer was eligible;
- the deployment selection (analysis/deployment_selection.json, 4,096 shots like Grover, decided
  at the optimizer's returned point, where the application samples): Adam is eligible in
  10/10 seeds and selected; COBYLA is also eligible (9/10) and is faster with a better median.

Normal API requests cannot change the optimizer, its settings, the gradient, the simulator or
the initialization: schemas.QaoaConfig rejects any value that differs from this profile. Depth
p, shots, restarts, the circuit-execution budget (maxiter), seed and the penalty stay user
settings; their defaults are the deployed values below. The research code (atsp.qaoa,
atsp.experiments) keeps all three optimizers and both simulators.

Three different counts, never to be merged:
- API `maxiter` (default 1,000): the per-restart budget of CIRCUIT EXECUTIONS (exact estimator
  evaluations, finite-difference probes included), enforced by optimizers.ObjectiveEvaluator;
- ADAM_STEP_LIMIT (100,000): Adam's internal step limit, set high so that the budget is what
  stops the run (as in the benchmark: 111 steps at p = 2);
- shots (default 4,096): the ONE final measurement at the returned point, not charged to the
  budget. Optimization itself uses the exact estimator (precision 0), never shots.

tests/test_api.py checks these constants against deployment_selection.json.
"""

from typing import Any

from atsp.qaoa.gradients import FINITE_DIFFERENCE
from atsp.qaoa.optimizer import RANDOM_INIT
from atsp.qaoa.optimizers import AdamConfig
from atsp.qaoa.primitives import AER, AER_METHOD, EXACT_PRECISION

OPTIMIZER = "ADAM"
SIMULATOR = AER
SIMULATOR_METHOD = AER_METHOD  # "statevector"
ESTIMATOR_PRECISION = EXACT_PRECISION  # 0: exact expectation values during optimization
INITIALIZATION = RANDOM_INIT  # seeded random start (the request's seed)
GRADIENT = FINITE_DIFFERENCE  # central differences of the energy, 2P evaluations
FINITE_DIFFERENCE_STEP = 1e-4
ADAM_STEP_LIMIT = 100_000  # Adam's internal maxiter (steps), NOT the API budget
LEARNING_RATE, BETA1, BETA2, EPSILON, TOL = 0.05, 0.9, 0.999, 1e-8, 1e-6
MEASUREMENT_POINT = "returned"  # run_qaoa samples at the optimizer's returned point

# Deployed defaults of the user settings (schemas.QaoaConfig).
DEFAULT_P = 2
SUPPORTED_DEPTHS = (1, 2)  # the depths benchmark v2 measured; the API accepts no others
DEFAULT_SHOTS = 4_096  # = Grover's shots in the application
DEFAULT_BUDGET = 1_000  # circuit executions per restart (API maxiter)
DEFAULT_RESTARTS = 1

BENCHMARK_ID = "benchmark_20261203_221222"
BENCHMARK = f"results/qaoa_benchmark_v2/{BENCHMARK_ID}"
DEPLOYMENT_FILE = f"{BENCHMARK}/analysis/deployment_selection.json"
RESEARCH_SELECTION_FILE = f"{BENCHMARK}/analysis/selection.json"
REPORT_FILE = f"{BENCHMARK}/analysis/REPORT.md"
CONFIG_FILE = f"{BENCHMARK}/config/experiment_config.json"


def optimizer_config() -> AdamConfig:
    """The selected optimizer with the exact settings of the benchmark runs."""
    return AdamConfig(
        maxiter=ADAM_STEP_LIMIT,
        learning_rate=LEARNING_RATE,
        beta1=BETA1,
        beta2=BETA2,
        epsilon=EPSILON,
        tol=TOL,
        gradient=GRADIENT,
        finite_difference_step=FINITE_DIFFERENCE_STEP,
    )


def num_angles(p: int) -> int:
    """QAOA parameters at depth p: one beta and one gamma per layer."""
    return 2 * p


def executions_per_step(p: int) -> int:
    """Circuit executions of one Adam step with central finite differences: 2P probes (one
    batched estimator call) plus the energy of the new iterate (optimizers.run_adam)."""
    return 2 * num_angles(p) + 1


def min_budget(p: int) -> int:
    """Smallest per-restart budget that completes one Adam step: the start's energy plus one
    step. p = 1: 6, p = 2: 10."""
    return 1 + executions_per_step(p)


def describe() -> dict[str, Any]:
    """Read-only description for GET /api/capabilities and every QAOA result."""
    return {
        "source": "deployment_selection",
        "user_configurable": False,
        "optimizer": OPTIMIZER,
        "optimizer_label": "Adam",
        "optimizer_kind": "Gradient-based (Adam), central finite-difference gradient, "
        f"h = {FINITE_DIFFERENCE_STEP:g}",
        "optimizer_settings": optimizer_config().to_dict(),
        "gradient": GRADIENT,
        "gradient_label": "Central finite differences",
        "finite_difference_step": FINITE_DIFFERENCE_STEP,
        "step_limit": ADAM_STEP_LIMIT,
        "step_limit_note": "Adam's internal step limit; set high so that the circuit-execution "
        "budget (maxiter) is what stops the run",
        "executions_per_step": {
            str(p): executions_per_step(p) for p in SUPPORTED_DEPTHS
        },
        "min_budget": {str(p): min_budget(p) for p in SUPPORTED_DEPTHS},
        "simulator": SIMULATOR,
        "simulator_label": "Aer",
        "simulator_method": SIMULATOR_METHOD,
        "estimator_precision": ESTIMATOR_PRECISION,
        "simulator_kind": f"qiskit-aer EstimatorV2 / SamplerV2, {SIMULATOR_METHOD} method; "
        "optimization uses exact expectation values (precision 0, noise-free), only the "
        "final measurement uses shots",
        "initialization": INITIALIZATION,
        "initialization_label": "Random (seeded)",
        "measurement_point": MEASUREMENT_POINT,
        "defaults": {
            "p": DEFAULT_P,
            "shots": DEFAULT_SHOTS,
            "maxiter": DEFAULT_BUDGET,
            "restarts": DEFAULT_RESTARTS,
        },
        "benchmark_id": BENCHMARK_ID,
        "benchmark": BENCHMARK,
        "deployment_record": DEPLOYMENT_FILE,
        "selection_report": REPORT_FILE,
        "research_selection": "The benchmark's pre-registered research selection "
        "(1,024-shot validity rule) found no eligible optimizer; that conclusion is unchanged.",
        "summary": "Deployment selection at 4,096 shots (calculated from the benchmark's exact "
        "probabilities, instance I1, Aer, p = 2, 10 seeds): Adam and COBYLA eligible, SPSA not. "
        "Adam leads on mean and worst-seed probability of measuring the optimal route; COBYLA "
        "is faster and has the better median. The eligibility rule was set after the "
        "benchmark data existed.",
    }
