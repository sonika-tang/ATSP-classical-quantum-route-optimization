"""The fixed QAOA configuration of the web application, chosen by the optimizer x simulator
benchmark benchmark_20261202_134734 (v1), archived in results/archive/old_benchmark_v1/ (open
REPORT.md there). It was run in results/qaoa_optimizer_simulator_benchmark/
benchmark_20261202_134734/, moved byte for byte to results/QAOA_Benchmark/ and then, unchanged,
to the archive when benchmark v2 started (results/qaoa_benchmark_v2/);
selected_configuration.json still records the original path, so the benchmark is identified by
BENCHMARK_ID rather than by its folder. The profile stays on v1 until a completed v2 analysis
is reviewed and adopted by hand.

Normal API requests cannot change the optimizer, its settings, the simulator or the
initialization: schemas.QaoaConfig rejects any value that differs from this profile. Depth p,
shots, restarts, evaluation budget, seed and the penalty stay user settings. The research
code (atsp.qaoa, atsp.experiments) keeps all three benchmarked optimizers (COBYLA, SPSA, Adam)
and both simulators.

tests/test_api.py checks that these constants equal the benchmark's selected_configuration.json.
"""

from typing import Any

from atsp.qaoa.optimizer import RANDOM_INIT
from atsp.qaoa.optimizers import CobylaConfig, OptimizerConfig
from atsp.qaoa.primitives import AER, AER_METHOD

OPTIMIZER = "COBYLA"
SIMULATOR = AER
INITIALIZATION = RANDOM_INIT
BENCHMARK_ID = "benchmark_20261202_134734"  # from the frozen created_at; never changes
BENCHMARK = "results/archive/old_benchmark_v1"
REPORT_FILE = f"{BENCHMARK}/REPORT.md"
DETAILS = f"{BENCHMARK}/supporting_data/experiment_details"
SELECTION_FILE = f"{DETAILS}/selected_configuration.json"
CONFIG_FILE = f"{DETAILS}/experiment_config.json"


def optimizer_config() -> OptimizerConfig:
    """The selected optimizer with the exact settings it was benchmarked with (scipy defaults)."""
    return CobylaConfig()


def describe() -> dict[str, Any]:
    """Read-only description for GET /api/capabilities and every QAOA result."""
    return {
        "source": "benchmark",
        "user_configurable": False,
        "optimizer": OPTIMIZER,
        "optimizer_label": "COBYLA",
        "optimizer_kind": "Derivative-free, linear trust region (scipy)",
        "optimizer_settings": optimizer_config().to_dict(),
        "simulator": SIMULATOR,
        "simulator_label": "Aer",
        "simulator_kind": f"qiskit-aer EstimatorV2 / SamplerV2, {AER_METHOD} method "
        "(exact expectation values, noise-free)",
        "initialization": INITIALIZATION,
        "initialization_label": "Random",
        "benchmark_id": BENCHMARK_ID,
        "benchmark": BENCHMARK,
        "selection_report": REPORT_FILE,
        "summary": "Selected from 36 benchmark runs (COBYLA, SPSA, Adam x Aer, Reference x "
        "p = 1, 2 x 3 seeds): COBYLA gave valid routes in 12/12 runs with the highest "
        "valid-solution rate; Aer matches Reference's exact energies about 9.5x faster.",
    }
