"""The common simulator interface (Phase 5.2): SimulatorConfig, SimulatorPrimitives,
resolve_primitives and the metadata saved with every QAOA run.

Energy accuracy and sampling behaviour are tested separately: both estimators are exact, so
their energies must agree to ~1e-9; the samplers use different random generators, so their
counts are compared only where the outcome is deterministic (a basis state).
"""

import json

import numpy as np
import pytest
import qiskit
import qiskit_aer
import scipy
from qiskit import QuantumCircuit
from qiskit.primitives import (
    BaseEstimatorV2,
    StatevectorEstimator,
    StatevectorSampler,
)
from qiskit.quantum_info import Statevector
from qiskit_aer.primitives import EstimatorV2 as AerEstimator
from qiskit_aer.primitives import SamplerV2 as AerSampler

from atsp.core import PHNOM_PENH_MATRIX_PATH, TOY_MATRIX_PATH, load_matrix
from atsp.qaoa.circuit import build_qaoa_circuit, join_params, measured_circuit
from atsp.qaoa.encoding import encode_tour
from atsp.qaoa.optimizer import expected_energy, optimize
from atsp.qaoa.optimizers import AdamConfig, CobylaConfig, SpsaConfig
from atsp.qaoa.primitives import (
    AER,
    AER_METHOD,
    CUSTOM,
    EXACT_PRECISION,
    IDEAL,
    REFERENCE,
    REFERENCE_METHOD,
    SIMULATORS,
    SimulatorConfig,
    SimulatorPrimitives,
    estimator_precision,
    resolve_primitives,
    simulator_metadata,
)
from atsp.qaoa.qiskit_operator import build_cost_hamiltonian_model
from atsp.qaoa.solver import decode_counts, run_qaoa, sample_counts

ORIGINAL_KEYS = {
    "simulator",
    "estimator",
    "sampler",
    "aer_method",
    "sampler_seed",
    "versions",
}
CLASSES = {
    AER: (AerEstimator, AerSampler),
    REFERENCE: (StatevectorEstimator, StatevectorSampler),
}
CLASS_PATHS = {
    AER: ("qiskit_aer.primitives.EstimatorV2", "qiskit_aer.primitives.SamplerV2"),
    REFERENCE: (
        "qiskit.primitives.StatevectorEstimator",
        "qiskit.primitives.StatevectorSampler",
    ),
}


@pytest.fixture(scope="module")
def toy():
    return build_cost_hamiltonian_model(load_matrix(TOY_MATRIX_PATH), 20)


@pytest.fixture(scope="module")
def real():
    return build_cost_hamiltonian_model(load_matrix(PHNOM_PENH_MATRIX_PATH), 36.764375)


class PlainEstimator(BaseEstimatorV2):
    """A custom estimator that exposes no precision setting (delegates the computation)."""

    def __init__(self):
        self._inner = StatevectorEstimator()

    def run(self, pubs, *, precision=None):
        return self._inner.run(pubs, precision=precision)


# ------------------------------------------------------------------ configuration


def test_config_defaults_and_derived_settings():
    config = SimulatorConfig(shots=256)
    assert config.simulator == AER and config.seed is None
    assert (config.mode, config.method, config.precision) == (
        IDEAL,
        AER_METHOD,
        EXACT_PRECISION,
    )
    reference = SimulatorConfig(simulator=REFERENCE, shots=64, seed=7)
    assert reference.method == REFERENCE_METHOD
    assert reference.to_dict() == {
        "simulator": REFERENCE,
        "mode": IDEAL,
        "method": REFERENCE_METHOD,
        "estimator_precision": 0.0,
        "shots": 64,
        "sampler_seed": 7,
    }
    json.dumps(reference.to_dict())


def test_config_has_no_hidden_shot_default():
    with pytest.raises(TypeError):
        SimulatorConfig(simulator=AER)  # shots is required


@pytest.mark.parametrize(
    "kwargs, fragment",
    [
        ({"simulator": "gpu", "shots": 8}, "simulator"),
        ({"shots": 0}, "shots"),
        ({"shots": 1.5}, "shots"),
        ({"shots": True}, "shots"),
        ({"shots": 8, "seed": -1}, "seed"),
        ({"shots": 8, "seed": 2.0}, "seed"),
        ({"shots": 8, "seed": False}, "seed"),
    ],
)
def test_config_validation(kwargs, fragment):
    with pytest.raises(ValueError, match=fragment):
        SimulatorConfig(**kwargs)


def test_config_accepts_numpy_integers():
    config = SimulatorConfig(shots=np.int64(32), seed=np.int64(3))
    assert config.shots == 32 and config.seed == 3
    assert type(config.shots) is int and type(config.seed) is int


# ------------------------------------------------------------------ primitives


@pytest.mark.parametrize("simulator", SIMULATORS)
def test_build_gives_the_named_primitives(simulator):
    primitives = SimulatorConfig(simulator=simulator, shots=128, seed=5).build()
    estimator_class, sampler_class = CLASSES[simulator]
    assert isinstance(primitives, SimulatorPrimitives)
    assert isinstance(primitives.estimator, estimator_class)
    assert isinstance(primitives.sampler, sampler_class)
    assert primitives.name == primitives.label == simulator
    assert not primitives.injected
    assert primitives.mode == IDEAL
    assert primitives.sampler_seed == 5 and primitives.sampler.seed == 5
    assert primitives.shots == 128
    assert estimator_precision(primitives.estimator) == EXACT_PRECISION


def test_aer_uses_the_statevector_method_for_both_primitives():
    primitives = SimulatorConfig(simulator=AER, shots=8).build()
    assert primitives.estimator.options.backend_options == {"method": AER_METHOD}
    assert primitives.sampler.options.backend_options == {"method": AER_METHOD}
    assert primitives.estimator.options.default_precision == EXACT_PRECISION


def test_each_build_gives_fresh_primitives():
    config = SimulatorConfig(simulator=REFERENCE, shots=8, seed=1)
    first, second = config.build(), config.build()
    assert first.estimator is not second.estimator
    assert first.sampler is not second.sampler


def test_estimator_precision_of_custom_primitives_is_unknown():
    assert estimator_precision(PlainEstimator()) is None
    assert estimator_precision(StatevectorEstimator(default_precision=0.01)) == 0.01


# ------------------------------------------------------------------ resolution


def test_resolve_named_simulator_equals_the_config():
    primitives = resolve_primitives(REFERENCE, seed=4, shots=64)
    assert primitives.label == REFERENCE and not primitives.injected
    assert primitives.sampler_seed == 4 and primitives.shots == 64
    assert isinstance(primitives.estimator, StatevectorEstimator)
    default = resolve_primitives(seed=4, shots=64)
    assert default.label == AER and isinstance(default.estimator, AerEstimator)


def test_injected_estimator_is_labelled_custom_and_the_sampler_is_built():
    estimator = PlainEstimator()
    primitives = resolve_primitives(estimator=estimator, seed=9, shots=16)
    assert primitives.estimator is estimator
    assert isinstance(
        primitives.sampler, AerSampler
    )  # built from the default simulator
    assert primitives.sampler_seed == 9 and primitives.sampler.seed == 9
    assert primitives.injected_estimator and not primitives.injected_sampler
    assert primitives.label == CUSTOM and primitives.mode is None
    assert primitives.method is None


def test_injected_sampler_keeps_its_own_seed():
    sampler = StatevectorSampler(seed=123)
    primitives = resolve_primitives(sampler=sampler, seed=9, shots=16)
    assert primitives.sampler is sampler and primitives.sampler.seed == 123
    assert primitives.sampler_seed is None  # 9 seeds only the optimizer starts
    assert isinstance(primitives.estimator, AerEstimator)
    meta = primitives.metadata()
    assert meta["simulator"] == CUSTOM
    assert meta["injected"] == {"estimator": False, "sampler": True}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"simulator": REFERENCE, "estimator": StatevectorEstimator()},
        {"simulator": AER, "sampler": StatevectorSampler()},
    ],
)
def test_named_simulator_and_injected_primitive_conflict(kwargs):
    with pytest.raises(ValueError, match="not both"):
        resolve_primitives(**kwargs, shots=8)


def test_unknown_simulator_is_rejected():
    with pytest.raises(ValueError, match="simulator"):
        resolve_primitives("gpu", shots=8)


# ------------------------------------------------------------------ metadata


@pytest.mark.parametrize("simulator", SIMULATORS)
def test_named_metadata(simulator):
    meta = SimulatorConfig(simulator=simulator, shots=256, seed=3).build().metadata()
    assert ORIGINAL_KEYS <= set(meta)
    assert meta["simulator"] == simulator
    assert (meta["estimator"], meta["sampler"]) == CLASS_PATHS[simulator]
    assert meta["aer_method"] == (AER_METHOD if simulator == AER else None)
    assert meta["sampler_seed"] == 3 and meta["shots"] == 256
    assert meta["mode"] == IDEAL
    assert meta["method"] == (AER_METHOD if simulator == AER else REFERENCE_METHOD)
    assert meta["estimator_precision"] == 0.0
    assert meta["injected"] == {"estimator": False, "sampler": False}
    assert meta["versions"] == {
        "python": meta["versions"]["python"],
        "qiskit": qiskit.__version__,
        "qiskit_aer": qiskit_aer.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }
    json.dumps(meta)


def test_legacy_metadata_call_keeps_its_original_values():
    """The old positional call still works and gives the same six original values."""
    meta = simulator_metadata(
        AER, AerEstimator(), StatevectorSampler(), None, injected=True
    )
    assert meta["simulator"] == CUSTOM and meta["aer_method"] is None
    assert meta["mode"] is None and meta["method"] is None
    assert meta["injected"] == {"estimator": None, "sampler": None}  # not stated


# ------------------------------------------------------------------ estimator


@pytest.mark.parametrize("reps", [1, 2])
def test_estimators_agree_on_the_unscaled_energy_with_the_offset_once(real, reps):
    circuit, _ = build_qaoa_circuit(real, reps)
    params = np.random.default_rng(reps).uniform(0, np.pi, circuit.num_parameters)
    exact = Statevector(circuit.assign_parameters(params)).expectation_value(
        real.operator
    )
    energies = {}
    for simulator in SIMULATORS:
        primitives = SimulatorConfig(simulator=simulator, shots=1).build()
        energies[simulator] = expected_energy(
            circuit, params, real, primitives.estimator
        )
        zero = expected_energy(circuit, np.zeros(2 * reps), real, primitives.estimator)
        assert zero == pytest.approx(real.offset, abs=1e-8)  # E0 once, not 0 or 2 E0
    assert energies[AER] == pytest.approx(energies[REFERENCE], rel=1e-10, abs=1e-9)
    assert energies[REFERENCE] == pytest.approx(exact.real, rel=1e-10, abs=1e-9)


@pytest.mark.parametrize("simulator", SIMULATORS)
@pytest.mark.parametrize(
    "config",
    [
        CobylaConfig(),
        SpsaConfig(maxiter=4, learning_rate=0.05),
        AdamConfig(maxiter=1),
    ],
    ids=["COBYLA", "SPSA", "ADAM"],
)
def test_every_optimizer_runs_on_every_simulator(toy, simulator, config):
    """All six combinations at the primary depth p = 2 through the same interface."""
    circuit, _ = build_qaoa_circuit(toy, 2)
    estimator = SimulatorConfig(simulator=simulator, shots=1).build().estimator
    budget = 400
    run = optimize(
        circuit,
        toy,
        restarts=1,
        maxiter=budget,
        seed=0,
        estimator=estimator,
        optimizer=config,
    ).best_run
    assert run.optimizer == config.name
    assert run.circuit_executions <= budget
    assert run.params.shape == (4,)  # [beta_0, beta_1, gamma_0, gamma_1]
    exact = Statevector(circuit.assign_parameters(run.params)).expectation_value(
        toy.operator
    )
    assert run.energy == pytest.approx(exact.real, abs=1e-8)


# ------------------------------------------------------------------ sampler


@pytest.mark.parametrize("simulator", SIMULATORS)
def test_same_config_gives_the_same_counts(toy, simulator):
    circuit, _ = build_qaoa_circuit(toy, 2)
    params = join_params(circuit, [0.3, 0.1], [0.8, 0.4])
    config = SimulatorConfig(simulator=simulator, shots=300, seed=5)
    counts = [
        sample_counts(circuit, params, config.shots, sampler=config.build().sampler)
        for _ in range(2)
    ]
    assert counts[0] == counts[1]
    assert sum(counts[0].values()) == config.shots
    assert all(len(bitstring) == toy.num_qubits for bitstring in counts[0])


@pytest.mark.parametrize("simulator", SIMULATORS)
def test_both_samplers_keep_the_qubit_to_bit_mapping(simulator):
    """A basis state has one outcome, so both samplers must return it for every shot."""
    matrix = load_matrix(PHNOM_PENH_MATRIX_PATH)
    tour = (2, 4, 3, 1)
    bits = encode_tour(tour, len(matrix))
    prepare = QuantumCircuit(len(bits))
    for qubit, bit in enumerate(bits):
        if bit:
            prepare.x(qubit)
    sampler = SimulatorConfig(simulator=simulator, shots=50, seed=1).build().sampler
    result = sampler.run([measured_circuit(prepare)], shots=50).result()
    counts = dict(result[0].data.meas.get_counts())
    assert counts == {"0010010000011000": 50}
    (sample,) = decode_counts(counts, matrix)
    assert sample.valid and sample.tour == tour


def test_sample_counts_rejects_non_integer_shots(toy):
    circuit, _ = build_qaoa_circuit(toy, 1)
    with pytest.raises(ValueError, match="shots"):
        sample_counts(circuit, np.zeros(2), 0, seed=1)
    with pytest.raises(ValueError, match="shots"):
        sample_counts(circuit, np.zeros(2), 8.5, seed=1)


# ------------------------------------------------------------------ run_qaoa


@pytest.mark.parametrize("simulator", SIMULATORS)
def test_run_qaoa_records_the_full_metadata(simulator):
    toy_matrix = load_matrix(TOY_MATRIX_PATH)
    run = run_qaoa(
        toy_matrix,
        20,
        reps=2,
        restarts=1,
        shots=96,
        seed=4,
        maxiter=10,
        simulator=simulator,
    )
    meta = run.simulator
    expected = SimulatorConfig(simulator=simulator, shots=96, seed=4).build()
    assert meta == expected.metadata()
    assert sum(run.counts.values()) == 96 == meta["shots"]
    assert run.report()["simulator"] == simulator


def test_run_qaoa_with_injected_primitives_never_claims_a_named_simulator():
    toy_matrix = load_matrix(TOY_MATRIX_PATH)
    run = run_qaoa(
        toy_matrix,
        20,
        reps=1,
        restarts=1,
        shots=32,
        seed=2,
        maxiter=6,
        estimator=PlainEstimator(),
        sampler=StatevectorSampler(seed=2),
    )
    meta = run.simulator
    assert meta["simulator"] == CUSTOM and meta["mode"] is None
    assert meta["aer_method"] is None and meta["method"] is None
    assert meta["estimator"].endswith("PlainEstimator")
    assert meta["estimator_precision"] is None
    assert meta["sampler_seed"] is None
    assert meta["injected"] == {"estimator": True, "sampler": True}
    assert meta["shots"] == 32


def test_run_qaoa_rejects_bad_settings_before_optimizing():
    toy_matrix = load_matrix(TOY_MATRIX_PATH)
    with pytest.raises(ValueError, match="shots"):
        run_qaoa(toy_matrix, 20, 1, 1, 0, simulator=REFERENCE)
    with pytest.raises(ValueError, match="seed"):
        run_qaoa(toy_matrix, 20, 1, 1, 8, seed=-3, simulator=REFERENCE)
