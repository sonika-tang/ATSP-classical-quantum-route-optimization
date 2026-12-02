"""Tests for layerwise (INTERP) initialization: optimizer.interpolate_angles,
optimizer.optimize_layerwise and run_qaoa(initialization="layerwise"), on the 9-qubit toy, the
per-depth random streams, and a 16-qubit smoke test on the real matrix."""

from itertools import pairwise

import numpy as np
import pytest
from qiskit.quantum_info import SparsePauliOp, Statevector

from atsp.core import PHNOM_PENH_MATRIX_PATH, TOY_MATRIX_PATH, load_matrix
from atsp.qaoa.circuit import build_qaoa_circuit, join_params, split_params
from atsp.qaoa.optimizer import (
    LAYERWISE_INIT,
    RANDOM_INIT,
    _random_initial_point,
    depth_seed_sequences,
    expected_energy,
    interpolate_angles,
    optimize,
    optimize_layerwise,
)
from atsp.qaoa.qiskit_operator import build_cost_hamiltonian
from atsp.qaoa.real_experiment import diagonal_energies
from atsp.qaoa.solver import run_qaoa

REAL_LAMBDA = 36.764375


@pytest.fixture(scope="module")
def toy():
    return load_matrix(TOY_MATRIX_PATH)


@pytest.fixture(scope="module")
def toy_op(toy):
    return build_cost_hamiltonian(toy, 20)


# ---------------------------------------------------------------- interpolation


def test_interp_from_one_layer_repeats_the_angles():
    betas, gammas = interpolate_angles([0.3], [0.7])
    assert betas.tolist() == [0.3, 0.3]
    assert gammas.tolist() == [0.7, 0.7]


def test_interp_from_two_layers_keeps_ends_and_averages_the_middle():
    betas, gammas = interpolate_angles([0.2, 0.6], [1.0, 2.0])
    assert betas == pytest.approx([0.2, 0.4, 0.6])
    assert gammas == pytest.approx([1.0, 1.5, 2.0])


def test_interp_matches_the_formula_for_three_layers():
    angles = np.array([0.1, 0.5, 0.9])
    p = len(angles)
    padded = np.concatenate(([0.0], angles, [0.0]))
    expected = [
        (i - 1) / p * padded[i - 1] + (p - i + 1) / p * padded[i]
        for i in range(1, p + 2)
    ]
    betas, _ = interpolate_angles(angles, angles)
    assert betas == pytest.approx(expected)


@pytest.mark.parametrize(
    "betas, gammas", [([], []), ([0.1], [0.1, 0.2]), ([[0.1]], [[0.1]])]
)
def test_interp_rejects_bad_shapes(betas, gammas):
    with pytest.raises(ValueError):
        interpolate_angles(betas, gammas)


# ------------------------------------------------------------ layer bookkeeping


def test_zero_extra_layer_reproduces_the_shallower_energy(toy_op):
    """A depth-2 circuit whose second layer has beta = gamma = 0 is the depth-1 circuit.

    This pins down that layer k of the p = 2 circuit is the k-th beta and gamma, i.e. that
    join_params / split_params put transferred angles on the right layer.
    """
    one, _ = build_qaoa_circuit(toy_op, 1)
    two, _ = build_qaoa_circuit(toy_op, 2)
    shallow = expected_energy(one, join_params(one, [0.4], [1.1]), toy_op)
    padded = expected_energy(two, join_params(two, [0.4, 0.0], [1.1, 0.0]), toy_op)
    assert padded == pytest.approx(shallow, abs=1e-9)
    swapped = expected_energy(two, join_params(two, [0.0, 0.4], [0.0, 1.1]), toy_op)
    assert swapped == pytest.approx(
        shallow, abs=1e-9
    )  # an identity layer can go anywhere


# ---------------------------------------------------------- optimize_layerwise


def test_layerwise_starts_each_depth_from_interp_of_the_previous_best(toy_op):
    steps = optimize_layerwise(toy_op, 3, restarts=2, maxiter=12, seed=4)
    assert [step.reps for step in steps] == [1, 2, 3]
    for previous, step in pairwise(steps):
        assert step.circuit.num_parameters == 2 * step.reps
        expected_start = join_params(
            step.circuit,
            *interpolate_angles(
                *split_params(previous.circuit, previous.optimization.best_params)
            ),
        )
        first = step.optimization.runs[0]
        assert np.allclose(first.initial_params, expected_start)
        assert (
            len(step.optimization.runs) == 2
        )  # transferred start + one random restart


def test_deeper_restarts_are_separate_from_depth_one(toy_op):
    steps = optimize_layerwise(
        toy_op, 3, restarts=3, deeper_restarts=1, maxiter=10, seed=5
    )
    assert [len(step.optimization.runs) for step in steps] == [3, 1, 1]
    # the only deeper start is the transferred one
    for previous, step in pairwise(steps):
        expected = join_params(
            step.circuit,
            *interpolate_angles(
                *split_params(previous.circuit, previous.optimization.best_params)
            ),
        )
        assert np.allclose(step.optimization.runs[0].initial_params, expected)


def test_best_of_several_depth_one_starts_is_kept(toy_op):
    [step] = optimize_layerwise(toy_op, 1, restarts=3, maxiter=10, seed=5)
    energies = [run.energy for run in step.optimization.runs]
    assert step.optimization.best_energy == min(energies)


def test_layerwise_depth_one_equals_a_plain_optimize(toy_op):
    [step] = optimize_layerwise(toy_op, 1, restarts=2, maxiter=10, seed=9)
    circuit, _ = build_qaoa_circuit(toy_op, 1)
    plain = optimize(circuit, toy_op, restarts=2, maxiter=10, seed=9)
    assert np.array_equal(step.optimization.best_params, plain.best_params)


def test_layerwise_is_reproducible_with_seed(toy_op):
    first = optimize_layerwise(toy_op, 2, restarts=1, maxiter=10, seed=2)
    second = optimize_layerwise(toy_op, 2, restarts=1, maxiter=10, seed=2)
    for a, b in zip(first, second):
        assert a.optimization.energy_history == b.optimization.energy_history


def test_layerwise_rejects_zero_depth(toy_op):
    with pytest.raises(ValueError):
        optimize_layerwise(toy_op, 0)


# --------------------------------------------------------------------- run_qaoa


def test_run_qaoa_layerwise_reports_every_depth(toy):
    run = run_qaoa(
        toy,
        20,
        reps=2,
        restarts=1,
        shots=128,
        seed=0,
        maxiter=10,
        initialization=LAYERWISE_INIT,
    )
    report = run.report()
    assert report["initialization"] == LAYERWISE_INIT
    assert [step.reps for step in run.layers] == [1, 2]
    assert run.optimization is run.layers[-1].optimization
    assert report["chain_evaluations"] == sum(
        step.optimization.num_evaluations for step in run.layers
    )
    assert report["chain_evaluations"] > report["total_evaluations"]
    assert sum(run.counts.values()) == 128


def test_run_qaoa_random_is_unchanged(toy):
    run = run_qaoa(toy, 20, reps=1, restarts=1, shots=64, seed=0, maxiter=8)
    assert run.initialization == RANDOM_INIT and run.layers == []
    assert run.report()["chain_evaluations"] == run.report()["total_evaluations"]


def test_run_qaoa_rejects_bad_initialization(toy):
    with pytest.raises(ValueError, match="initialization"):
        run_qaoa(toy, 20, reps=1, restarts=1, shots=8, initialization="warm")
    with pytest.raises(ValueError, match="layerwise"):
        run_qaoa(
            toy,
            20,
            reps=2,
            restarts=1,
            shots=8,
            initialization=LAYERWISE_INIT,
            initial_betas=[0.1, 0.1],
            initial_gammas=[0.2, 0.2],
        )


# ------------------------------------------------------------- random streams


def test_depth_seed_sequences_are_reproducible_and_independent():
    first = [s.generate_state(4).tolist() for s in depth_seed_sequences(11, 3)]
    again = [s.generate_state(4).tolist() for s in depth_seed_sequences(11, 3)]
    assert first == again
    assert len({tuple(state) for state in first}) == 3  # one distinct stream per depth
    other = [s.generate_state(4).tolist() for s in depth_seed_sequences(12, 3)]
    assert all(a != b for a, b in zip(first, other, strict=True))
    # Depth 1 is the master seed's own stream, i.e. what default_rng(seed) draws.
    depth_one = np.random.default_rng(depth_seed_sequences(11, 3)[0])
    assert depth_one.random(5).tolist() == np.random.default_rng(11).random(5).tolist()
    with pytest.raises(ValueError):
        depth_seed_sequences(0, 0)


def random_starts(step):
    """Initial points of the random restarts of one depth (deeper depths: run 0 is INTERP)."""
    runs = step.optimization.runs
    return [run.initial_params for run in (runs if step.reps == 1 else runs[1:])]


def test_layerwise_depths_draw_from_their_own_streams(toy_op):
    steps = optimize_layerwise(toy_op, 3, restarts=3, maxiter=8, seed=11)
    for step, sequence in zip(steps, depth_seed_sequences(11, 3), strict=True):
        rng = np.random.default_rng(sequence)
        for start in random_starts(step):
            assert np.array_equal(start, _random_initial_point(step.circuit, rng))
    # No random value is reused anywhere: not across restarts, not across depths.
    values = [
        v for step in steps for start in random_starts(step) for v in start.tolist()
    ]
    assert len(values) == len(set(values)) == 3 * 2 + 2 * 4 + 2 * 6


def test_layerwise_different_seeds_give_different_starts(toy_op):
    a = optimize_layerwise(toy_op, 2, restarts=2, maxiter=6, seed=1)
    b = optimize_layerwise(toy_op, 2, restarts=2, maxiter=6, seed=2)
    for step_a, step_b in zip(a, b, strict=True):
        for start_a, start_b in zip(
            random_starts(step_a), random_starts(step_b), strict=True
        ):
            assert not np.allclose(start_a, start_b)


# ------------------------------------------------------ real 16-qubit smoke test


@pytest.fixture(scope="module")
def real():
    return load_matrix(PHNOM_PENH_MATRIX_PATH)


@pytest.fixture(scope="module")
def real_op(real):
    return build_cost_hamiltonian(real, REAL_LAMBDA)


@pytest.fixture
def no_dense_matrix(monkeypatch):
    """Fail if anything tries to build the 65,536 x 65,536 operator matrix."""

    def forbidden(*args, **kwargs):
        raise AssertionError("A dense 2^16 x 2^16 matrix was requested.")

    monkeypatch.setattr(SparsePauliOp, "to_matrix", forbidden)
    monkeypatch.setattr(SparsePauliOp, "to_operator", forbidden)


def test_real_layerwise_smoke(real_op, no_dense_matrix):
    """p = 1 -> 2 on 16 qubits with a tiny budget: structure and energies, not convergence."""
    steps = optimize_layerwise(
        real_op, 2, restarts=1, deeper_restarts=1, maxiter=6, seed=3
    )
    assert [step.reps for step in steps] == [1, 2]
    energies = diagonal_energies(real_op)  # 65,536 numbers, not a matrix
    for step in steps:
        circuit = step.circuit
        assert circuit.num_qubits == 16
        assert circuit.num_parameters == 2 * step.reps
        assert step.scale == pytest.approx(88.2045)
        bound = circuit.assign_parameters(step.optimization.best_params)
        assert bound.num_parameters == 0
        exact = Statevector(bound).probabilities() @ energies
        assert step.optimization.best_energy == pytest.approx(exact, rel=1e-9)
        assert energies.min() - 1e-9 <= step.optimization.best_energy <= energies.max()

    # The p = 2 start is INTERP of the p = 1 optimum: for p = 1 -> 2 each angle is repeated.
    one, two = steps
    start = join_params(
        two.circuit,
        *interpolate_angles(*split_params(one.circuit, one.optimization.best_params)),
    )
    first = two.optimization.runs[0]
    assert np.allclose(first.initial_params, start)
    betas, gammas = split_params(two.circuit, first.initial_params)
    (beta,), (gamma,) = split_params(one.circuit, one.optimization.best_params)
    assert betas.tolist() == [beta, beta] and gammas.tolist() == [gamma, gamma]
    assert first.initial_energy == pytest.approx(
        expected_energy(two.circuit, start, real_op), rel=1e-9
    )


def test_real_run_qaoa_layerwise(real, no_dense_matrix):
    run = run_qaoa(
        real,
        REAL_LAMBDA,
        reps=2,
        restarts=1,
        shots=256,
        seed=0,
        maxiter=6,
        initialization=LAYERWISE_INIT,
    )
    report = run.report()
    assert report["qubits"] == 16 and report["p"] == 2
    assert [step.reps for step in run.layers] == [1, 2]
    assert run.circuit is run.layers[-1].circuit
    assert report["chain_evaluations"] == sum(
        step.optimization.num_evaluations for step in run.layers
    )
    assert sum(run.counts.values()) == 256
    assert all(len(bitstring) == 16 for bitstring in run.counts)
    assert run.metrics["optimal_tour"] == (2, 4, 3, 1)
    assert run.metrics["optimal_cost"] == pytest.approx(44.085)
    for sample in run.decoded:
        assert (sample.cost is not None) == sample.valid
