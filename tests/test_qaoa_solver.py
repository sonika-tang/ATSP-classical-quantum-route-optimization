"""Tests for atsp.qaoa.circuit, .optimizer and .solver on the 9-qubit toy (kept small so they
run fast)."""

import copy

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Statevector

from atsp.core import TOY_MATRIX_PATH, load_matrix
from atsp.qaoa.circuit import (
    BASIS_GATES,
    build_qaoa_circuit,
    circuit_resources_with_gate_counts,
)
from atsp.qaoa.encoding import encode_tour
from atsp.qaoa.ising import qubo_to_ising
from atsp.qaoa.optimizer import expected_energy, optimize
from atsp.qaoa.qiskit_operator import build_cost_hamiltonian, ising_to_sparse_pauli_op
from atsp.qaoa.qubo_builder import build_qubo
from atsp.qaoa.solver import (
    compute_metrics,
    decode_counts,
    run_qaoa,
    sample_counts,
)

TOY_E0 = 141.5  # identity coefficient = mean of the diagonal
TOY_OPTIMUM = 10.0

# Qiskit display strings (qubit 0 = rightmost character) for some toy tours.
OPTIMAL = (
    "100010001"  # (1, 2, 3), cost 10 (a palindrome, so reversal cannot be seen here)
)
TOUR_231 = (
    "010001100"  # (2, 3, 1), cost 15; read WITHOUT reversing it would be (3, 1, 2)
)
TOUR_321 = "001010100"  # (3, 2, 1), cost 13
ALL_ZERO = "000000000"  # invalid: nothing selected
ALL_ONE = "111111111"  # invalid: everything selected


@pytest.fixture(scope="module")
def toy() -> np.ndarray:
    return load_matrix(TOY_MATRIX_PATH)


@pytest.fixture(scope="module")
def toy_op(toy) -> SparsePauliOp:
    return build_cost_hamiltonian(toy, penalty_weight=20)


@pytest.fixture(scope="module")
def toy_circuit(toy_op):
    return build_qaoa_circuit(toy_op, reps=1)


def displayed(tour) -> str:
    """Qiskit display string of a tour: reverse of the bits (qubit 0 rightmost)."""
    return "".join(str(bit) for bit in reversed(encode_tour(tour, 4)))


def test_display_constants_match_encoding():
    assert displayed((1, 2, 3)) == OPTIMAL
    assert displayed((2, 3, 1)) == TOUR_231
    assert displayed((3, 2, 1)) == TOUR_321


# --------------------------------------------------------- cost Hamiltonian


def test_build_cost_hamiltonian_matches_pipeline(toy, toy_op):
    expected = ising_to_sparse_pauli_op(qubo_to_ising(build_qubo(toy, 20)))
    assert toy_op == expected
    assert toy_op.num_qubits == 9
    assert len(toy_op) == 40


def test_build_cost_hamiltonian_default_is_toy_penalty(toy, toy_op):
    assert build_cost_hamiltonian(toy) == toy_op


# ------------------------------------------------------------------ circuit


@pytest.mark.parametrize("reps", [1, 2])
def test_circuit_shape_and_gates(toy_op, reps):
    circuit, _ = build_qaoa_circuit(toy_op, reps)
    assert circuit.num_qubits == 9
    assert circuit.num_parameters == 2 * reps
    assert set(circuit.count_ops()) <= set(BASIS_GATES)


def test_parameter_order_is_betas_then_gammas(toy_op):
    circuit, _ = build_qaoa_circuit(toy_op, reps=2)
    assert [p.name for p in circuit.parameters] == ["β[0]", "β[1]", "γ[0]", "γ[1]"]


def test_scale_is_largest_non_identity_coefficient(toy_circuit):
    _, scale = toy_circuit
    assert scale == 24.25  # |h| for qubits 6 and 7; the identity 141.5 is excluded


def test_build_circuit_does_not_modify_cost_op(toy_op):
    before = copy.deepcopy(toy_op)
    build_qaoa_circuit(toy_op, reps=1)
    assert toy_op == before


def test_build_circuit_rejects_bad_input(toy_op):
    with pytest.raises(ValueError):
        build_qaoa_circuit(toy_op, reps=0)
    with pytest.raises(ValueError):
        build_qaoa_circuit(SparsePauliOp.from_list([("II", 3.0)]), reps=1)


# ------------------------------------------------------------------- energy


def test_zero_angles_give_uniform_superposition_energy(toy_op, toy_circuit):
    # beta = gamma = 0 leaves |+>^9, whose energy is the mean of the diagonal = E0 (real units).
    circuit, _ = toy_circuit
    assert expected_energy(circuit, np.zeros(2), toy_op) == pytest.approx(TOY_E0)


def test_expected_energy_matches_statevector(toy_op, toy_circuit):
    circuit, _ = toy_circuit
    params = np.array([0.4, 1.3])
    state = Statevector(circuit.assign_parameters(params))
    assert expected_energy(circuit, params, toy_op) == pytest.approx(
        state.expectation_value(toy_op).real
    )


def test_expected_energy_rejects_wrong_parameter_count(toy_op, toy_circuit):
    circuit, _ = toy_circuit
    with pytest.raises(ValueError):
        expected_energy(circuit, np.zeros(3), toy_op)


# ----------------------------------------------------------------- optimize


def test_tiny_optimize_run(toy_op, toy_circuit):
    circuit, _ = toy_circuit
    result = optimize(circuit, toy_op, restarts=2, maxiter=15, seed=7)

    assert result.best_params.shape == (2,)
    assert len(result.energy_history) == len(result.runs) == 2
    assert result.num_evaluations == sum(len(h) for h in result.energy_history)
    assert all(0 < len(h) <= 15 for h in result.energy_history)

    assert result.best_energy == min(run.energy for run in result.runs)
    for history, run in zip(result.energy_history, result.runs):
        assert run.energy <= history[0]  # no worse than the random start
    assert TOY_OPTIMUM - 1e-9 <= result.best_energy  # cannot beat the ground state
    assert expected_energy(circuit, result.best_params, toy_op) == pytest.approx(
        result.best_energy
    )


def test_optimize_is_reproducible_with_seed(toy_op, toy_circuit):
    circuit, _ = toy_circuit
    first = optimize(circuit, toy_op, restarts=1, maxiter=10, seed=3)
    second = optimize(circuit, toy_op, restarts=1, maxiter=10, seed=3)
    assert np.array_equal(first.best_params, second.best_params)
    assert first.energy_history == second.energy_history


def test_optimize_rejects_zero_restarts(toy_op, toy_circuit):
    circuit, _ = toy_circuit
    with pytest.raises(ValueError):
        optimize(circuit, toy_op, restarts=0)


# ------------------------------------------------------------ decode_counts


def test_decode_reverses_qiskit_bitstring(toy):
    [s] = decode_counts({TOUR_231: 7}, toy)
    assert s.bits == (0, 0, 1, 1, 0, 0, 0, 1, 0)
    assert s.valid
    assert s.tour == (2, 3, 1)
    assert s.cost == 15
    assert s.count == 7


def test_invalid_strings_are_never_scored(toy):
    decoded = decode_counts({ALL_ZERO: 50, ALL_ONE: 20, OPTIMAL: 1}, toy)
    invalid = [s for s in decoded if not s.valid]
    assert {s.bitstring for s in invalid} == {ALL_ZERO, ALL_ONE}
    assert all(s.tour is None and s.cost is None for s in invalid)


def test_decode_sorted_by_count(toy):
    decoded = decode_counts({OPTIMAL: 1, ALL_ZERO: 9, TOUR_231: 5}, toy)
    assert [s.count for s in decoded] == [9, 5, 1]


@pytest.mark.parametrize("bitstring", ["10001000", "1000100012", "10001000x"])
def test_decode_rejects_malformed_strings(toy, bitstring):
    with pytest.raises(ValueError):
        decode_counts({bitstring: 1}, toy)


# ------------------------------------------------------------ compute_metrics


def test_metrics_on_hand_made_counts(toy):
    counts = {
        TOUR_231: 40,
        OPTIMAL: 30,
        ALL_ZERO: 15,
        TOUR_321: 10,
        ALL_ONE: 5,
    }  # 100 shots
    m = compute_metrics(decode_counts(counts, toy), toy)
    assert m["shots"] == 100
    assert m["valid_shots"] == 80
    assert m["valid_rate_percent"] == 80.0  # percent
    assert m["best_tour"] == (1, 2, 3)
    assert m["best_cost"] == 10
    assert m["optimal_tour"] == (1, 2, 3)
    assert m["optimal_cost"] == 10
    assert m["optimality_gap_percent"] == 0.0
    assert m["mean_valid_cost"] == pytest.approx(
        (40 * 15 + 30 * 10 + 10 * 13) / 80
    )  # 12.875
    assert m["valid_mean_cost_ratio"] == pytest.approx(12.875 / 10)
    assert m["optimal_frequency"] == 0.30
    assert m["optimum_rank"] == 2  # only TOUR_231 was sampled more often


def test_metrics_when_optimum_not_sampled(toy):
    m = compute_metrics(decode_counts({TOUR_231: 3, ALL_ZERO: 7}, toy), toy)
    assert m["valid_rate_percent"] == 30.0
    assert m["best_tour"] == (2, 3, 1)
    assert m["optimality_gap_percent"] == 50.0  # (15 - 10) / 10
    assert m["optimal_frequency"] == 0.0
    assert m["optimum_rank"] is None


def test_metrics_with_no_valid_samples(toy):
    m = compute_metrics(decode_counts({ALL_ZERO: 4, ALL_ONE: 6}, toy), toy)
    assert m["valid_rate_percent"] == 0.0
    for key in (
        "best_tour",
        "best_cost",
        "optimality_gap_percent",
        "valid_mean_cost_ratio",
        "mean_valid_cost",
    ):
        assert m[key] is None
    assert m["optimum_rank"] is None


def test_optimum_rank_ties_share_the_better_rank(toy):
    m = compute_metrics(decode_counts({TOUR_231: 5, OPTIMAL: 5, ALL_ZERO: 2}, toy), toy)
    assert m["optimum_rank"] == 1


# ------------------------------------------------------------------ sample


def test_sample_bit_order_round_trip(toy):
    # X on qubits 2, 4, 6 = x[B,3], x[C,2], x[D,1] = tour (3, 2, 1).
    circuit = QuantumCircuit(9)
    for q in (2, 4, 6):
        circuit.x(q)
    counts = sample_counts(circuit, np.zeros(0), shots=10, seed=0)
    assert counts == {TOUR_321: 10}
    [s] = decode_counts(counts, toy)
    assert (s.tour, s.cost) == ((3, 2, 1), 13)


def test_sample_shape_and_reproducibility(toy_circuit):
    circuit, _ = toy_circuit
    first = sample_counts(circuit, np.array([0.3, 0.8]), shots=200, seed=5)
    second = sample_counts(circuit, np.array([0.3, 0.8]), shots=200, seed=5)
    assert first == second
    assert sum(first.values()) == 200
    assert all(len(bitstring) == 9 for bitstring in first)
    assert circuit.num_clbits == 0  # the input circuit was not modified


# ------------------------------------------ circuit_resources_with_gate_counts


def test_circuit_resources_with_gate_counts(toy_circuit):
    circuit, _ = toy_circuit
    r = circuit_resources_with_gate_counts(circuit)
    assert r["qubits"] == 9
    assert r["depth"] == circuit.depth()
    assert set(r["gate_counts"]) <= set(BASIS_GATES)
    assert sum(r["gate_counts"].values()) == r["gates"]


# ---------------------------------------------------------------- end to end


def test_tiny_end_to_end_run(toy):
    run = run_qaoa(
        toy, penalty_weight=20, reps=1, restarts=1, shots=256, seed=0, maxiter=10
    )
    assert sum(run.counts.values()) == 256
    assert run.resources["qubits"] == 9
    assert run.metrics["shots"] == 256
    assert run.metrics["optimal_tour"] == (1, 2, 3)
    assert run.metrics["optimal_cost"] == 10
    assert 0 <= run.metrics["valid_rate_percent"] <= 100
    assert run.optimization.num_evaluations <= 10
    for s in run.decoded:
        assert (s.cost is not None) == s.valid
    if run.metrics["best_cost"] is not None:
        assert run.metrics["best_cost"] >= 10
