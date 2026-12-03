"""atsp.qaoa.exact_distribution: exact tour probabilities and the S-shot formulas.

The circuit tests use the 4-location toy problem (9 qubits); the formula tests use handcrafted
distributions whose answers are worked out by hand in the comments."""

import numpy as np
import pytest
from qiskit.quantum_info import Statevector

from atsp.core import TOY_MATRIX_PATH, all_tours, load_matrix, tour_cost
from atsp.qaoa import exact_distribution as ed
from atsp.qaoa.circuit import build_qaoa_circuit
from atsp.qaoa.encoding import decode_assignment, is_valid_assignment
from atsp.qaoa.qiskit_operator import bitstring_to_bits, build_cost_hamiltonian

TOY_COSTS = sorted([10, 13, 15, 16, 16, 16])  # data/README.md


@pytest.fixture(scope="module")
def toy():
    return load_matrix(TOY_MATRIX_PATH)


@pytest.fixture(scope="module")
def toy_circuit(toy):
    circuit, _ = build_qaoa_circuit(build_cost_hamiltonian(toy, 20), 1)
    return circuit


def handcrafted(toy, mass: dict[float, float]) -> ed.ExactDistribution:
    """Put probability mass[c] on the FIRST tour of cost c (others 0)."""
    tours, costs, _ = ed.tour_table(toy)
    probabilities = np.zeros(len(tours))
    for cost, p in mass.items():
        probabilities[np.flatnonzero(costs == cost)[0]] = p
    return ed.ExactDistribution(tours, costs, probabilities, 9)


# ------------------------------------------------------------- tour table


def test_tour_table_matches_the_toy_costs(toy):
    tours, costs, indices = ed.tour_table(toy)
    assert list(tours) == all_tours(4)
    assert sorted(costs.tolist()) == TOY_COSTS
    assert len(set(indices.tolist())) == 6
    assert all(0 <= i < 2**9 for i in indices)


# ------------------------------------------------------ circuit -> exact


def test_exact_distribution_matches_an_independent_statevector_sum(toy, toy_circuit):
    """Recompute P(valid), P(optimal) and E[d | valid] from Qiskit's own bitstring labels."""
    params = np.array([0.37, -0.81])
    exact = ed.exact_distribution(toy_circuit, params, toy)
    state = Statevector(toy_circuit.assign_parameters(params))
    optimum = min(tour_cost(t, toy) for t in all_tours(4))
    p_valid = p_optimal = weighted = 0.0
    for bitstring, p in state.probabilities_dict().items():
        bits = bitstring_to_bits(bitstring)
        if not is_valid_assignment(bits, 4):
            continue
        cost = tour_cost(decode_assignment(bits, 4), toy)
        p_valid += p
        weighted += p * cost
        p_optimal += p if np.isclose(cost, optimum) else 0.0
    assert 0 < exact.p_valid < 1
    assert exact.p_valid == pytest.approx(p_valid, abs=1e-12)
    assert exact.p_optimal == pytest.approx(p_optimal, abs=1e-12)
    assert exact.conditional_mean_distance == pytest.approx(weighted / p_valid)


def test_zero_angles_give_the_uniform_baseline(toy, toy_circuit):
    """beta = gamma = 0 leaves |+>^n: every bitstring has probability 2^-9."""
    exact = ed.exact_distribution(toy_circuit, np.zeros(2), toy)
    uniform = ed.uniform_distribution(toy)
    np.testing.assert_allclose(exact.probabilities, uniform.probabilities, atol=1e-12)
    assert uniform.p_valid == pytest.approx(6 / 512)
    assert uniform.p_optimal == pytest.approx(1 / 512)
    assert exact.valid_enrichment == pytest.approx(1.0)
    assert exact.optimal_enrichment == pytest.approx(1.0)


def test_wrong_parameter_count_is_rejected(toy, toy_circuit):
    with pytest.raises(ValueError):
        ed.exact_distribution(toy_circuit, np.zeros(3), toy)


def test_from_probabilities_checks_the_length(toy):
    with pytest.raises(ValueError):
        ed.from_probabilities(np.ones(10) / 10, toy)


# ------------------------------------------------------------- formulas


def test_one_shot_numbers(toy):
    dist = handcrafted(toy, {10: 0.1, 13: 0.2})
    assert dist.optimal_cost == 10
    assert dist.num_optimal_tours == 1
    assert dist.p_valid == pytest.approx(0.3)
    assert dist.p_optimal == pytest.approx(0.1)
    # E[d | valid] = (10 * 0.1 + 13 * 0.2) / 0.3 = 12
    assert dist.conditional_mean_distance == pytest.approx(12.0)
    assert dist.conditional_distance_ratio == pytest.approx(1.2)
    assert dist.optimal_enrichment == pytest.approx(0.1 * 512)


def test_s_shot_probabilities(toy):
    dist = handcrafted(toy, {10: 0.1, 13: 0.2})
    assert dist.p_any_valid(1) == pytest.approx(0.3)
    assert dist.p_any_valid(2) == pytest.approx(1 - 0.7**2)
    assert dist.p_optimum_found(3) == pytest.approx(1 - 0.9**3)
    assert dist.p_any_valid(0) == 0.0


def test_s_shot_probability_is_accurate_for_tiny_p(toy):
    dist = handcrafted(toy, {10: 1e-12})
    # 1 - (1 - 1e-12)^8192 ~ 8192e-12; naive 1 - (1-p)**S loses most digits
    assert dist.p_optimum_found(8192) == pytest.approx(8192e-12, rel=1e-6)


def test_expected_best_of_s(toy):
    dist = handcrafted(toy, {10: 0.1, 13: 0.2})
    # S = 1: the best of one valid shot is just E[d | valid]
    assert dist.expected_best_distance(1) == pytest.approx(12.0)
    # S = 2: P(best = 10) = 1 - 0.9^2 = 0.19; P(best = 13) = 0.9^2 - 0.7^2 = 0.32;
    # P(any valid) = 1 - 0.7^2 = 0.51 -> (10 * 0.19 + 13 * 0.32) / 0.51
    assert dist.expected_best_distance(2) == pytest.approx((1.9 + 4.16) / 0.51)
    assert dist.expected_best_gap_percent(2) == pytest.approx(
        ((1.9 + 4.16) / 0.51 - 10) * 10
    )
    # many shots: the optimum is found almost surely
    assert dist.expected_best_gap_percent(10_000) == pytest.approx(0.0, abs=1e-9)


def test_ties_all_count_as_optimal(toy):
    tours, costs, _ = ed.tour_table(toy)
    # the three tours of cost 16 become 10: four tours now share the optimum 10
    dist = ed.ExactDistribution(
        tours, np.where(costs == 16, 10.0, costs), np.full(6, 1 / 6), 9
    )
    assert dist.num_optimal_tours == 4
    assert dist.p_optimal == pytest.approx(4 / 6)
    assert dist.uniform_p_optimal == pytest.approx(4 / 512)


def test_no_valid_probability(toy):
    dist = handcrafted(toy, {})
    assert dist.p_valid == 0.0 and dist.p_optimal == 0.0
    assert dist.conditional_mean_distance is None
    assert dist.conditional_distance_ratio is None
    assert dist.p_any_valid(8192) == 0.0
    assert dist.expected_best_distance(8192) is None
    assert dist.expected_best_gap_percent(8192) is None
    assert dist.optimal_enrichment == 0.0


def test_summary_is_json_ready(toy):
    import json

    dist = handcrafted(toy, {10: 0.1, 13: 0.2})
    summary = dist.summary((1, 1024))
    json.dumps(summary)
    assert set(summary["per_shot_budget"]) == {"1", "1024"}
    assert len(summary["tour_probabilities"]) == 6
    assert summary["per_shot_budget"]["1"]["p_any_valid"] == pytest.approx(0.3)


def test_negative_probabilities_are_rejected(toy):
    tours, costs, _ = ed.tour_table(toy)
    with pytest.raises(ValueError):
        ed.ExactDistribution(tours, costs, np.array([-0.1, 0, 0, 0, 0, 0]), 9)
