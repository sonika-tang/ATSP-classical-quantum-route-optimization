"""Tests for the real (Stage B) oracle, the valid-tour start state and the Grover run on real data."""

from itertools import permutations
from math import factorial

import numpy as np
import pytest
from qiskit.quantum_info import Statevector

from atsp.core import (
    PHNOM_PENH_MATRIX_PATH,
    TOY_MATRIX_PATH,
    all_tours,
    load_matrix,
    tour_cost,
)
from atsp.grover.draw import circuits
from atsp.grover.encoding import encode_tour
from atsp.grover.oracle import (
    cost_bits,
    good_tours,
    lookup_oracle,
    threshold_oracle,
    to_units,
)
from atsp.grover.solver import (
    marked_bitstrings,
    run_circuit,
    success_by_calls,
    success_probability,
    theory_success,
    threshold,
    threshold_search,
)
from atsp.grover.start_state import stop_bits, tour_diffuser, tour_state

TOY = load_matrix(TOY_MATRIX_PATH)
REAL = load_matrix(PHNOM_PENH_MATRIX_PATH)
REAL_4 = REAL[
    :4, :4
]  # the first four real places: the same circuit, faster to simulate


def random_matrix(n, seed):
    """Random whole distances 1..9, different in each direction."""
    matrix = np.random.default_rng([n, seed]).integers(1, 10, size=(n, n)).astype(float)
    np.fill_diagonal(matrix, 0)
    return matrix


def tour_label(tour, n):
    """Bitstring of a tour with stop_bits(n) bits per stop (encode_tour only has 2)."""
    return "".join(format(city - 1, f"0{stop_bits(n)}b") for city in tour)


# ------------------------------------------------------- the oracle marks exactly the good tours


@pytest.mark.parametrize("rank", [1, 4])
def test_real_data_at_1_m_marks_exactly_the_brute_force_tours(rank):
    K = threshold(REAL, rank)  # K is exactly the distance of a tour
    marked = marked_bitstrings(threshold_oracle(REAL, K), 8)
    assert marked == {encode_tour(tour, 5) for tour in good_tours(REAL, K)}
    assert len(marked) == rank  # out of all 256 bitstrings


def test_every_threshold_on_the_first_four_real_places():
    for rank in range(1, 7):
        K = threshold(REAL_4, rank)
        for limit, count in (
            (K, rank),
            (K - 0.001, rank - 1),
        ):  # 1 m below K: that tour is not good
            marked = marked_bitstrings(threshold_oracle(REAL_4, limit), 6)
            assert marked == {
                encode_tour(tour, 4) for tour in good_tours(REAL_4, limit)
            }
            assert len(marked) == count


@pytest.mark.parametrize("K", [9, 10, 13, 15, 16])
def test_stage_b_flips_the_same_tours_as_stage_a_without_being_told(K):
    told = marked_bitstrings(lookup_oracle(good_tours(TOY, K), 4), 6)
    assert marked_bitstrings(threshold_oracle(TOY, K, scale=1), 6) == told


@pytest.mark.parametrize("n, seed", [(4, 0), (4, 1), (5, 0), (5, 1), (6, 0)])
def test_random_data_marks_exactly_the_good_tours(n, seed):
    matrix = random_matrix(n, seed)
    costs = sorted(tour_cost(tour, matrix) for tour in all_tours(n))
    for K in (costs[0] - 1, costs[0], costs[len(costs) // 3]):
        good = {tour_label(t, n) for t in all_tours(n) if tour_cost(t, matrix) <= K}
        assert (
            marked_bitstrings(
                threshold_oracle(matrix, K, scale=1), stop_bits(n) * (n - 1)
            )
            == good
        )


def test_the_oracle_is_built_without_brute_force(monkeypatch):
    monkeypatch.setattr(
        "atsp.grover.oracle.solve_brute_force", None
    )  # calling it would fail
    threshold_oracle(REAL, 44.085)


def test_distances_and_threshold_are_exact_in_metres():
    units, K = to_units(REAL, 44.085, 1000)
    assert (units / 1000 == REAL).all() and K == 44085
    assert (
        to_units(REAL, 44.0849, 1000)[1] == 44084
    )  # rounded down: 44.085 km is not <= 44.0849 km
    with pytest.raises(ValueError):
        to_units(REAL, 44.085, 10)  # 100 m steps would round the distances


@pytest.mark.parametrize(
    "matrix, scale", [(REAL, 1000), (TOY, 1), (random_matrix(6, 1), 1)]
)
def test_cost_register_cannot_overflow(matrix, scale):
    costs = [tour_cost(tour, matrix) for tour in all_tours(len(matrix))]
    for K in np.linspace(0, 1.2 * max(costs), 25):
        units, K_units = to_units(matrix, K, scale)
        half = 2 ** (cost_bits(units, K_units) - 1)
        assert all(
            -half <= round(cost * scale) - (K_units + 1) < half for cost in costs
        )


# ------------------------------------------------------- start state and diffuser


@pytest.mark.parametrize("n", [4, 5, 6])
def test_start_state_is_all_valid_tours_equally(n):
    circuit = tour_state(n)
    expected = np.zeros(2**circuit.num_qubits)  # helper qubits (the highest bits) are 0
    for tour in permutations(range(1, n)):
        expected[int(tour_label(tour, n), 2)] = 1 / np.sqrt(factorial(n - 1))
    assert np.allclose(Statevector(circuit).data, expected)


@pytest.mark.parametrize("n", [4, 5])
def test_diffuser_is_2ss_minus_identity(n):
    s = Statevector(tour_state(n)).data
    route = 2 ** (2 * (n - 1))
    rng = np.random.default_rng(n)
    state = np.zeros(len(s), dtype=complex)
    state[:route] = rng.normal(size=route) + 1j * rng.normal(
        size=route
    )  # any state, helper = 0
    state /= np.linalg.norm(state)
    assert np.allclose(
        Statevector(state).evolve(tour_diffuser(n)).data, 2 * s * (s @ state) - state
    )


# ------------------------------------------------------- the whole search


def test_threshold_comes_from_brute_force():
    assert threshold(REAL) == pytest.approx(44.085)
    assert threshold(REAL, 4) == pytest.approx(44.994)


def test_real_circuit_follows_the_theory():
    for calls, success in enumerate(success_by_calls(REAL_4, threshold(REAL_4), 3)):
        assert success == pytest.approx(theory_success(1, 6, calls))


@pytest.mark.parametrize("valid_only, calls", [(True, 1), (False, 6)])
def test_search_on_the_first_four_real_places(valid_only, calls):
    K = threshold(REAL_4)
    circuit, oracle_calls = threshold_search(REAL_4, K, valid_only)
    assert oracle_calls == calls
    counts = run_circuit(circuit, shots=1000, seed=1)
    assert (
        success_probability(counts, good_tours(REAL_4, K), 4) > 0.88
    )  # theory: 0.907 and 0.997


def test_search_without_a_good_tour_is_rejected():
    with pytest.raises(ValueError):
        threshold_search(REAL_4, 10)


def test_real_circuits_can_be_drawn():
    for circuit in circuits().values():
        assert str(circuit.draw("text", fold=250))
