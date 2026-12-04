"""Tests for atsp.eval.experiments, on the first four real places so they stay fast."""

import numpy as np
import pytest

from atsp.core import PHNOM_PENH_MATRIX_PATH, load_matrix
from atsp.eval.experiments import (
    MPS,
    SIMULATORS,
    largest_bond_dimension,
    real_problem,
    route_chances,
    sample,
    tours_by_distance,
)
from atsp.grover.encoding import encode_tour
from atsp.grover.solver import success_by_calls, theory_success, threshold

REAL_4 = load_matrix(PHNOM_PENH_MATRIX_PATH)[:4, :4]


@pytest.mark.parametrize(
    "simulator", SIMULATORS[:2]
)  # the two Aer simulators (the Qiskit ones are slow)
def test_aer_simulators_find_the_shortest_tour(simulator):
    _, _, circuit = real_problem(4)
    counts = sample(simulator, circuit, 2000)
    shortest = encode_tour(tours_by_distance(4)[0], 4)
    assert counts.get(shortest, 0) / 2000 == pytest.approx(
        theory_success(1, 6, 1), abs=0.03
    )


def test_matrix_product_state_is_exact_and_small():
    _, _, circuit = real_problem(4)
    assert np.allclose(
        route_chances(circuit, MPS), route_chances(circuit, "statevector")
    )
    assert (
        largest_bond_dimension(circuit) <= 6
    )  # never more than the 3! = 6 valid tours


def test_fastest_simulator_gives_the_same_success_curve():
    K = threshold(REAL_4)
    for valid_only in (True, False):
        fastest = success_by_calls(
            REAL_4, K, 3, valid_only
        )  # MPS for valid tours, else statevector
        assert fastest == pytest.approx(
            success_by_calls(REAL_4, K, 3, valid_only, method="statevector")
        )


def test_coarser_distances_need_fewer_qubits_and_find_the_same_tour():
    _, _, metres = real_problem(4, decimals=3)
    _, _, hundred_metres = real_problem(4, decimals=1)
    assert hundred_metres.num_qubits < metres.num_qubits
    assert route_chances(hundred_metres).argmax() == int(
        encode_tour(tours_by_distance(4)[0], 4), 2
    )


def test_search_over_all_bitstrings_follows_the_theory():
    successes = success_by_calls(REAL_4, threshold(REAL_4), 7, valid_only=False)
    assert successes == pytest.approx(
        [theory_success(1, 64, calls) for calls in range(8)]
    )
