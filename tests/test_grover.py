"""Tests for atsp.grover: encoding round-trips, the oracle marks exactly the tours with cost <= K,
and the diffuser equals 2|s><s| - I."""

"""Tests for Grover tour encoding and decoding."""

from itertools import permutations

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector

from atsp.core import PHNOM_PENH_MATRIX_PATH, TOY_MATRIX_PATH, load_matrix
from atsp.grover.diffuser import diffuser
from atsp.grover.encoding import decode_tour, encode_tour
from atsp.grover.oracle import good_tours, lookup_oracle
from atsp.grover.solver import (
    found_tours,
    grover_circuit,
    optimal_iterations,
    route_table,
    route_text,
    run_circuit,
    success_probability,
)

TOY = load_matrix(TOY_MATRIX_PATH)


def test_encode_valid_toy_tour():
    assert encode_tour((1, 2, 3), 4) == "000110"


def test_decode_valid_toy_tour():
    assert decode_tour("000110", 4) == (1, 2, 3)


def test_encode_valid_real_tour():
    assert encode_tour((1, 2, 3, 4), 5) == "00011011"


def test_decode_valid_real_tour():
    assert decode_tour("00011011", 5) == (1, 2, 3, 4)


def test_decode_rejects_invalid_city():
    with pytest.raises(ValueError):
        decode_tour("001110", 4)


def test_encode_rejects_repeated_city():
    with pytest.raises(ValueError):
        encode_tour((1, 2, 2), 4)


def test_decode_rejects_repeated_city():
    with pytest.raises(ValueError):
        decode_tour("000100", 4)


def test_encode_decode_round_trip():
    tour = (3, 1, 2)
    assert decode_tour(encode_tour(tour, 4), 4) == tour


def test_all_toy_routes_round_trip():
    for route in permutations((1, 2, 3)):
        encoded = encode_tour(route, 4)
        decoded = decode_tour(encoded, 4)

        assert decoded == route


def test_all_five_city_tours_round_trip():
    for route in permutations((1, 2, 3, 4)):
        assert decode_tour(encode_tour(route, 5), 5) == route


def test_encoding_refuses_more_than_five_cities():
    """Two bits per position hold cities 1..4 only; a sixth city used to give a string of the
    wrong length instead of an error."""
    with pytest.raises(ValueError, match="at most 5"):
        encode_tour((1, 2, 3, 4, 5), 6)
    with pytest.raises(ValueError, match="at most 5"):
        decode_tour("0" * 10, 6)


def test_diffuser_toy_qubits():
    circuit = diffuser(6)

    assert circuit.num_qubits == 6


def test_diffuser_real_qubits():
    circuit = diffuser(8)

    assert circuit.num_qubits == 8


def test_diffuser_matrix():
    num_qubits = 3
    circuit = diffuser(num_qubits)

    actual_matrix = Operator(circuit).data

    size = 2**num_qubits
    uniform_state = np.ones(size) / np.sqrt(size)

    expected_matrix = 2 * np.outer(uniform_state, uniform_state) - np.eye(size)

    assert np.allclose(actual_matrix, expected_matrix)


def marked_labels(oracle, num_qubits):
    """Bitstrings whose amplitude is negative after H on all qubits and then the oracle."""
    circuit = QuantumCircuit(num_qubits)
    circuit.h(range(num_qubits))
    circuit.compose(oracle, inplace=True)
    amplitudes = Statevector(circuit).data
    return {
        format(i, f"0{num_qubits}b") for i, a in enumerate(amplitudes) if a.real < 0
    }


def test_good_tours_toy():
    assert good_tours(TOY, 13) == [(1, 2, 3), (3, 2, 1)]


@pytest.mark.parametrize(
    "K, expected", [(10, 1), (13, 2), (15, 3)]
)  # data/README.md thresholds
def test_lookup_oracle_marks_exactly_the_good_toy_tours(K, expected):
    good = good_tours(TOY, K)
    assert len(good) == expected
    assert marked_labels(lookup_oracle(good, 4), 6) == {encode_tour(t, 4) for t in good}


def test_lookup_oracle_real_data_marks_only_the_optimum():
    good = good_tours(load_matrix(PHNOM_PENH_MATRIX_PATH), 44.085)
    assert good == [(2, 4, 3, 1)]  # results/brute_force_real.csv rank 1: 0-2-4-3-1-0
    assert marked_labels(lookup_oracle(good, 5), 8) == {encode_tour((2, 4, 3, 1), 5)}


def test_optimal_iterations():
    assert optimal_iterations(2, 64) == 4  # toy, K = 13, all bitstrings
    assert optimal_iterations(1, 64) == 6  # toy, K = 10
    assert optimal_iterations(1, 256) == 12  # real, one good tour, all bitstrings
    assert optimal_iterations(1, 24) == 3  # real, one good tour, valid tours only


def test_grover_finds_a_good_toy_tour():
    good = good_tours(TOY, 13)
    counts = run_circuit(
        grover_circuit(lookup_oracle(good, 4), 6, 4), shots=2000, seed=1
    )
    assert success_probability(counts, good, 4) > 0.95
    assert next(iter(found_tours(counts, 4))) in good


def test_original_route_helpers_still_work():
    """route_text and route_table(matrix, K, marked, counts) stay usable."""
    assert route_text((1, 2, 3)) == "0-1-2-3-0"
    counts = {encode_tour((1, 2, 3), 4): 7}
    table = route_table(TOY, 13, set(), counts)
    assert table["route"].iloc[0] == "0-1-2-3-0" and table["shots"].sum() == 7
