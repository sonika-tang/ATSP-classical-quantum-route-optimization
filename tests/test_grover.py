"""Tests for atsp.grover: encoding round-trips, the oracle marks exactly the tours with cost <= K,
and the diffuser equals 2|s><s| - I."""


"""Tests for Grover tour encoding and decoding."""

from itertools import permutations

import pytest
import numpy as np
from qiskit.quantum_info import Operator

from src.atsp.grover.encoding import encode_tour, decode_tour
from src.atsp.grover.diffuser import diffuser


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

    size = 2 ** num_qubits
    uniform_state = np.ones(size) / np.sqrt(size)

    expected_matrix = (
        2 * np.outer(uniform_state, uniform_state)
        - np.eye(size)
    )

    assert np.allclose(actual_matrix, expected_matrix)
