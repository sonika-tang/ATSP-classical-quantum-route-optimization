"""Tests for atsp.eval.metrics: each metric gives the hand-computed value on the toy matrix."""

import pytest
from qiskit import QuantumCircuit

from src.atsp.eval.metrics import (
    circuit_resources,
    grover_success_probability,
    optimality_gap,
    random_baseline,
    valid_tour_rate,
)


def test_optimality_gap():
    assert optimality_gap(15, 10) == 50.0


def test_optimality_gap_optimal_route():
    assert optimality_gap(10, 10) == 0.0


def test_optimality_gap_invalid_optimal_cost():
    with pytest.raises(ValueError):
        optimality_gap(15, 0)


def test_valid_tour_rate():
    assert valid_tour_rate(40, 50) == 80.0


def test_valid_tour_rate_no_valid_tours():
    assert valid_tour_rate(0, 50) == 0.0


def test_valid_tour_rate_invalid_total():
    with pytest.raises(ValueError):
        valid_tour_rate(5, 0)


def test_random_baseline():
    assert random_baseline([10, 15, 13]) == pytest.approx(12.6666667)


def test_random_baseline_empty_list():
    with pytest.raises(ValueError):
        random_baseline([])


def test_grover_success_probability():
    assert grover_success_probability(60, 100) == 0.6


def test_grover_success_probability_no_success():
    assert grover_success_probability(0, 100) == 0.0


def test_grover_success_probability_invalid_shots():
    with pytest.raises(ValueError):
        grover_success_probability(10, 0)


def test_circuit_resources():
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.cx(0, 1)

    result = circuit_resources(circuit)

    assert result == {
        "qubits": 2,
        "depth": 2,
        "gates": 2,
    }
