"""Metrics for comparing the solvers: optimality gap, valid-tour rate, random baseline,
Grover success probability, and circuit resources (qubits, depth, gates)."""

from collections.abc import Sequence

from qiskit import QuantumCircuit


def optimality_gap(found_cost: float, optimal_cost: float) -> float:
    """How much longer the found route is than the optimal one, in percent."""
    if optimal_cost <= 0:
        raise ValueError("Optimal cost must be greater than zero.")
    if found_cost < optimal_cost:
        raise ValueError("Found cost cannot be lower than the optimal cost.")
    return ((found_cost - optimal_cost) / optimal_cost) * 100


def valid_tour_rate(valid_count: int, total_count: int) -> float:
    """Share of the measured results that are valid tours, in percent."""
    if total_count <= 0:
        raise ValueError("Total count must be greater than zero.")
    if valid_count < 0 or valid_count > total_count:
        raise ValueError("Valid count must be between zero and total count.")
    return (valid_count / total_count) * 100


def random_baseline(route_costs: Sequence[float]) -> float:
    """Expected cost of a route picked uniformly at random: the mean of all route costs."""
    if not route_costs:
        raise ValueError("Route costs cannot be empty.")
    return sum(route_costs) / len(route_costs)


def grover_success_probability(success_count: int, total_shots: int) -> float:
    """Share of the shots that measured a good (marked) state, between 0 and 1."""
    if total_shots <= 0:
        raise ValueError("Total shots must be greater than zero.")
    if success_count < 0 or success_count > total_shots:
        raise ValueError("Success count must be between zero and total shots.")
    return success_count / total_shots


def circuit_resources(circuit: QuantumCircuit) -> dict[str, int]:
    """Qubit count, depth and gate count of a circuit."""
    return {
        "qubits": circuit.num_qubits,
        "depth": circuit.depth(),
        "gates": circuit.size(),
    }
