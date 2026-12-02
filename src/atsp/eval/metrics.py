"""Metrics for comparing the solvers: optimality gap, valid-tour rate, random baseline,
Grover success probability, and circuit resources (qubits, depth, gates)."""


def optimality_gap(found_cost, optimal_cost):
    """Calculate how much worse a found route is than the optimal route."""

    if optimal_cost <= 0:
        raise ValueError("Optimal cost must be greater than zero.")

    if found_cost < optimal_cost:
        raise ValueError("Found cost cannot be lower than the optimal cost.")

    return ((found_cost - optimal_cost) / optimal_cost) * 100


def valid_tour_rate(valid_count, total_count):
    """Calculate the percentage of measured results that are valid tours."""

    if total_count <= 0:
        raise ValueError("Total count must be greater than zero.")

    if valid_count < 0 or valid_count > total_count:
        raise ValueError("Valid count must be between zero and total count.")

    return (valid_count / total_count) * 100


def random_baseline(route_costs):
    """Calculate the average cost of randomly selected routes."""

    if not route_costs:
        raise ValueError("Route costs cannot be empty.")

    return sum(route_costs) / len(route_costs)


def grover_success_probability(success_count, total_shots):
    """Calculate the probability of measuring a successful Grover result."""

    if total_shots <= 0:
        raise ValueError("Total shots must be greater than zero.")

    if success_count < 0 or success_count > total_shots:
        raise ValueError("Success count must be between zero and total shots.")

    return success_count / total_shots


def circuit_resources(circuit):
    """Return the qubit count, circuit depth, and gate count."""

    return {
        "qubits": circuit.num_qubits,
        "depth": circuit.depth(),
        "gates": circuit.size(),
    }
