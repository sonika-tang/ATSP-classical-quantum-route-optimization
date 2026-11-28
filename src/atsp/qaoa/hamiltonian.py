"""Build the ATSP QUBO (tour distance + penalty terms that enforce a valid tour) and evaluate
its energy classically.

    Q(x) = C(x) + lambda * P_position(x) + lambda * P_city(x)

- C(x):          route cost, objective.route_cost_qubo
- P_position(x): every position holds one city, constraints.position_penalty_qubo
- P_city(x):     every city appears once, constraints.city_penalty_qubo

Milestone 1 (this file): the classical QUBO only. The QUBO -> Ising (Pauli Z / ZZ) conversion
that turns Q(x) into the QAOA cost Hamiltonian is a later milestone.

Why lambda = 20 is safe for the toy matrix: all distances are >= 0, so C(x) >= 0 for every
x. An invalid x breaks at least one one-hot equality, and the penalties are sums of squared
integers, so P_position + P_city >= 1 and Q(x) >= 20. Every valid tour has Q = C <= 16 < 20
(the most expensive toy tour costs 16), so no invalid assignment can beat any valid one, and
the global minimum of Q is the brute-force optimum (cost 10).
"""

from collections.abc import Sequence

import numpy as np

from atsp.core import check_matrix
from atsp.qaoa.constraints import city_penalty_qubo, position_penalty_qubo
from atsp.qaoa.encoding import validate_bits
from atsp.qaoa.objective import route_cost_qubo
from atsp.qaoa.qubo import QUBO

TOY_PENALTY_WEIGHT = 20


def build_qubo(matrix: np.ndarray, penalty_weight: float = TOY_PENALTY_WEIGHT) -> QUBO:
    """Assemble Q(x) = C(x) + lambda * (P_position(x) + P_city(x)).

    Args:
        matrix: Directed distance matrix (4 x 4 toy -> 9 variables).
        penalty_weight: lambda > 0. 20 is safe for the toy matrix (see module docstring).

    Returns:
        A QUBO with constant c, linear {i: a_i} and quadratic {(i, j): b_ij, i < j}.
    """
    matrix = np.asarray(matrix, dtype=float)
    check_matrix(matrix)
    if penalty_weight <= 0:
        raise ValueError(f"Penalty weight must be positive, got {penalty_weight}.")
    n = matrix.shape[0]

    cost = route_cost_qubo(matrix)
    qubo = QUBO(cost.num_variables, penalty_weight=float(penalty_weight))
    qubo.add_qubo(cost)
    qubo.add_qubo(position_penalty_qubo(n), weight=penalty_weight)
    qubo.add_qubo(city_penalty_qubo(n), weight=penalty_weight)
    return qubo


def calculate_qubo_energy(bits: Sequence[int], qubo: QUBO) -> float:
    """Q(x) = c + sum_i a_i x_i + sum_{i<j} b_ij x_i x_j, in plain Python.

    Raises:
        TypeError / ValueError: If bits is not exactly qubo.num_variables binary integers.
    """
    x = validate_bits(bits, qubo.num_variables)
    energy = qubo.constant
    energy += sum(a * x[i] for i, a in qubo.linear.items())
    energy += sum(b * x[i] * x[j] for (i, j), b in qubo.quadratic.items())
    return float(energy)
