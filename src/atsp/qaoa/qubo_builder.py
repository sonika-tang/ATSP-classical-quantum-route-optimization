"""Build the ATSP QUBO (tour distance + penalty terms that enforce a valid tour) and evaluate
its energy classically.

    Q(x) = C(x) + lambda * P_position(x) + lambda * P_city(x)

- C(x):          route cost, objective.route_cost_qubo
- P_position(x): every position holds one city, constraints.position_penalty_qubo
- P_city(x):     every city appears once, constraints.city_penalty_qubo

This module builds the classical QUBO only. ising.qubo_to_ising and
qiskit_operator.ising_to_sparse_pauli_op turn it into the QAOA cost Hamiltonian
(qiskit_operator.build_cost_hamiltonian chains all three).

Why lambda = 20 is safe for the toy matrix: all distances are >= 0, so C(x) >= 0 for every
x. An invalid x breaks at least one one-hot equality, and the penalties are sums of squared
integers, so P_position + P_city >= 1 and Q(x) >= 20. Every valid tour has Q = C <= 16 < 20
(the most expensive toy tour costs 16), so no invalid assignment can beat any valid one, and
the global minimum of Q is the brute-force optimum (cost 10).

Other sizes have no default: pass lambda explicitly. penalty.analyze_penalty computes a
sufficient bound and a provisional candidate from the matrix.

Input: build_qubo first checks the matrix with validation.validate_distance_matrix (any size;
finite, non-negative, zero diagonal, nothing missing), so nothing is built from a matrix the
penalty argument above does not cover. The matrix is never symmetrized.
"""

import math
from collections.abc import Sequence

import numpy as np

from atsp.qaoa.constraints import city_penalty_qubo, position_penalty_qubo
from atsp.qaoa.encoding import TOY_NUM_CITIES, validate_bits
from atsp.qaoa.objective import route_cost_qubo
from atsp.qaoa.qubo import QUBO
from atsp.qaoa.validation import validate_distance_matrix

TOY_PENALTY_WEIGHT = 20


def build_qubo(matrix: np.ndarray, penalty_weight: float | None = None) -> QUBO:
    """Assemble Q(x) = C(x) + lambda * (P_position(x) + P_city(x)).

    Args:
        matrix: Directed distance matrix (4 x 4 toy -> 9 variables, 5 x 5 real -> 16).
        penalty_weight: lambda > 0. If omitted, a 4-location matrix uses TOY_PENALTY_WEIGHT
            (20, safe for the toy matrix, see module docstring); other sizes must pass it.

    Returns:
        A QUBO with constant c, linear {i: a_i} and quadratic {(i, j): b_ij, i < j}.

    Raises:
        ValueError: If the matrix fails validation.validate_distance_matrix, if
            penalty_weight is not a finite positive number, or if it is omitted for a matrix
            that does not have 4 locations.
    """
    matrix = validate_distance_matrix(matrix, num_locations=None)
    n = matrix.shape[0]
    if penalty_weight is None:
        if n != TOY_NUM_CITIES:
            raise ValueError(
                f"penalty_weight must be given explicitly for n = {n} locations; the "
                f"default {TOY_PENALTY_WEIGHT} is only justified for the toy matrix."
            )
        penalty_weight = TOY_PENALTY_WEIGHT
    if not (math.isfinite(penalty_weight) and penalty_weight > 0):
        raise ValueError(
            f"Penalty weight must be positive and finite, got {penalty_weight}."
        )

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
