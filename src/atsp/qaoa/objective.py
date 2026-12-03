"""Route-cost objective C(x) of the position-based ATSP encoding (see encoding.py).

With m = n - 1 visiting positions (zero-based t = 0 .. m-1 in code):

    C(x) =   sum_i            d[0][i] * x[i, 0]                  (start city -> first city)
           + sum_{t<m-1} sum_{i,j} d[i][j] * x[i, t] * x[j, t+1]   (consecutive positions)
           + sum_i            d[i][0] * x[i, m-1]                (last city -> start city)

with i, j over the non-start cities 1 .. n-1. Direction is preserved: the term for
"i at position t, j at position t+1" uses d[i][j] (from i to j), never d[j][i].

For a valid one-hot assignment exactly one x[i, t] is 1 per position, so every sum picks
exactly one edge and C(x) equals core.tour_cost(decoded tour). For an invalid assignment
C(x) is still a well-defined polynomial value (it may count zero or several edges); the
penalty terms in constraints.py are what make such assignments expensive.
"""

from collections.abc import Sequence

import numpy as np

from atsp.core import START
from atsp.qaoa.encoding import assignment_grid, num_variables, variable_index
from atsp.qaoa.qubo import QUBO
from atsp.qaoa.validation import validate_distance_matrix


def _as_matrix(matrix: np.ndarray) -> np.ndarray:
    """validation.validate_distance_matrix for any size (toy and real matrices)."""
    return validate_distance_matrix(matrix, num_locations=None)


def calculate_route_cost(assignment: Sequence[int], matrix: np.ndarray) -> float:
    """Evaluate C(x) directly from the formula above (no decoding, no QUBO).

    Args:
        assignment: (n-1)^2 binary values in city-major order (9 for the toy).
        matrix: Directed distance matrix, d[i][j] = distance from i to j.

    Returns:
        C(x) as a float. Equals core.tour_cost(decode_assignment(x), matrix) for valid x.
    """
    matrix = _as_matrix(matrix)
    n = matrix.shape[0]
    x = assignment_grid(assignment, n)  # x[i - 1, t]
    m = n - 1
    cities = range(1, n)

    first = sum(matrix[START][i] * x[i - 1, 0] for i in cities)
    middle = sum(
        matrix[i][j] * x[i - 1, t] * x[j - 1, t + 1]
        for t in range(m - 1)
        for i in cities
        for j in cities
    )
    last = sum(matrix[i][START] * x[i - 1, m - 1] for i in cities)
    return float(first + middle + last)


def route_cost_qubo(matrix: np.ndarray) -> QUBO:
    """Coefficients of C(x) as a QUBO (constant 0, linear = first/return edges,
    quadratic = directed transitions between consecutive positions).

    For i == j the product x[i,t] x[i,t+1] has coefficient d[i][i] = 0 (zero diagonal,
    enforced by validate_distance_matrix), so it is skipped.
    """
    matrix = _as_matrix(matrix)
    n = matrix.shape[0]
    m = n - 1
    qubo = QUBO(num_variables(n))

    for i in range(1, n):
        qubo.add_linear(variable_index(i, 0, n), matrix[START][i])  # 0 -> i first
        qubo.add_linear(variable_index(i, m - 1, n), matrix[i][START])  # i -> 0 last

    for t in range(m - 1):
        for i in range(1, n):
            for j in range(1, n):
                if i == j:
                    continue  # d[i][i] = 0 contributes nothing
                qubo.add_quadratic(
                    variable_index(i, t, n), variable_index(j, t + 1, n), matrix[i][j]
                )
    return qubo
