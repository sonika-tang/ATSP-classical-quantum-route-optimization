"""One-hot assignment constraints of the position-based ATSP encoding, as penalty terms.

    P_position(x) = sum_t ( sum_i x[i, t] - 1 )^2    every position holds exactly one city
    P_city(x)     = sum_i ( sum_t x[i, t] - 1 )^2    every city appears exactly once

Both are sums of squared integers, so each is 0 exactly when its constraints hold and is an
integer >= 1 otherwise. Both are needed: P_position alone allows (B, B, B); P_city alone
allows B and C sharing position 1.

QUBO expansion of one group S of variables (x_k^2 = x_k for binary x_k):

    ( sum_{k in S} x_k - 1 )^2 = sum_k x_k^2 + 2 sum_{k<l} x_k x_l - 2 sum_k x_k + 1
                               = 1  -  sum_k x_k  +  2 sum_{k<l} x_k x_l

so each group contributes constant +1, linear -1 per variable, quadratic +2 per pair.
"""

from collections.abc import Sequence

from atsp.qaoa.encoding import (
    assignment_grid,
    num_variables,
    toy_default,
    variable_index,
)
from atsp.qaoa.qubo import QUBO

# num_cities: calculate_*_penalty derive it from the assignment's length when it is omitted;
# the *_penalty_qubo builders have nothing to derive it from and fall back to the toy problem
# with a DeprecationWarning (see encoding.py).


def calculate_position_penalty(
    assignment: Sequence[int], num_cities: int | None = None
) -> int:
    """P_position(x): sum over positions of (number of cities at that position - 1)^2.

    0 for a valid tour; > 0 if some position is empty or holds several cities.
    """
    grid = assignment_grid(assignment, num_cities)
    return int(sum((int(count) - 1) ** 2 for count in grid.sum(axis=0)))


def calculate_city_penalty(
    assignment: Sequence[int], num_cities: int | None = None
) -> int:
    """P_city(x): sum over cities of (number of positions given to that city - 1)^2.

    0 for a valid tour; > 0 if some city is missing or repeated.
    """
    grid = assignment_grid(assignment, num_cities)
    return int(sum((int(count) - 1) ** 2 for count in grid.sum(axis=1)))


def one_hot_penalty_qubo(indices: Sequence[int], total_variables: int) -> QUBO:
    """QUBO of (sum_{k in indices} x_k - 1)^2, expanded as in the module docstring."""
    qubo = QUBO(total_variables)
    qubo.add_constant(1)
    for k in indices:
        qubo.add_linear(k, -1)  # x_k^2 - 2 x_k = -x_k
    for a, k in enumerate(indices):
        for l in indices[a + 1 :]:
            qubo.add_quadratic(k, l, 2)  # 2 x_k x_l, each unordered pair once
    return qubo


def position_penalty_qubo(num_cities: int | None = None) -> QUBO:
    """QUBO coefficients of P_position (one one-hot group per position)."""
    num_cities = toy_default(num_cities, "position_penalty_qubo")
    m = num_cities - 1
    qubo = QUBO(num_variables(num_cities))
    for t in range(m):
        group = [variable_index(i, t, num_cities) for i in range(1, num_cities)]
        qubo.add_qubo(one_hot_penalty_qubo(group, qubo.num_variables))
    return qubo


def city_penalty_qubo(num_cities: int | None = None) -> QUBO:
    """QUBO coefficients of P_city (one one-hot group per city)."""
    num_cities = toy_default(num_cities, "city_penalty_qubo")
    m = num_cities - 1
    qubo = QUBO(num_variables(num_cities))
    for i in range(1, num_cities):
        group = [variable_index(i, t, num_cities) for t in range(m)]
        qubo.add_qubo(one_hot_penalty_qubo(group, qubo.num_variables))
    return qubo
