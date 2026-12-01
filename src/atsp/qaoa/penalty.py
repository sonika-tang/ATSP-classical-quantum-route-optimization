"""Penalty-weight analysis: how large must lambda be for a given distance matrix?

    Q(x) = C(x) + lambda * P(x),      P = P_position + P_city

Every valid assignment has lower energy than every invalid one if

    lambda * P_min > C_max,           i.e.  lambda > C_max / P_min

where C_max is the cost of the most expensive valid tour and P_min the smallest P over all
invalid assignments. Why:
- valid x:    P(x) = 0, so Q(x) = C(x) <= C_max;
- invalid x:  C(x) >= 0 (all distances are >= 0) and P(x) >= P_min, so
              Q(x) >= lambda * P_min > C_max.

The bound is sufficient, not necessary: it ignores that most invalid assignments also have
C(x) > 0. The suggested weight (margin * bound) is a provisional engineering choice, not the best
lambda for QAOA: a larger lambda also makes the route costs a smaller part of the energy.
"""

from dataclasses import dataclass

import numpy as np

from atsp.bruteforce import solve_brute_force
from atsp.core import check_matrix
from atsp.qaoa.constraints import calculate_city_penalty, calculate_position_penalty
from atsp.qaoa.encoding import all_assignments, num_variables

MAX_VARIABLES = 16  # 2^16 = 65,536 assignments; 6 locations would already need 2^25
DEFAULT_MARGIN = 1.25  # 25% above the sufficient bound


@dataclass(frozen=True)
class PenaltyAnalysis:
    """Result of analyze_penalty. Costs use the units of the matrix (km for the real one)."""

    num_variables: int
    num_valid: int
    num_invalid: int
    min_valid_cost: float  # C_min
    max_valid_cost: float  # C_max
    min_invalid_penalty: int  # P_min
    penalty_weight_bound: float  # C_max / P_min; lambda must be strictly larger
    margin: float
    suggested_penalty_weight: float  # margin * penalty_weight_bound


def analyze_penalty(
    matrix: np.ndarray, margin: float = DEFAULT_MARGIN
) -> PenaltyAnalysis:
    """Enumerate every tour and every assignment to find C_min, C_max, P_min and the bound.

    Args:
        matrix: Directed distance matrix with non-negative distances, at most 5 locations.
        margin: Safety factor > 1 applied to the bound (1.25 = 25% above it).

    Raises:
        ValueError: For a negative distance (the bound would not hold), a margin that is not
            greater than 1, or more than MAX_VARIABLES variables.
    """
    matrix = np.asarray(matrix, dtype=float)
    check_matrix(matrix)
    if (matrix < 0).any():
        raise ValueError("The penalty bound requires non-negative distances.")
    if not margin > 1:
        raise ValueError(f"margin must be greater than 1, got {margin}.")
    n = matrix.shape[0]
    size = num_variables(n)
    if size > MAX_VARIABLES:
        raise ValueError(
            f"{size} variables are too many to enumerate (max {MAX_VARIABLES})."
        )

    costs = [cost for _, cost in solve_brute_force(matrix)[2]]
    penalties = [
        calculate_position_penalty(bits, n) + calculate_city_penalty(bits, n)
        for bits in all_assignments(n)
    ]
    positive = [penalty for penalty in penalties if penalty > 0]
    min_penalty = min(positive)
    bound = max(costs) / min_penalty

    return PenaltyAnalysis(
        num_variables=size,
        num_valid=len(penalties) - len(positive),
        num_invalid=len(positive),
        min_valid_cost=min(costs),
        max_valid_cost=max(costs),
        min_invalid_penalty=min_penalty,
        penalty_weight_bound=bound,
        margin=margin,
        suggested_penalty_weight=margin * bound,
    )
