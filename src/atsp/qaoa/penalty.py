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

    suggested_penalty_weight = 1.25 * C_max / P_min = 1.25 * C_max / 2

Why P_min = 2 (for every n >= 2, so it is never searched for). Let R_i = sum_t x[i,t] (row of
city i) and K_t = sum_i x[i,t] (column of position t) in the (n-1) x (n-1) grid; both sums count
the same ones, so sum_i R_i = sum_t K_t = N. P = sum_t (K_t - 1)^2 + sum_i (R_i - 1)^2, a sum of
squared integers.
- P >= 2 for invalid x. If P_position = 0, every K_t = 1, so N = n-1 and the deviations
  R_i - 1 sum to 0. x is invalid, so some deviation is non-zero, and then another one has the
  opposite sign: P_city >= 2. The same argument holds with rows and columns swapped. If neither
  part is 0, each is >= 1. In every case P >= 2.
- P = 2 is reached: clear one bit of a valid tour; one row and one column drop to 0, P = 1 + 1.
(exhaustive_min_invalid_penalty checks this by enumeration; the tests run it for n = 2 .. 5.)

Cost: C_max needs only the (n-1)! valid tours (24 for five locations) instead of all 2^((n-1)^2)
assignments (65,536). The numbers are bit-for-bit those of the former enumeration: the same tour
costs (bruteforce.solve_brute_force) divided by the same integer 2.

Input: the matrix is checked with validation.validate_distance_matrix (any size): finite,
non-negative, zero diagonal, nothing missing. A matrix whose every tour costs 0 is rejected, since
no positive penalty would then follow from the bound.

Field names: penalty_weight_bound and suggested_penalty_weight were called lower_bound and
candidate before the cleanup (files written before then use those).
PenaltyAnalysis.from_dict reads both spellings; to_dict writes the current names and, by
default, the legacy ones as aliases. The legacy attributes remain as deprecated properties.
"""

import warnings
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from typing import Any

import numpy as np

from atsp.bruteforce import solve_brute_force
from atsp.qaoa.encoding import num_variables
from atsp.qaoa.validation import validate_distance_matrix

# Largest problem this project's QAOA handles: 16 variables = 16 qubits (5 locations).
MAX_VARIABLES = 16
DEFAULT_MARGIN = 1.25  # 25% above the sufficient bound
MIN_INVALID_PENALTY = 2  # P_min for every n >= 2 (proof in the module docstring)

# Legacy field name -> current field name (results written before the cleanup).
LEGACY_FIELD_NAMES = {
    "lower_bound": "penalty_weight_bound",
    "candidate": "suggested_penalty_weight",
}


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

    @property
    def lower_bound(self) -> float:
        """Deprecated name of penalty_weight_bound."""
        warnings.warn(
            "PenaltyAnalysis.lower_bound is deprecated; use penalty_weight_bound.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.penalty_weight_bound

    @property
    def candidate(self) -> float:
        """Deprecated name of suggested_penalty_weight."""
        warnings.warn(
            "PenaltyAnalysis.candidate is deprecated; use suggested_penalty_weight.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.suggested_penalty_weight

    def to_dict(self, legacy_aliases: bool = True) -> dict[str, Any]:
        """JSON-friendly dict with the current field names.

        With legacy_aliases, lower_bound and candidate are added with the same values, so
        readers written for the old files keep working.
        """
        data = asdict(self)
        if legacy_aliases:
            for legacy, current in LEGACY_FIELD_NAMES.items():
                data[legacy] = data[current]
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PenaltyAnalysis":
        """Inverse of to_dict; also reads the legacy names.

        Raises ValueError if a current and a legacy name are both present with different
        values, or if a field is missing.
        """
        values = dict(data)
        for legacy, current in LEGACY_FIELD_NAMES.items():
            if legacy not in values:
                continue
            old = values.pop(legacy)
            if current in values and values[current] != old:
                raise ValueError(
                    f"{legacy} = {old} contradicts {current} = {values[current]}."
                )
            values.setdefault(current, old)
        names = [f.name for f in fields(cls)]
        missing = [name for name in names if name not in values]
        if missing:
            raise ValueError(f"Penalty analysis is missing {missing}.")
        return cls(**{name: values[name] for name in names})


def min_invalid_penalty(num_cities: int) -> int:
    """P_min, the smallest P_position + P_city of an invalid assignment: always 2 (module
    docstring). Raises ValueError for fewer than 2 locations."""
    num_variables(num_cities)  # validates num_cities >= 2
    return MIN_INVALID_PENALTY


def exhaustive_min_invalid_penalty(num_cities: int) -> int:
    """P_min found by enumerating all 2^((n-1)^2) assignments (vectorized).

    A verification tool for tests and documentation only; analyze_penalty never calls it.
    Raises ValueError above MAX_VARIABLES variables.
    """
    size = num_variables(num_cities)
    if size > MAX_VARIABLES:
        raise ValueError(
            f"{size} variables are too many to enumerate (max {MAX_VARIABLES})."
        )
    m = num_cities - 1
    states = np.arange(2**size, dtype=np.int64)
    bits = (states[:, None] >> np.arange(size)) & 1  # column k = variable k
    grid = bits.reshape(-1, m, m)  # [state, city - 1, position], city-major
    penalties = ((grid.sum(axis=1) - 1) ** 2).sum(axis=1) + (
        (grid.sum(axis=2) - 1) ** 2
    ).sum(axis=1)
    return int(penalties[penalties > 0].min())


def analyze_penalty(
    matrix: np.ndarray, margin: float = DEFAULT_MARGIN
) -> PenaltyAnalysis:
    """C_min and C_max over the (n-1)! valid tours, P_min = 2, and the bound C_max / P_min.

    Only the valid tours are evaluated (24 for five locations); the 2^((n-1)^2) assignments are
    not enumerated (see the module docstring for why P_min = 2).

    Args:
        matrix: Directed distance matrix: finite, non-negative distances, zero diagonal,
            at most 5 locations (MAX_VARIABLES qubits). Never modified or symmetrized.
        margin: Safety factor > 1 applied to the bound (1.25 = 25% above it).

    Raises:
        ValueError: For an invalid matrix (validation.DistanceMatrixError, e.g. a negative
            distance, for which the bound would not hold), a margin that is not greater than 1,
            more than MAX_VARIABLES variables, or a matrix whose every tour costs 0.
    """
    matrix = validate_distance_matrix(matrix, num_locations=None)
    if not margin > 1:
        raise ValueError(f"margin must be greater than 1, got {margin}.")
    n = matrix.shape[0]
    size = num_variables(n)
    if size > MAX_VARIABLES:
        raise ValueError(
            f"{size} variables are too many for this project's QAOA "
            f"(max {MAX_VARIABLES} qubits)."
        )

    costs = [cost for _, cost in solve_brute_force(matrix)[2]]
    max_cost = max(costs)
    if not max_cost > 0:
        raise ValueError(
            "Every tour has length 0, so the penalty bound C_max / P_min is 0; "
            "a QAOA penalty cannot be derived from this matrix."
        )
    min_penalty = min_invalid_penalty(n)
    bound = max_cost / min_penalty

    return PenaltyAnalysis(
        num_variables=size,
        num_valid=len(costs),
        num_invalid=2**size - len(costs),
        min_valid_cost=min(costs),
        max_valid_cost=max_cost,
        min_invalid_penalty=min_penalty,
        penalty_weight_bound=bound,
        margin=margin,
        suggested_penalty_weight=margin * bound,
    )
