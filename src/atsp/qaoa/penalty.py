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

Field names: penalty_weight_bound and suggested_penalty_weight were called lower_bound and
candidate before the cleanup (results/qaoa_real/penalty_analysis.json still uses those).
PenaltyAnalysis.from_dict reads both spellings; to_dict writes the current names and, by
default, the legacy ones as aliases. The legacy attributes remain as deprecated properties.
"""

import warnings
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from typing import Any

import numpy as np

from atsp.bruteforce import solve_brute_force
from atsp.core import check_matrix
from atsp.qaoa.constraints import calculate_city_penalty, calculate_position_penalty
from atsp.qaoa.encoding import all_assignments, num_variables

MAX_VARIABLES = 16  # 2^16 = 65,536 assignments; 6 locations would already need 2^25
DEFAULT_MARGIN = 1.25  # 25% above the sufficient bound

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
