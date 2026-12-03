"""Strict validation of a directed distance matrix before it enters the QAOA pipeline.

core.check_matrix is the shared, permissive check (square, no NaN, zero diagonal) used by Brute
Force and the CSV loader, where a negative or infinite distance is still well defined. QAOA needs
more: the penalty bound of penalty.py (lambda > C_max / P_min) holds only if every route cost is
finite and every distance is >= 0, so that C(x) >= 0 for EVERY binary assignment x, valid or not.

validate_distance_matrix checks, in this order:
    1. a 2-D square matrix with at least 2 locations;
    2. exactly `num_locations` locations (QAOA_NUM_LOCATIONS = 5 for the application; pass
       num_locations=None to accept any size, e.g. the 4-location toy matrix);
    3. every entry is a real number (no strings, booleans or complex values);
    4. no missing or unreachable distance: None or NaN;
    5. every entry is finite (+inf / -inf are rejected; routing services use them for
       "unreachable");
    6. the diagonal is zero within DIAGONAL_TOLERANCE;
    7. every off-diagonal distance is >= 0.

The matrix is never symmetrized, rounded or otherwise modified: the returned array is a float
copy with exactly the input values, so d[i][j] != d[j][i] is preserved. Errors list the offending
(from -> to) pairs so a caller can tell the user which locations to replace.
"""

from collections.abc import Iterable

import numpy as np

QAOA_NUM_LOCATIONS = 5  # 1 fixed start + 4 visited locations -> 4 x 4 = 16 qubits
DIAGONAL_TOLERANCE = (
    1e-8  # the same absolute tolerance as core.check_matrix (np.allclose)
)
MAX_LISTED_PAIRS = 6  # how many offending pairs an error message lists


class DistanceMatrixError(ValueError):
    """The distance matrix cannot be used by QAOA. A ValueError, so existing callers that
    catch ValueError keep working."""


def _pairs(cells: Iterable[tuple[int, int]], matrix: np.ndarray | None = None) -> str:
    cells = list(cells)
    shown = [
        f"{i}->{j}" if matrix is None else f"{i}->{j} = {float(matrix[i, j])!r}"
        for i, j in cells[:MAX_LISTED_PAIRS]
    ]
    more = len(cells) - len(shown)
    return ", ".join(shown) + (f" (and {more} more)" if more > 0 else "")


def _as_real_array(matrix) -> np.ndarray:
    """Float copy of `matrix`; None becomes NaN (reported later as missing).

    Raises DistanceMatrixError for a ragged table or a non-numeric entry.
    """
    try:
        raw = np.array(matrix, dtype=object)
    except ValueError as error:  # ragged nested lists
        raise DistanceMatrixError(
            f"Distance matrix must be a square table, got ragged rows: {error}"
        ) from error
    if raw.ndim != 2:
        raise DistanceMatrixError(
            f"Distance matrix must be 2-D and square, got shape {raw.shape}."
        )
    values = np.full(raw.shape, np.nan)
    bad = []
    for (i, j), value in np.ndenumerate(raw):
        if value is None:
            continue  # missing / unreachable: stays NaN
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, float, np.integer, np.floating)
        ):
            bad.append((i, j, value))
            continue
        values[i, j] = float(value)
    if bad:
        listed = ", ".join(f"{i}->{j} = {v!r}" for i, j, v in bad[:MAX_LISTED_PAIRS])
        raise DistanceMatrixError(
            f"Distance matrix entries must be real numbers; got {listed}."
        )
    return values


def validate_distance_matrix(
    matrix, num_locations: int | None = QAOA_NUM_LOCATIONS
) -> np.ndarray:
    """Return `matrix` as a validated float array (unchanged values, never symmetrized).

    Args:
        matrix: Directed distance matrix, matrix[i][j] = distance FROM i TO j. A NumPy array or
            nested sequence; None marks a missing / unreachable distance.
        num_locations: Required number of locations: QAOA_NUM_LOCATIONS (5) by default, the
            size of the application's instances. None accepts any size >= 2 (research and toy
            matrices).

    Raises:
        DistanceMatrixError (a ValueError) describing the first rule that fails (module
        docstring) and the offending (from -> to) pairs.
    """
    values = _as_real_array(matrix)
    rows, cols = values.shape
    if rows != cols:
        raise DistanceMatrixError(
            f"Distance matrix must be square, got shape {values.shape}."
        )
    if rows < 2:
        raise DistanceMatrixError(f"Need at least 2 locations, got {rows}.")
    if num_locations is not None and rows != num_locations:
        raise DistanceMatrixError(
            f"QAOA needs exactly {num_locations} locations (a {num_locations} x "
            f"{num_locations} matrix), got {rows} x {cols}."
        )

    missing = np.argwhere(np.isnan(values))
    if missing.size:
        raise DistanceMatrixError(
            "Distance matrix has missing or unreachable distances (None / NaN) for "
            f"{_pairs(map(tuple, missing))}."
        )
    infinite = np.argwhere(np.isinf(values))
    if infinite.size:
        raise DistanceMatrixError(
            "Distance matrix has infinite (unreachable) distances for "
            f"{_pairs(map(tuple, infinite), values)}."
        )
    diagonal = np.flatnonzero(np.abs(np.diag(values)) > DIAGONAL_TOLERANCE)
    if diagonal.size:
        raise DistanceMatrixError(
            f"Diagonal must be 0 (within {DIAGONAL_TOLERANCE:g}); got "
            f"{_pairs(((k, k) for k in diagonal), values)}."
        )
    off_diagonal = ~np.eye(rows, dtype=bool)
    negative = np.argwhere((values < 0) & off_diagonal)
    if negative.size:
        raise DistanceMatrixError(
            "Distance matrix has negative distances; the QAOA penalty bound requires "
            f"non-negative distances: {_pairs(map(tuple, negative), values)}."
        )
    return values
