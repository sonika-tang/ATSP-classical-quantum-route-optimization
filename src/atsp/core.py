"""Shared functions used by every module. Import them, never copy them.

Conventions:
- Locations are 0..n-1. City 0 is the fixed start and end.
- matrix[i][j] = distance FROM i TO j (row = from, column = to). Diagonal is 0.
  matrix[i][j] may differ from matrix[j][i] (asymmetric).
- A tour is a tuple of the other n-1 cities in visiting order: (1, 2, 3) means 0->1->2->3->0.
- A tour's cost includes the edges out of and back to city 0.
- City i is row i of data/locations.csv and row/column i of every matrix CSV. Distances are in km.
"""

from collections.abc import Sequence
from itertools import pairwise, permutations
from pathlib import Path

import numpy as np
import pandas as pd

Tour = tuple[int, ...]  # e.g. (1, 2, 3)
START = 0  # the fixed start city

# Gate set every circuit is transpiled to (QAOA and Grover), so their gate counts compare.
BASIS_GATES = ["cx", "rz", "sx", "x"]

# Project folders (found from anywhere thanks to `pip install -e .`).
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

# Data files. Always use these constants instead of typing paths.
TOY_MATRIX_PATH = DATA_DIR / "toy_matrix.csv"
LOCATIONS_PATH = DATA_DIR / "locations.csv"
PHNOM_PENH_MATRIX_PATH = DATA_DIR / "phnom_penh_matrix.csv"
PHNOM_PENH_META_PATH = DATA_DIR / "phnom_penh_matrix.meta.json"


def check_matrix(matrix: np.ndarray) -> None:
    """Raise ValueError unless the matrix is square, has no empty cells and has a zero diagonal."""
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"Distance matrix must be square, got shape {matrix.shape}.")
    if np.isnan(matrix).any():
        raise ValueError("Distance matrix has empty (NaN) cells.")
    if not np.allclose(np.diag(matrix), 0):
        raise ValueError(f"Diagonal must be 0, got {np.diag(matrix)}.")


def load_matrix(path: str | Path) -> np.ndarray:
    """Load a distance-matrix CSV (format in data/README.md) as an n x n float array.

    Raises ValueError if check_matrix fails, or if the row labels differ from the
    column labels (row i and column i must be the same location).
    """
    table = pd.read_csv(path, index_col=0)
    matrix = table.to_numpy(dtype=float)
    check_matrix(matrix)
    row_labels = [str(label) for label in table.index]
    column_labels = [str(label) for label in table.columns]
    if row_labels != column_labels:
        raise ValueError(
            f"Row labels {row_labels} must equal column labels {column_labels}, in the same order."
        )
    return matrix


def is_valid_tour(tour: Sequence[int], n: int) -> bool:
    """True if the tour visits each of cities 1..n-1 exactly once (no repeats, gaps or city 0)."""
    return sorted(tour) == list(range(1, n))


def tour_cost(tour: Sequence[int], matrix: np.ndarray) -> float:
    """Total distance of 0 -> tour -> 0. Raises ValueError for an invalid tour.

    Toy example: (1, 2, 3) = d[0][1] + d[1][2] + d[2][3] + d[3][0] = 2 + 3 + 2 + 3 = 10.
    """
    n = len(matrix)
    if not is_valid_tour(tour, n):
        raise ValueError(f"{tuple(tour)} is not a valid tour for n = {n} locations.")

    route = [START, *tour, START]  # e.g. [0, 1, 2, 3, 0]
    return float(sum(matrix[a][b] for a, b in pairwise(route)))


def format_route(tour: Sequence[int] | None) -> str | None:
    """(2, 4, 3, 1) -> "0-2-4-3-1-0" (the closed route from and back to START); None stays None."""
    if tour is None:
        return None
    return "-".join(str(city) for city in (START, *tour, START))


def all_tours(n: int) -> list[Tour]:
    """All (n-1)! tours in a fixed (lexicographic) order: 6 for n = 4, 24 for n = 5."""
    if n < 2:
        raise ValueError(f"Need at least 2 locations, got n = {n}.")
    return list(permutations(range(1, n)))
