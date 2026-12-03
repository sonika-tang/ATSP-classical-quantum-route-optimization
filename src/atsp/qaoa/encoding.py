"""Position-based (one-hot) binary encoding of ATSP tours for the QAOA QUBO.

Binary variables:
    x[i, t] = 1  if city i is visited at position t, else 0,
for the non-start cities i = 1 .. n-1 and the visiting positions t = 0 .. n-2
(zero-based in code; the documentation calls them positions 1 .. n-1).
City 0 is fixed as start and end, so it gets no variables: (n-1)^2 variables in total,
which is 3 x 3 = 9 for the four-location toy problem.

City-major ordering (one block of n-1 positions per city):

    index = (city - 1) * (n - 1) + position

Toy problem (n = 4, cities A=0, B=1, C=2, D=3):

    index : 0       1       2       3       4       5       6       7       8
    var   : x[B,1]  x[B,2]  x[B,3]  x[C,1]  x[C,2]  x[C,3]  x[D,1]  x[D,2]  x[D,3]

Example: tour (1, 2, 3) = A -> B -> C -> D -> A  ->  assignment (1,0,0, 0,1,0, 0,0,1).

Application problem (n = 5, start S = 0, cities 1..4): a 4 x 4 grid, 16 variables = 16 qubits,
index = (city - 1) * 4 + position, so x[1, 1..4] are qubits 0..3, ..., x[4, 1..4] are 12..15.

An assignment is any sequence of 0/1 integers (tuple, list or NumPy int array) where
element k is the value of variable k. Strings are rejected on purpose, so that no bit-order
convention (e.g. Qiskit's little-endian bitstrings) is silently assumed here.

Problem size (num_cities = n, the number of locations including the start). Pass it explicitly.
If it is omitted:
- functions that receive an assignment derive it from the assignment's length, which must be a
  square number (n-1)^2: 16 values -> n = 5, 9 values -> n = 4. This is exact, never a guess;
- functions with nothing to derive it from (num_variables, variable_index,
  variable_city_position, variable_label, encode_tour, all_assignments) fall back to the
  4-location toy problem WITH a DeprecationWarning, so the toy default can never be applied
  silently to a 5-location instance. The fallback exists only for backward compatibility.
"""

import math
import warnings
from collections.abc import Sequence
from itertools import product

import numpy as np

from atsp.core import START, Tour, is_valid_tour

TOY_NUM_CITIES = 4  # A, B, C, D
TOY_NUM_VARIABLES = (TOY_NUM_CITIES - 1) ** 2  # 9

Assignment = tuple[int, ...]


def toy_default(num_cities: int | None, function: str) -> int:
    """num_cities, or TOY_NUM_CITIES with a DeprecationWarning when it was omitted (None)."""
    if num_cities is not None:
        return num_cities
    warnings.warn(
        f"{function}() was called without num_cities and assumed the 4-location toy "
        "problem; pass num_cities explicitly (5 for the application).",
        DeprecationWarning,
        stacklevel=3,
    )
    return TOY_NUM_CITIES


def num_cities_from_assignment(assignment: Sequence[int]) -> int:
    """n such that the assignment has (n-1)^2 values: 16 -> 5, 9 -> 4.

    Raises:
        TypeError: For a string (no bit-order convention is assumed here).
        ValueError: If the length is not a positive square number.
    """
    if isinstance(assignment, (str, bytes)):
        raise TypeError("Bits must be a sequence of 0/1 integers, not a string.")
    length = len(assignment)
    side = math.isqrt(length)
    if length < 1 or side * side != length:
        raise ValueError(
            "An assignment has (n-1)^2 values (9 for 4 locations, 16 for 5); got "
            f"{length}, which is not a square number. Pass num_cities explicitly."
        )
    return side + 1


def _resolve(assignment: Sequence[int], num_cities: int | None) -> int:
    """num_cities, or the size derived from the assignment's length."""
    if num_cities is None:
        return num_cities_from_assignment(assignment)
    return num_cities


def num_variables(num_cities: int | None = None) -> int:
    """Number of binary variables (n-1)^2: 16 for five locations, 9 for the toy problem."""
    num_cities = toy_default(num_cities, "num_variables")
    if num_cities < 2:
        raise ValueError(f"Need at least 2 locations, got n = {num_cities}.")
    return (num_cities - 1) ** 2


def variable_index(city: int, position: int, num_cities: int | None = None) -> int:
    """Index of x[city, position]: (city - 1) * (n - 1) + position.

    Args:
        city: Original matrix index of a non-start city, 1 .. n-1.
        position: Zero-based visiting position, 0 .. n-2.
        num_cities: n. Omitted: the toy problem, with a DeprecationWarning.
    """
    m = toy_default(num_cities, "variable_index") - 1
    if not 1 <= city <= m:
        raise ValueError(
            f"City must be in 1..{m} (city {START} is the fixed start), got {city}."
        )
    if not 0 <= position < m:
        raise ValueError(f"Position must be in 0..{m - 1}, got {position}.")
    return (city - 1) * m + position


def variable_city_position(
    index: int, num_cities: int | None = None
) -> tuple[int, int]:
    """Inverse of variable_index: index -> (city, zero-based position)."""
    m = toy_default(num_cities, "variable_city_position") - 1
    if not 0 <= index < m * m:
        raise ValueError(f"Variable index must be in 0..{m * m - 1}, got {index}.")
    return index // m + 1, index % m


def variable_label(
    index: int,
    num_cities: int | None = None,
    names: Sequence[str] | None = None,
) -> str:
    """Readable name such as 'x[B,1]' (position printed one-based, as in the maths)."""
    num_cities = toy_default(num_cities, "variable_label")
    city, position = variable_city_position(index, num_cities)
    if names is None:
        names = [chr(ord("A") + k) for k in range(num_cities)]
    return f"x[{names[city]},{position + 1}]"


def validate_bits(bits: Sequence[int], length: int) -> Assignment:
    """Check that bits is exactly `length` binary integers; return them as a tuple of ints.

    Raises:
        TypeError: For a string, or for values that are not integers (e.g. 1.0, '1').
        ValueError: For the wrong length or integer values other than 0 and 1.
    """
    if isinstance(bits, (str, bytes)):
        raise TypeError("Bits must be a sequence of 0/1 integers, not a string.")
    values = list(bits)
    if len(values) != length:
        raise ValueError(f"Expected {length} binary values, got {len(values)}.")
    for k, value in enumerate(values):
        if not isinstance(value, (int, np.integer)):  # bool is an int subclass: allowed
            raise TypeError(f"Value {value!r} at index {k} is not an integer 0/1.")
        if value not in (0, 1):
            raise ValueError(f"Value {value!r} at index {k} is not binary (0 or 1).")
    return tuple(int(value) for value in values)


def validate_assignment(
    assignment: Sequence[int], num_cities: int | None = None
) -> Assignment:
    """validate_bits with the (n-1)^2 length of an n-location assignment (16 for five
    locations). num_cities omitted: derived from the length (module docstring)."""
    return validate_bits(assignment, num_variables(_resolve(assignment, num_cities)))


def assignment_grid(
    assignment: Sequence[int], num_cities: int | None = None
) -> np.ndarray:
    """(n-1) x (n-1) 0/1 array X with X[city - 1, position] = x[city, position].

    Rows are cities B, C, D, ...; columns are positions 1, 2, 3, ...
    Valid tour  <=>  every row sum and every column sum is exactly 1 (a permutation matrix).
    num_cities omitted: derived from the length (16 values -> a 4 x 4 grid).
    """
    num_cities = _resolve(assignment, num_cities)
    bits = validate_assignment(assignment, num_cities)
    m = num_cities - 1
    return np.array(bits, dtype=int).reshape(m, m)  # city-major = row-major


def encode_tour(tour: Sequence[int], num_cities: int | None = None) -> Assignment:
    """Valid tour -> one-hot assignment. (1, 2, 3) -> (1,0,0, 0,1,0, 0,0,1) for n = 4.

    num_cities is deliberately NOT derived from the tour, so a tour with a missing city is
    rejected instead of being read as a smaller problem. Omitted: the toy problem, with a
    DeprecationWarning.
    """
    num_cities = toy_default(num_cities, "encode_tour")
    if not is_valid_tour(tour, num_cities):
        raise ValueError(
            f"{tuple(tour)} is not a valid tour for n = {num_cities} locations."
        )
    bits = [0] * num_variables(num_cities)
    for position, city in enumerate(tour):
        bits[variable_index(city, position, num_cities)] = 1
    return tuple(bits)


def is_valid_assignment(
    assignment: Sequence[int], num_cities: int | None = None
) -> bool:
    """True if every position holds exactly one city AND every city appears exactly once.

    Raises (via validate_assignment) for non-binary values or a wrong length, because such
    an input is not an assignment at all rather than an invalid tour.
    """
    grid = assignment_grid(assignment, num_cities)
    return bool(np.all(grid.sum(axis=0) == 1) and np.all(grid.sum(axis=1) == 1))


def decode_assignment(assignment: Sequence[int], num_cities: int | None = None) -> Tour:
    """One-hot assignment -> tour. (1,0,0, 0,1,0, 0,0,1) -> (1, 2, 3).

    Raises:
        ValueError: If the assignment breaks a one-hot constraint (an empty position, a
            position with several cities, a missing city or a city used twice).
    """
    num_cities = _resolve(assignment, num_cities)
    grid = assignment_grid(assignment, num_cities)
    position_counts = grid.sum(axis=0)
    city_counts = grid.sum(axis=1)
    problems = []
    for position, count in enumerate(position_counts):
        if count != 1:
            problems.append(f"position {position + 1} holds {count} cities")
    for row, count in enumerate(city_counts):
        if count != 1:
            problems.append(f"city {row + 1} appears {count} times")
    if problems:
        raise ValueError(
            f"Invalid assignment {tuple(assignment)}: " + "; ".join(problems) + "."
        )
    # Column t has exactly one 1; its row r is city r + 1.
    return tuple(
        int(np.argmax(grid[:, position])) + 1 for position in range(num_cities - 1)
    )


def all_assignments(num_cities: int | None = None) -> list[Assignment]:
    """Every binary assignment in lexicographic order: 2^9 = 512 for the toy problem."""
    num_cities = toy_default(num_cities, "all_assignments")
    return list(product((0, 1), repeat=num_variables(num_cities)))
