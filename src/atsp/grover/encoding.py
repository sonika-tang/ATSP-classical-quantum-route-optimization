"""Compact binary encoding of tours for Grover: turn a tour into a qubit bitstring and
decode a measured bitstring back into a tour (or reject it as invalid).

Bit layout (n locations, m = 2(n-1) qubits): tour position k (0-based) stores city c as the
2-bit code of c-1 in string characters 2k, 2k+1. Strings use Qiskit's order (character i is
qubit m-1-i), so position k sits on qubits (m-1-2k, m-2-2k) and a measured counts key can be
passed straight to decode_tour. Toy: (1, 2, 3) -> "000110"; code 11 is not a city when n = 4.

Two bits per position hold at most 4 cities besides the start, so n is at most MAX_CITIES = 5.
"""

from collections.abc import Sequence

MAX_CITIES = 5  # 2-bit codes 00..11 = cities 1..4


def _check_num_cities(num_cities: int) -> None:
    if num_cities < 2:
        raise ValueError("There must be at least 2 cities.")
    if num_cities > MAX_CITIES:
        raise ValueError(
            f"The 2-bit encoding holds at most {MAX_CITIES} cities, got {num_cities}."
        )


def encode_tour(tour: Sequence[int], num_cities: int) -> str:
    """Encode a valid tour into a binary string."""
    _check_num_cities(num_cities)
    if len(tour) != num_cities - 1:
        raise ValueError("Tour must contain every intermediate city.")
    if any(city < 1 or city >= num_cities for city in tour):
        raise ValueError("Tour contains an invalid city.")
    if len(set(tour)) != len(tour):
        raise ValueError("Tour contains repeated cities.")
    return "".join(format(city - 1, "02b") for city in tour)


def decode_tour(bitstring: str, num_cities: int) -> tuple[int, ...]:
    """Decode a binary string into a valid tour; ValueError if it is not one."""
    _check_num_cities(num_cities)
    if len(bitstring) != 2 * (num_cities - 1):
        raise ValueError("Bitstring has an incorrect length.")
    if any(bit not in "01" for bit in bitstring):
        raise ValueError("Bitstring must contain only 0 and 1.")
    cities = [int(bitstring[i : i + 2], 2) + 1 for i in range(0, len(bitstring), 2)]
    if any(city >= num_cities for city in cities):
        raise ValueError("Bitstring contains an invalid city.")
    if len(set(cities)) != len(cities):
        raise ValueError("Bitstring represents repeated cities.")
    return tuple(cities)
