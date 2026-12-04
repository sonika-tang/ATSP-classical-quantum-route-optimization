"""Compact binary encoding of tours for Grover: turn a tour into a qubit bitstring and
decode a measured bitstring back into a tour (or reject it as invalid).

Bit layout (n locations, m = 2(n-1) qubits): tour position k (0-based) stores city c as the
2-bit code of c-1 in string characters 2k, 2k+1. Strings use Qiskit's order (character i is
qubit m-1-i), so position k sits on qubits (m-1-2k, m-2-2k) and a measured counts key can be
passed straight to decode_tour. Toy: (1, 2, 3) -> "000110"; code 11 is not a city when n = 4.
"""


def encode_tour(tour, num_cities):
    """Encode a valid tour into a binary string."""

    # Check that the number of locations is valid
    if num_cities < 2:
        raise ValueError("There must be at least 2 cities.")

    # Check that the tour has all intermediate cities
    if len(tour) != num_cities - 1:
        raise ValueError("Tour must contain every intermediate city.")

    # Check that every city is in the valid range
    if any(city < 1 or city >= num_cities for city in tour):
        raise ValueError("Tour contains an invalid city.")

    # Check that no city is repeated
    if len(set(tour)) != len(tour):
        raise ValueError("Tour contains repeated cities.")

    # Convert each city into a 2 bit binary code
    encoded = "".join(format(city - 1, "02b") for city in tour)

    return encoded


def decode_tour(bitstring, num_cities):
    """Decode a binary string into a valid tour."""

    # Check that the number of locations is valid
    if num_cities < 2:
        raise ValueError("There must be at least 2 cities.")

    # Check that the bitstring has the correct length
    expected_length = 2 * (num_cities - 1)
    if len(bitstring) != expected_length:
        raise ValueError("Bitstring has an incorrect length.")

    # Check that the bitstring contains only 0 and 1
    if any(bit not in "01" for bit in bitstring):
        raise ValueError("Bitstring must contain only 0 and 1.")

    # Split the bitstring into 2-bit codes
    cities = []
    for i in range(0, len(bitstring), 2):
        code = bitstring[i : i + 2]
        city = int(code, 2) + 1
        cities.append(city)

    # Check that every decoded city exists.
    if any(city >= num_cities for city in cities):
        raise ValueError("Bitstring contains an invalid city.")

    # Check that the decoded cities form a valid tour
    if len(set(cities)) != len(cities):
        raise ValueError("Bitstring represents repeated cities.")

    return tuple(cities)
