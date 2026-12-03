"""The application's QAOA instance (5 locations: start S = 0 plus 4 visited cities):
4 x 4 encoding, the closed-form penalty lambda = 1.25 * C_max / 2, and the full QUBO,
checked on the real matrix and on random directed matrices.

The exhaustive 65,536-assignment computations below are TEST-SIDE verification only; the
production penalty (penalty.analyze_penalty) never enumerates assignments.
"""

import warnings
from itertools import permutations

import numpy as np
import pytest

from atsp.core import PHNOM_PENH_MATRIX_PATH, all_tours, load_matrix, tour_cost
from atsp.qaoa import constraints, encoding, penalty
from atsp.qaoa.constraints import calculate_city_penalty, calculate_position_penalty
from atsp.qaoa.encoding import (
    assignment_grid,
    decode_assignment,
    encode_tour,
    is_valid_assignment,
    num_cities_from_assignment,
    num_variables,
    validate_assignment,
    variable_city_position,
    variable_index,
)
from atsp.qaoa.objective import calculate_route_cost
from atsp.qaoa.penalty import (
    DEFAULT_MARGIN,
    MIN_INVALID_PENALTY,
    analyze_penalty,
    exhaustive_min_invalid_penalty,
    min_invalid_penalty,
)
from atsp.qaoa.qubo_builder import build_qubo, calculate_qubo_energy

N = 5  # locations, including the fixed start
M = N - 1  # visited cities = positions
SIZE = M * M  # 16 binary variables = 16 qubits


def random_directed_matrix(
    seed: int, low: float = 1.0, high: float = 25.0
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    matrix = rng.uniform(low, high, (N, N))
    np.fill_diagonal(matrix, 0.0)
    return matrix


MATRICES = {
    "real": load_matrix(PHNOM_PENH_MATRIX_PATH),
    "random0": random_directed_matrix(0),
    "random1": random_directed_matrix(1),
    "skewed": random_directed_matrix(2, low=0.0, high=100.0),
}


@pytest.fixture(params=list(MATRICES))
def matrix(request):
    return MATRICES[request.param]


@pytest.fixture(scope="module")
def all_bits() -> np.ndarray:
    """All 65,536 assignments as a (65536, 16) 0/1 array; column k = variable k = qubit k."""
    states = np.arange(2**SIZE)
    return ((states[:, None] >> np.arange(SIZE)) & 1).astype(float)


def qubo_energies(qubo, bits: np.ndarray) -> np.ndarray:
    """Q(x) for every row of bits (vectorized calculate_qubo_energy)."""
    linear = np.zeros(qubo.num_variables)
    for i, a in qubo.linear.items():
        linear[i] = a
    energies = qubo.constant + bits @ linear
    for (i, j), b in qubo.quadratic.items():
        energies += b * bits[:, i] * bits[:, j]
    return energies


def constraint_penalties(bits: np.ndarray) -> np.ndarray:
    grid = bits.reshape(-1, M, M)  # [state, city - 1, position]
    return ((grid.sum(axis=1) - 1) ** 2).sum(axis=1) + (
        (grid.sum(axis=2) - 1) ** 2
    ).sum(axis=1)


# ------------------------------------------------------------------------ encoding


def test_sixteen_variables_in_a_four_by_four_grid():
    assert num_variables(N) == SIZE == 16
    tour = (2, 4, 3, 1)  # S -> 2 -> 4 -> 3 -> 1 -> S
    grid = assignment_grid(encode_tour(tour, N), N)
    assert grid.shape == (4, 4)
    expected = np.zeros((4, 4), dtype=int)
    for position, city in enumerate(tour):
        expected[city - 1, position] = 1  # row = city, column = position
    assert np.array_equal(grid, expected)


def test_city_major_variable_to_qubit_mapping():
    # x[city, position] -> qubit (city - 1) * 4 + position: city 1 owns qubits 0..3, etc.
    indices = [[variable_index(city, t, N) for t in range(M)] for city in range(1, N)]
    assert indices == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]]
    for k in range(SIZE):
        assert variable_index(*variable_city_position(k, N), N) == k


@pytest.mark.parametrize("tour", all_tours(N))
def test_all_24_permutations_encode_decode(tour):
    bits = encode_tour(tour, N)
    assert len(bits) == SIZE and sum(bits) == M
    assert is_valid_assignment(bits, N)
    assert decode_assignment(bits, N) == tour
    # Size derived from the 16-bit length gives the same answer as passing N explicitly.
    assert decode_assignment(bits) == tour
    assert is_valid_assignment(bits)


def test_all_24_permutations_are_distinct_valid_assignments(all_bits):
    encoded = {encode_tour(tour, N) for tour in permutations(range(1, N))}
    assert len(encoded) == 24
    valid_rows = [
        tuple(int(v) for v in row)
        for row in all_bits[constraint_penalties(all_bits) == 0]
    ]
    assert set(valid_rows) == encoded  # exactly the 24 tours are valid, nothing else


def test_size_is_derived_from_the_assignment_length():
    assert num_cities_from_assignment([0] * 16) == 5
    assert num_cities_from_assignment([0] * 9) == 4
    sixteen = encode_tour((1, 2, 3, 4), N)
    assert assignment_grid(sixteen).shape == (4, 4)
    assert validate_assignment(sixteen) == sixteen
    for length in (8, 10, 15, 17):
        with pytest.raises(ValueError, match="not a square number"):
            num_cities_from_assignment([0] * length)
    with pytest.raises(TypeError):
        num_cities_from_assignment("0" * 16)


def test_explicit_size_must_match_the_assignment():
    with pytest.raises(ValueError, match="Expected 9"):
        is_valid_assignment(encode_tour((1, 2, 3, 4), N), num_cities=4)


@pytest.mark.parametrize(
    "call",
    [
        lambda: num_variables(),
        lambda: variable_index(1, 0),
        lambda: variable_city_position(0),
        lambda: encode_tour((1, 2, 3)),
        lambda: encoding.all_assignments(),
        lambda: constraints.position_penalty_qubo(),
        lambda: constraints.city_penalty_qubo(),
    ],
    ids=[
        "num_variables",
        "variable_index",
        "variable_city_position",
        "encode_tour",
        "all_assignments",
        "position_penalty_qubo",
        "city_penalty_qubo",
    ],
)
def test_omitted_size_never_silently_uses_the_toy_problem(call):
    with pytest.warns(DeprecationWarning, match="without num_cities"):
        call()


def test_production_path_never_falls_back_to_the_toy_size(matrix):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        analysis = analyze_penalty(matrix)
        qubo = build_qubo(matrix, analysis.suggested_penalty_weight)
        for tour in all_tours(N):
            bits = encode_tour(tour, N)
            calculate_qubo_energy(bits, qubo)
            calculate_route_cost(bits, matrix)
    assert qubo.num_variables == SIZE


def test_short_tour_is_not_read_as_a_smaller_problem():
    with pytest.raises(ValueError, match="not a valid tour"):
        encode_tour((1, 2, 3), N)  # city 4 missing


# ------------------------------------------------------------------------- penalty


@pytest.mark.parametrize("num_cities", [2, 3, 4, 5])
def test_min_invalid_penalty_is_two_by_exhaustive_search(num_cities):
    assert exhaustive_min_invalid_penalty(num_cities) == MIN_INVALID_PENALTY == 2
    assert min_invalid_penalty(num_cities) == 2


def test_exhaustive_search_agrees_with_the_scalar_penalty_functions(all_bits):
    sample = all_bits[:: 2**SIZE // 512]  # 512 assignments spread over the space
    for row in sample:
        bits = tuple(int(v) for v in row)
        expected = calculate_position_penalty(bits, N) + calculate_city_penalty(bits, N)
        assert constraint_penalties(row[None, :])[0] == expected


def test_penalty_is_the_closed_form_of_the_current_matrix(matrix):
    costs = [tour_cost(tour, matrix) for tour in all_tours(N)]
    analysis = analyze_penalty(matrix)
    assert analysis.max_valid_cost == max(costs)
    assert analysis.min_valid_cost == min(costs)
    assert analysis.min_invalid_penalty == 2
    assert analysis.penalty_weight_bound == max(costs) / 2
    assert analysis.suggested_penalty_weight == DEFAULT_MARGIN * max(costs) / 2
    assert (analysis.num_valid, analysis.num_invalid) == (24, 2**16 - 24)


def test_penalty_matches_the_exhaustive_bound(matrix, all_bits):
    """Same numbers as the former 65,536-assignment enumeration."""
    penalties = constraint_penalties(all_bits)
    exhaustive_bound = (
        max(tour_cost(t, matrix) for t in all_tours(N)) / penalties[penalties > 0].min()
    )
    assert analyze_penalty(matrix).penalty_weight_bound == exhaustive_bound


def test_penalty_changes_with_the_matrix():
    base = MATRICES["real"]
    weights = {analyze_penalty(m).suggested_penalty_weight for m in MATRICES.values()}
    assert len(weights) == len(MATRICES)  # every instance gets its own penalty
    assert analyze_penalty(2 * base).suggested_penalty_weight == pytest.approx(
        2 * analyze_penalty(base).suggested_penalty_weight
    )
    longer = base.copy()
    longer[1, 2] += 50.0  # one directed edge only; d[2][1] unchanged
    assert analyze_penalty(longer).max_valid_cost > analyze_penalty(base).max_valid_cost
    assert (
        analyze_penalty(longer).suggested_penalty_weight
        > analyze_penalty(base).suggested_penalty_weight
    )


def test_penalty_never_enumerates_assignments(monkeypatch, matrix):
    def forbidden(*args, **kwargs):
        raise AssertionError("analyze_penalty must not enumerate assignments")

    for module, name in [
        (penalty, "exhaustive_min_invalid_penalty"),
        (encoding, "all_assignments"),
        (constraints, "calculate_position_penalty"),
        (constraints, "calculate_city_penalty"),
    ]:
        monkeypatch.setattr(module, name, forbidden)
    analysis = analyze_penalty(matrix)
    assert analysis.min_invalid_penalty == 2


class _StopAfterPenalty(Exception):
    pass


@pytest.fixture
def adapter_until_penalty(monkeypatch):
    """The API's QAOA adapter, stopped right after the penalty (no circuit is simulated).
    Records the matrices analyze_penalty received; enumeration is forbidden."""
    from atsp.api import algorithms

    seen = []

    def stop(*args, **kwargs):
        raise _StopAfterPenalty

    def forbidden(*args, **kwargs):
        raise AssertionError("a QAOA request must not enumerate assignments")

    def recording(matrix, *args, **kwargs):
        seen.append(np.array(matrix))
        return analyze_penalty(matrix, *args, **kwargs)

    monkeypatch.setattr(algorithms, "run_qaoa", stop)
    monkeypatch.setattr(algorithms, "analyze_penalty", recording)
    monkeypatch.setattr(penalty, "exhaustive_min_invalid_penalty", forbidden)
    monkeypatch.setattr(encoding, "all_assignments", forbidden)

    def run(matrix):
        from atsp.api.schemas import QaoaConfig

        algorithms.run_qaoa_adapter(matrix, QaoaConfig())

    return run, seen


def test_request_validates_then_uses_the_fast_penalty(adapter_until_penalty, matrix):
    run, seen = adapter_until_penalty
    with pytest.raises(_StopAfterPenalty):
        run(matrix)
    assert len(seen) == 1 and np.array_equal(seen[0], matrix)  # the current matrix


@pytest.mark.parametrize(
    "bad, message",
    [
        (np.ones((4, 4)) - np.eye(4), "exactly 5 locations"),
        ("inf", "infinite"),
        ("negative", "non-negative"),
        ("nan", "missing or unreachable"),
    ],
)
def test_request_rejects_bad_matrix_before_the_penalty(
    adapter_until_penalty, bad, message
):
    run, seen = adapter_until_penalty
    if isinstance(bad, str):
        value = {"inf": np.inf, "negative": -3.0, "nan": np.nan}[bad]
        bad = MATRICES["real"].copy()
        bad[2, 3] = value
    with pytest.raises(ValueError, match=message):
        run(bad)
    assert seen == []  # rejected before any penalty or QUBO was built


def test_degenerate_all_zero_matrix_is_rejected():
    with pytest.raises(ValueError, match="length 0"):
        analyze_penalty(np.zeros((N, N)))


def test_build_qubo_rejects_non_finite_penalty():
    for weight in (np.nan, np.inf, -1.0, 0.0):
        with pytest.raises(ValueError, match="positive and finite"):
            build_qubo(MATRICES["real"], penalty_weight=weight)


# ---------------------------------------------------------------------------- QUBO


def test_valid_tours_have_zero_penalty_and_energy_equal_to_distance(matrix):
    qubo = build_qubo(matrix, analyze_penalty(matrix).suggested_penalty_weight)
    for tour in all_tours(N):
        bits = encode_tour(tour, N)
        assert calculate_position_penalty(bits, N) == 0
        assert calculate_city_penalty(bits, N) == 0
        distance = tour_cost(tour, matrix)
        assert calculate_route_cost(bits, matrix) == pytest.approx(distance, abs=1e-9)
        assert calculate_qubo_energy(bits, qubo) == pytest.approx(distance, abs=1e-9)


def test_route_cost_follows_the_direction_of_travel():
    matrix = MATRICES["real"]
    tour = (2, 4, 3, 1)
    forward = calculate_route_cost(encode_tour(tour, N), matrix)
    backward = calculate_route_cost(encode_tour(tour[::-1], N), matrix)
    assert forward == pytest.approx(
        matrix[0, 2] + matrix[2, 4] + matrix[4, 3] + matrix[3, 1] + matrix[1, 0]
    )
    assert backward == pytest.approx(
        matrix[0, 1] + matrix[1, 3] + matrix[3, 4] + matrix[4, 2] + matrix[2, 0]
    )
    assert forward != pytest.approx(backward)  # the matrix is not symmetrized


def route_costs(matrix: np.ndarray, bits: np.ndarray) -> np.ndarray:
    """C(x) for every row, straight from the formula (independent of the QUBO code):
    sum_i d[S,i] x[i,1] + sum_t sum_{i,j} d[i,j] x[i,t] x[j,t+1] + sum_i d[i,S] x[i,4]."""
    x = bits.reshape(-1, M, M)  # x[state, city - 1, position]
    inner = matrix[1:, 1:]  # d[i][j] between visited cities (zero diagonal)
    first = x[:, :, 0] @ matrix[0, 1:]
    middle = np.einsum("sit,ij,sjt->s", x[:, :, :-1], inner, x[:, :, 1:])
    last = x[:, :, -1] @ matrix[1:, 0]
    return first + middle + last


def test_qubo_is_route_cost_plus_weighted_constraints(matrix, all_bits):
    """Q(x) = C_route(x) + lambda * (P_position(x) + P_location(x)) on all 65,536 states."""
    weight = analyze_penalty(matrix).suggested_penalty_weight
    energies = qubo_energies(build_qubo(matrix, weight), all_bits)
    expected = route_costs(matrix, all_bits) + weight * constraint_penalties(all_bits)
    assert np.allclose(energies, expected, rtol=0, atol=1e-9)
    assert energies[0] == pytest.approx(8 * weight)  # all zeros: 8 empty one-hot groups


def test_no_invalid_assignment_beats_any_valid_tour(matrix, all_bits):
    analysis = analyze_penalty(matrix)
    energies = qubo_energies(
        build_qubo(matrix, analysis.suggested_penalty_weight), all_bits
    )
    invalid = constraint_penalties(all_bits) > 0
    assert energies[~invalid].max() == pytest.approx(analysis.max_valid_cost)
    assert energies[invalid].min() > energies[~invalid].max()
    assert energies[invalid].min() >= 2 * analysis.suggested_penalty_weight - 1e-9
    ground = all_bits[int(np.argmin(energies))]
    assert tour_cost(
        decode_assignment(tuple(int(v) for v in ground), N), matrix
    ) == pytest.approx(analysis.min_valid_cost)
