"""Exact checks of the QAOA circuit for BOTH the toy (9 qubits) and the real matrix (16 qubits).

The reference state is computed with NumPy from calculate_ising_energy and the mixer
definition, so it does not use the SparsePauliOp, qaoa_ansatz or the transpiler. Only
statevectors are used; no dense operator or unitary is built.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from atsp.core import (
    PHNOM_PENH_MATRIX_PATH,
    TOY_MATRIX_PATH,
    all_tours,
    load_matrix,
    tour_cost,
)
from atsp.qaoa.circuit import (
    BASIS_GATES,
    build_qaoa_ansatz,
    build_qaoa_circuit,
    join_params,
    split_params,
)
from atsp.qaoa.encoding import all_assignments, encode_tour
from atsp.qaoa.ising import calculate_ising_energy, qubo_to_ising
from atsp.qaoa.optimizer import expected_energy
from atsp.qaoa.qiskit_operator import build_cost_hamiltonian
from atsp.qaoa.qubo_builder import build_qubo

ATOL = 1e-9


@pytest.fixture(scope="module", params=["toy", "real"])
def case(request):
    toy = request.param == "toy"
    path, lam, terms, scale = (
        (TOY_MATRIX_PATH, 20, 40, 24.25)
        if toy
        else (PHNOM_PENH_MATRIX_PATH, 36.764375, 101, 88.2045)
    )
    matrix = load_matrix(path)
    n = len(matrix)
    ising = qubo_to_ising(build_qubo(matrix, lam))
    # energies[k]: assignment whose bit i is (k >> i) & 1, i.e. reversed binary digits of k.
    assignments = all_assignments(n)
    energies = np.zeros(len(assignments))
    for bits in assignments:
        energies[index_of(bits)] = calculate_ising_energy(bits, ising)
    return SimpleNamespace(
        matrix=matrix,
        n=n,
        qubits=(n - 1) ** 2,
        ising=ising,
        energies=energies,
        op=build_cost_hamiltonian(matrix, lam),
        terms=terms,
        scale=scale,
    )


def index_of(bits) -> int:
    return sum(bit << i for i, bit in enumerate(bits))


def apply_mixer(state: np.ndarray, beta: float, qubits) -> np.ndarray:
    """exp(-i beta sum X_q) on the given qubits: cos(beta) |k> - i sin(beta) |k with q flipped>."""
    states = np.arange(len(state))
    for q in qubits:
        state = np.cos(beta) * state - 1j * np.sin(beta) * state[states ^ (1 << q)]
    return state


def reference_state(case, betas, gammas) -> np.ndarray:
    size = 2**case.qubits
    state = np.full(size, 1 / np.sqrt(size), dtype=complex)
    for beta, gamma in zip(betas, gammas):
        state = np.exp(-1j * gamma * case.energies / case.scale) * state
        state = apply_mixer(state, beta, range(case.qubits))
    return state


BETAS, GAMMAS = [0.37, 1.21], [0.83, 2.45]


# ------------------------------------------------------------------ structure


@pytest.mark.parametrize("reps", [1, 2])
def test_logical_ansatz_contains_every_term(case, reps):
    ansatz, scale = build_qaoa_ansatz(case.op, reps)
    assert ansatz.num_qubits == case.qubits
    assert len(case.op) == case.terms
    assert scale == pytest.approx(case.scale)

    counts = ansatz.count_ops()
    assert counts["h"] == case.qubits
    assert counts["rx"] == reps * case.qubits
    assert counts["rz"] + counts["rzz"] == reps * (case.terms - 1)  # identity: no gate

    betas, gammas = BETAS[:reps], GAMMAS[:reps]
    bound = ansatz.assign_parameters(join_params(ansatz, betas, gammas))
    h, coupling = {}, {}  # summed rotation angles over the layers
    for item in bound.data:
        qubits = tuple(sorted(bound.find_bit(q).index for q in item.qubits))
        if item.operation.name == "rz":
            h[qubits[0]] = h.get(qubits[0], 0.0) + item.operation.params[0]
        elif item.operation.name == "rzz":
            coupling[qubits] = coupling.get(qubits, 0.0) + item.operation.params[0]
    total = sum(gammas)
    assert h == pytest.approx(
        {i: 2 * total * v / scale for i, v in case.ising.linear.items()}
    )
    assert coupling == pytest.approx(
        {pair: 2 * total * v / scale for pair, v in case.ising.quadratic.items()}
    )


def test_mixer_angle_is_two_beta_on_every_qubit(case):
    ansatz, _ = build_qaoa_ansatz(case.op, 1)
    bound = ansatz.assign_parameters(join_params(ansatz, [0.4], [0.9]))
    rx = {
        bound.find_bit(item.qubits[0]).index: float(item.operation.params[0])
        for item in bound.data
        if item.operation.name == "rx"
    }
    assert rx == pytest.approx({q: 0.8 for q in range(case.qubits)})


@pytest.mark.parametrize("reps", [1, 2])
def test_transpiled_circuit(case, reps):
    circuit, scale = build_qaoa_circuit(case.op, reps)
    assert circuit.num_qubits == case.qubits
    assert set(circuit.count_ops()) <= set(BASIS_GATES)
    assert scale == pytest.approx(case.scale)
    names = [p.name for p in circuit.parameters]
    assert names == [f"β[{k}]" for k in range(reps)] + [f"γ[{k}]" for k in range(reps)]


def test_scale_is_computed_from_each_operator(case):
    """Largest non-identity |coefficient|; the identity and the toy value are never reused."""
    expected = max(
        abs(v) for v in [*case.ising.linear.values(), *case.ising.quadratic.values()]
    )
    assert build_qaoa_ansatz(case.op, 1)[1] == pytest.approx(expected)
    assert case.ising.offset > expected
    assert build_qaoa_ansatz(case.op * 2, 1)[1] == pytest.approx(2 * expected)


def test_cost_op_is_not_modified(case):
    before = case.op.copy()
    build_qaoa_circuit(case.op, 2)
    assert case.op == before


def test_split_and_join_params(case):
    circuit, _ = build_qaoa_circuit(case.op, 2)
    params = join_params(circuit, [1, 2], [3, 4])
    assert params.tolist() == [1, 2, 3, 4]  # betas first
    betas, gammas = split_params(circuit, params)
    assert (betas.tolist(), gammas.tolist()) == ([1, 2], [3, 4])
    with pytest.raises(ValueError):
        join_params(circuit, [1], [3, 4])
    with pytest.raises(ValueError):
        split_params(circuit, np.zeros(3))


# ---------------------------------------------------------------- exact states


@pytest.mark.parametrize("reps", [1, 2])
def test_bound_state_matches_reference(case, reps):
    """Full statevector including the global phase (the identity offset is kept)."""
    betas, gammas = BETAS[:reps], GAMMAS[:reps]
    circuit, _ = build_qaoa_circuit(case.op, reps)
    params = join_params(circuit, betas, gammas)
    bound = circuit.assign_parameters(params)
    assert bound.num_parameters == 0

    state = Statevector(bound).data
    expected = reference_state(case, betas, gammas)
    assert np.linalg.norm(state) == pytest.approx(1, abs=ATOL)
    assert np.abs(state - expected).max() < ATOL

    # Physical energy from the estimator = reference distribution . unscaled energies.
    energy = expected_energy(circuit, params, case.op)
    assert energy == pytest.approx(np.abs(expected) ** 2 @ case.energies)
    # Normalized energy is the same quantity divided by the scale.
    normalized = expected_energy(circuit, params, case.op / case.scale)
    assert normalized * case.scale == pytest.approx(energy)


def test_each_parameter_is_independent(case):
    circuit, _ = build_qaoa_circuit(case.op, 2)
    base = join_params(circuit, BETAS, GAMMAS)
    reference = Statevector(circuit.assign_parameters(base)).data
    for k in range(4):
        shifted = base.copy()
        shifted[k] += 0.2
        state = Statevector(circuit.assign_parameters(shifted)).data
        assert abs(np.vdot(reference, state)) < 0.999


def test_cost_layer_phase_of_basis_states(case):
    """beta = 0 and a leading H layer (H H = I) leave only the cost layer.

    Each |x> must get exactly exp(-i gamma E(x) / scale), i.e. the physical evolution
    exp(-i gamma_physical H_C) with gamma_physical = gamma / scale.
    """
    gamma = 1.7
    circuit, scale = build_qaoa_circuit(case.op, 1)
    cost_layer = QuantumCircuit(case.qubits)
    cost_layer.h(range(case.qubits))
    cost_layer.compose(
        circuit.assign_parameters(join_params(circuit, [0.0], [gamma])), inplace=True
    )

    tours = sorted(all_tours(case.n), key=lambda tour: tour_cost(tour, case.matrix))
    best, worst = encode_tour(tours[0], case.n), encode_tour(tours[-1], case.n)
    single = (1,) + (0,) * (case.qubits - 1)  # invalid, only variable 0
    for bits in [best, worst, (0,) * case.qubits, single]:
        k = index_of(bits)
        state = Statevector.from_int(k, 2**case.qubits).evolve(cost_layer).data
        energy = calculate_ising_energy(bits, case.ising)
        assert state[k] == pytest.approx(np.exp(-1j * gamma / scale * energy), abs=1e-8)
        assert np.abs(np.delete(state, k)).max() < 1e-8

    # Variable 0 and its mirror have different energies, so a reversed order would show above.
    mirrored = calculate_ising_energy(single[::-1], case.ising)
    assert abs(mirrored - calculate_ising_energy(single, case.ising)) > 1e-3


def test_mixer_acts_on_every_qubit(case):
    """gamma = 0, H-layer undone: |0...0> -> prod (cos(beta)|0> - i sin(beta)|1>)."""
    beta = 0.6
    circuit, _ = build_qaoa_circuit(case.op, 1)
    mixer = QuantumCircuit(case.qubits)
    mixer.h(range(case.qubits))
    mixer.compose(
        circuit.assign_parameters(join_params(circuit, [beta], [0.0])), inplace=True
    )
    state = Statevector.from_int(0, 2**case.qubits).evolve(mixer).data
    zero = np.zeros(2**case.qubits, dtype=complex)
    zero[0] = 1
    assert np.abs(state - apply_mixer(zero, beta, range(case.qubits))).max() < ATOL


def test_zero_angles_give_the_offset(case):
    circuit, _ = build_qaoa_circuit(case.op, 1)
    assert expected_energy(circuit, np.zeros(2), case.op) == pytest.approx(
        case.ising.offset
    )
