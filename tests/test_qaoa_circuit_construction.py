"""QAOA circuit construction (Phase 4): CostHamiltonian input, the one scaling rule, layer by
layer gate angles, configurable depth, parameter binding, estimator vs sampler circuits and
labelled resource counts.

test_qaoa_circuit.py keeps the exact statevector checks of p = 1 and 2 built from a bare
SparsePauliOp; this file covers the same circuit through CostHamiltonian, deeper circuits and
the helpers added around it. Reference states come from NumPy (calculate_ising_energy and the
mixer definition), never from qaoa_ansatz, the SparsePauliOp or the transpiler.

Depths here are CIRCUIT-VERIFICATION depths: p = 3 (and p up to 11 for parameter order) checks
the generic construction. The experiments and the application use only p = 1 and p = 2
(experiments.optimizer_simulator_benchmark.DEPTHS); see docs/qaoa_circuit.md, section 1.
"""

import inspect
from types import SimpleNamespace

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Statevector

from atsp.core import PHNOM_PENH_MATRIX_PATH, TOY_MATRIX_PATH, load_matrix
from atsp.qaoa import circuit as circuit_module
from atsp.qaoa import qiskit_operator
from atsp.qaoa.circuit import (
    BASIS_GATES,
    BETA_NAME,
    GAMMA_NAME,
    LOGICAL,
    MEASURED,
    RESOURCE_SOURCES,
    TRANSPILE_OPTIMIZATION_LEVEL,
    TRANSPILE_SEED,
    TRANSPILED,
    bind_params,
    build_qaoa_ansatz,
    build_qaoa_circuit,
    check_reps,
    circuit_resources_with_gate_counts,
    cost_operator,
    has_measurements,
    join_params,
    measured_circuit,
    parameter_kind,
    qaoa_resource_report,
    resource_counts,
    split_params,
    transpile_to_basis,
    two_qubit_gate_count,
)
from atsp.qaoa.encoding import all_assignments, encode_tour
from atsp.qaoa.gradients import gate_parameter_map, parameter_shift_gradient
from atsp.qaoa.ising import calculate_ising_energy
from atsp.qaoa.optimizer import expected_energy
from atsp.qaoa.primitives import REFERENCE, make_estimator, make_sampler
from atsp.qaoa.qiskit_operator import (
    bits_to_basis_index,
    build_cost_hamiltonian,
    build_cost_hamiltonian_model,
    hamiltonian_scale,
)
from atsp.qaoa.solver import decode_counts, sample_counts

ATOL = 1e-9
BETAS = [0.37, 1.21, -0.52]
GAMMAS = [0.83, 2.45, 1.07]


@pytest.fixture(scope="module", params=["toy", "real"])
def case(request):
    toy = request.param == "toy"
    path, lam, scale = (
        (TOY_MATRIX_PATH, 20, 24.25)
        if toy
        else (PHNOM_PENH_MATRIX_PATH, 36.764375, 88.2045)
    )
    matrix = load_matrix(path)
    model = build_cost_hamiltonian_model(matrix, lam)
    energies = np.zeros(2**model.num_qubits)
    for bits in all_assignments(len(matrix)):
        energies[bits_to_basis_index(bits)] = calculate_ising_energy(bits, model.ising)
    return SimpleNamespace(
        matrix=matrix,
        n=len(matrix),
        lam=lam,
        model=model,
        qubits=model.num_qubits,
        scale=scale,
        energies=energies,
    )


@pytest.fixture(scope="module")
def toy():
    matrix = load_matrix(TOY_MATRIX_PATH)
    return build_cost_hamiltonian_model(matrix, 20)


def gate_signature(circuit: QuantumCircuit) -> tuple:
    """Gates, qubits, angle expressions (by parameter name) and global phase of a circuit.

    Two builds never compare equal with ==, because qaoa_ansatz creates new ParameterVector
    objects (new UUIDs) on every call; this compares what the circuit actually does.
    """
    gates = [
        (
            item.operation.name,
            tuple(circuit.find_bit(q).index for q in item.qubits),
            tuple(str(param) for param in item.operation.params),
        )
        for item in circuit.data
    ]
    return gates, str(circuit.global_phase)


def apply_mixer(state: np.ndarray, beta: float, num_qubits: int) -> np.ndarray:
    """exp(-i beta sum_q X_q): cos(beta)|k> - i sin(beta)|k with q flipped>, qubit by qubit."""
    states = np.arange(len(state))
    for q in range(num_qubits):
        state = np.cos(beta) * state - 1j * np.sin(beta) * state[states ^ (1 << q)]
    return state


def reference_state(case, betas, gammas) -> np.ndarray:
    """prod_l exp(-i beta_l H_B) exp(-i gamma_l H_C / s) |+>^n from the Ising energies."""
    size = 2**case.qubits
    state = np.full(size, 1 / np.sqrt(size), dtype=complex)
    for beta, gamma in zip(betas, gammas, strict=True):
        state = np.exp(-1j * gamma * case.energies / case.scale) * state
        state = apply_mixer(state, beta, case.qubits)
    return state


def layers_of(ansatz: QuantumCircuit) -> list[dict[str, list]]:
    """Split a bound logical ansatz into its layers: cost gates up to and including the
    mixer's RX block. Entries are (qubits, angle)."""
    layers, current = [], {"rz": [], "rzz": [], "rx": []}
    for item in ansatz.data:
        name = item.operation.name
        if name == "h":
            continue
        if name != "rx" and current["rx"]:  # first cost gate after a mixer: next layer
            layers.append(current)
            current = {"rz": [], "rzz": [], "rx": []}
        qubits = tuple(sorted(ansatz.find_bit(q).index for q in item.qubits))
        current[name].append((qubits, float(item.operation.params[0])))
    layers.append(current)
    return layers


# ------------------------------------------------------------------ Hamiltonian input


@pytest.mark.parametrize("reps", [1, 2, 3])
def test_cost_hamiltonian_and_sparse_pauli_op_give_the_same_circuit(case, reps):
    for build in (build_qaoa_ansatz, build_qaoa_circuit):
        from_model, scale_model = build(case.model, reps)
        from_op, scale_op = build(case.model.operator, reps)
        assert gate_signature(from_model) == gate_signature(from_op)
        assert scale_model == scale_op == pytest.approx(case.scale)


def test_cost_operator_is_the_unscaled_operator(case):
    assert cost_operator(case.model) is case.model.operator
    assert cost_operator(case.model.operator) is case.model.operator
    with pytest.raises(TypeError):
        cost_operator(case.matrix)
    with pytest.raises(TypeError):
        build_qaoa_circuit(case.matrix, 1)


def test_inputs_are_not_modified(case):
    before = case.model.operator.copy()
    build_qaoa_circuit(case.model, 2)
    qaoa_resource_report(case.model, 1)
    assert case.model.operator == before


# ------------------------------------------------------------------ scaling


def test_one_public_scaling_rule(case):
    op = case.model.operator
    expected = np.abs(case.model.operator_without_identity.coeffs).max()
    assert hamiltonian_scale(op) == pytest.approx(expected) == pytest.approx(case.scale)
    assert case.model.scale == hamiltonian_scale(op) == build_qaoa_circuit(op, 1)[1]
    # The identity (E0, larger than every other coefficient) never enters the scale.
    assert case.model.offset > case.scale
    assert hamiltonian_scale(op + SparsePauliOp("I" * case.qubits, 1e6)) == case.scale


def test_scaling_lives_in_qiskit_operator_only():
    """No private import and no second copy of the formula (and so no import cycle)."""
    assert "atsp.qaoa.circuit" not in inspect.getsource(qiskit_operator)
    assert not hasattr(circuit_module, "_scale_factor")
    assert circuit_module.hamiltonian_scale is qiskit_operator.hamiltonian_scale


def test_scale_rejects_an_operator_with_nothing_to_optimize():
    with pytest.raises(ValueError, match="nothing to optimize"):
        hamiltonian_scale(SparsePauliOp.from_list([("II", 3.0)]))


def test_scaling_the_hamiltonian_does_not_change_the_circuit(case):
    """H_C and 3 H_C differ only in units: the scale absorbs the factor exactly."""
    op = case.model.operator
    original, scale = build_qaoa_circuit(op, 2)
    tripled, tripled_scale = build_qaoa_circuit(op * 3, 2)
    assert tripled_scale == pytest.approx(3 * scale)
    x = join_params(original, BETAS[:2], GAMMAS[:2])
    a = Statevector(bind_params(original, x)).data
    b = Statevector(bind_params(tripled, x)).data
    assert abs(np.vdot(a, b)) == pytest.approx(1.0, abs=ATOL)


# ------------------------------------------------------------------ initial state


@pytest.mark.parametrize("reps", [1, 2, 3])
def test_initial_layer_is_one_hadamard_per_qubit(case, reps):
    ansatz, _ = build_qaoa_ansatz(case.model, reps)
    assert ansatz.num_qubits == case.qubits
    first = ansatz.data[: case.qubits]
    assert [item.operation.name for item in first] == ["h"] * case.qubits
    assert sorted(ansatz.find_bit(item.qubits[0]).index for item in first) == list(
        range(case.qubits)
    )
    assert ansatz.count_ops()["h"] == case.qubits  # only the initial layer


@pytest.mark.parametrize("reps", [1, 2, 3])
def test_zero_angles_prepare_the_uniform_superposition(case, reps):
    circuit, _ = build_qaoa_circuit(case.model, reps)
    state = Statevector(bind_params(circuit, np.zeros(2 * reps)))
    plus = Statevector.from_label("+" * case.qubits)
    assert state.equiv(plus)  # equal up to global phase
    assert expected_energy(
        circuit, np.zeros(2 * reps), case.model.operator
    ) == pytest.approx(case.model.offset)


def test_initial_state_does_not_depend_on_the_distance_matrix(case):
    """A different matrix of the same size gives the same |+>^n at zero angles."""
    other = case.matrix.T.copy()  # still a valid matrix, different directed costs
    other_circuit, _ = build_qaoa_circuit(build_cost_hamiltonian(other, case.lam), 1)
    circuit, _ = build_qaoa_circuit(case.model, 1)
    a = Statevector(bind_params(circuit, np.zeros(2)))
    b = Statevector(bind_params(other_circuit, np.zeros(2)))
    assert a.equiv(b)


# ------------------------------------------------------------------ cost unitary and mixer


def test_every_layer_uses_its_own_gamma_and_beta(case):
    """p = 3, layer by layer: RZ(2 gamma_l h_i / s), RZZ(2 gamma_l J_ij / s), RX(2 beta_l)."""
    ansatz, scale = build_qaoa_ansatz(case.model, 3)
    layers = layers_of(bind_params(ansatz, join_params(ansatz, BETAS, GAMMAS)))
    assert len(layers) == 3
    linear = {i: h for i, h in case.model.ising.linear.items() if h != 0}
    quadratic = {pair: j for pair, j in case.model.ising.quadratic.items() if j != 0}
    for layer, beta, gamma in zip(layers, BETAS, GAMMAS, strict=True):
        assert {q[0]: a for q, a in layer["rz"]} == pytest.approx(
            {i: 2 * gamma * h / scale for i, h in linear.items()}
        )
        assert dict(layer["rzz"]) == pytest.approx(
            {pair: 2 * gamma * j / scale for pair, j in quadratic.items()}
        )
        assert len(layer["rz"]) == len(linear) and len(layer["rzz"]) == len(quadratic)
        assert sorted(q[0] for q, _ in layer["rx"]) == list(range(case.qubits))
        assert {round(a, 12) for _, a in layer["rx"]} == {round(2 * beta, 12)}


@pytest.mark.parametrize("reps", [1, 2, 3])
def test_cost_gates_use_gamma_and_mixer_gates_use_beta(case, reps):
    ansatz, _ = build_qaoa_ansatz(case.model, reps)
    counts = ansatz.count_ops()
    assert counts["rx"] == reps * case.qubits
    for item in ansatz.data:
        kinds = (
            {parameter_kind(p) for p in item.operation.params[0].parameters}
            if (item.operation.params)
            else set()
        )
        if item.operation.name in ("rz", "rzz"):
            assert kinds == {GAMMA_NAME}
        elif item.operation.name == "rx":
            assert kinds == {BETA_NAME}


def test_identity_term_is_only_the_global_phase(case):
    """The logical ansatz carries exactly exp(-i gamma E0 / s) as its global phase."""
    ansatz, scale = build_qaoa_ansatz(case.model, 1)
    bound = bind_params(ansatz, join_params(ansatz, [0.4], [0.9]))
    assert float(bound.global_phase) % (2 * np.pi) == pytest.approx(
        (-0.9 * case.model.offset / scale) % (2 * np.pi)
    )


# ------------------------------------------------------------------ circuit equivalence


@pytest.mark.parametrize("reps", [1, 2, 3])
def test_state_matches_the_independent_reference(case, reps):
    betas, gammas = BETAS[:reps], GAMMAS[:reps]
    circuit, _ = build_qaoa_circuit(case.model, reps)
    state = Statevector(bind_params(circuit, join_params(circuit, betas, gammas)))
    expected = Statevector(reference_state(case, betas, gammas))
    assert state.equiv(expected)  # up to global phase
    assert abs(np.vdot(state.data, expected.data)) == pytest.approx(1.0, abs=ATOL)


# ------------------------------------------------------------------ energy


@pytest.mark.parametrize("reps", [1, 2, 3])
def test_estimator_energy_is_unscaled_with_the_offset_once(case, reps):
    betas, gammas = BETAS[:reps], GAMMAS[:reps]
    circuit, scale = build_qaoa_circuit(case.model, reps)
    params = join_params(circuit, betas, gammas)
    probabilities = np.abs(reference_state(case, betas, gammas)) ** 2
    exact = probabilities @ case.energies  # real cost units, E0 included once
    energy = expected_energy(circuit, params, cost_operator(case.model))
    assert energy == pytest.approx(exact)
    # The operator without identity misses exactly E0; the scaled one is exact / s.
    assert expected_energy(
        circuit, params, case.model.operator_without_identity
    ) == pytest.approx(exact - case.model.offset)
    assert expected_energy(
        circuit, params, case.model.operator / scale
    ) * scale == pytest.approx(exact)


def test_both_simulators_give_the_same_energy_for_a_cost_hamiltonian_circuit(toy):
    circuit, _ = build_qaoa_circuit(toy, 2)
    params = join_params(circuit, BETAS[:2], GAMMAS[:2])
    energies = [
        expected_energy(circuit, params, toy.operator, make_estimator(name))
        for name in ("aer", REFERENCE)
    ]
    assert energies[0] == pytest.approx(energies[1], abs=1e-9)


# ------------------------------------------------------------------ depth and parameters


@pytest.mark.parametrize("reps", [1, 2, 3, 4, 11])
def test_parameter_count_and_order(toy, reps):
    circuit, _ = build_qaoa_circuit(toy, reps)
    names = [p.name for p in circuit.parameters]
    assert circuit.num_parameters == 2 * reps
    # Numeric index order (beta[10] after beta[9]), betas first.
    assert names == [f"{BETA_NAME}[{k}]" for k in range(reps)] + [
        f"{GAMMA_NAME}[{k}]" for k in range(reps)
    ]
    betas, gammas = np.arange(reps) + 0.5, -np.arange(reps) - 0.5
    params = join_params(circuit, betas, gammas)
    assert params.tolist() == [*betas, *gammas]
    back = split_params(circuit, params)
    assert back[0].tolist() == betas.tolist() and back[1].tolist() == gammas.tolist()


@pytest.mark.parametrize("reps", [0, -1, 1.5, True, "2", None])
def test_invalid_depth_is_rejected(toy, reps):
    with pytest.raises(ValueError, match="reps"):
        check_reps(reps)
    with pytest.raises(ValueError, match="reps"):
        build_qaoa_circuit(toy, reps)


def test_check_reps_accepts_numpy_integers():
    assert check_reps(np.int64(2)) == 2


def test_bind_params(toy):
    circuit, _ = build_qaoa_circuit(toy, 2)
    params = join_params(circuit, BETAS[:2], GAMMAS[:2])
    bound = bind_params(circuit, params)
    assert bound.num_parameters == 0 and circuit.num_parameters == 4  # input unchanged
    by_name = circuit.assign_parameters(
        {p: v for p, v in zip(circuit.parameters, params, strict=True)}
    )
    assert Statevector(bound).equiv(Statevector(by_name))
    with pytest.raises(ValueError):
        bind_params(circuit, params[:3])


def test_gradient_follows_the_parameter_order_at_p3(toy):
    """Exact parameter-shift gradient of a p = 3 circuit, component k = d/d parameters[k]."""
    circuit, _ = build_qaoa_circuit(toy, 3)
    x = join_params(circuit, BETAS, GAMMAS)
    grad, _ = parameter_shift_gradient(
        gate_parameter_map(circuit), x, toy.operator, make_estimator(REFERENCE)
    )

    def energy(point):
        return (
            Statevector(bind_params(circuit, point))
            .expectation_value(toy.operator)
            .real
        )

    h = 1e-5
    reference = np.array(
        [(energy(x + h * e) - energy(x - h * e)) / (2 * h) for e in np.eye(len(x))]
    )
    assert np.abs(grad - reference).max() <= 1e-5 * max(1.0, np.abs(reference).max())


# ------------------------------------------------------------------ estimator vs sampler


@pytest.mark.parametrize("reps", [1, 2, 3])
def test_estimator_circuit_has_no_measurements(case, reps):
    circuit, _ = build_qaoa_circuit(case.model, reps)
    assert not has_measurements(circuit)
    assert circuit.num_clbits == 0
    assert "measure" not in circuit.count_ops()


def test_sampler_circuit_measures_every_qubit_into_its_own_bit(case):
    circuit, _ = build_qaoa_circuit(case.model, 1)
    measured = measured_circuit(circuit)
    assert has_measurements(measured)
    assert measured.num_clbits == case.qubits
    assert measured.count_ops()["measure"] == case.qubits
    pairs = [
        (
            measured.find_bit(item.qubits[0]).index,
            measured.find_bit(item.clbits[0]).index,
        )
        for item in measured.data
        if item.operation.name == "measure"
    ]
    assert sorted(pairs) == [(q, q) for q in range(case.qubits)]  # clbit k = qubit k
    assert not has_measurements(circuit)  # the estimator circuit is untouched
    with pytest.raises(ValueError, match="already has measurements"):
        measured_circuit(measured)


def test_known_bitstring_decodes_to_its_tour():
    """Prepare the optimal 5-location assignment, measure it, decode: 0-2-4-3-1-0."""
    matrix = load_matrix(PHNOM_PENH_MATRIX_PATH)
    tour = (2, 4, 3, 1)
    bits = encode_tour(tour, len(matrix))
    prepare = QuantumCircuit(len(bits))
    for qubit, bit in enumerate(bits):
        if bit:
            prepare.x(qubit)
    counts = (
        make_sampler(REFERENCE, 7)
        .run([measured_circuit(prepare)], shots=20)
        .result()[0]
        .data.meas.get_counts()
    )
    assert counts == {"0010010000011000": 20}  # qubit 15 first ... qubit 0 last
    (sample,) = decode_counts(counts, matrix)
    assert sample.valid and sample.tour == tour and sample.bits == tuple(bits)
    assert sample.cost == pytest.approx(44.085)


def test_sampled_qaoa_bitstrings_decode(toy):
    """sample_counts measures a copy of the estimator circuit; every string decodes."""
    circuit, _ = build_qaoa_circuit(toy, 1)
    params = join_params(circuit, [0.4], [0.9])
    counts = sample_counts(circuit, params, shots=256, seed=3, simulator=REFERENCE)
    assert sum(counts.values()) == 256 and not has_measurements(circuit)
    decoded = decode_counts(counts, load_matrix(TOY_MATRIX_PATH))
    assert all(len(s.bitstring) == toy.num_qubits for s in decoded)
    assert all((s.tour is None) == (not s.valid) for s in decoded)


# ------------------------------------------------------------------ resources


@pytest.mark.parametrize("reps", [1, 2, 3])
def test_resource_report(case, reps):
    report = qaoa_resource_report(case.model, reps)
    logical, transpiled, measured = (report[s] for s in RESOURCE_SOURCES)
    linear = sum(1 for h in case.model.ising.linear.values() if h != 0)
    quadratic = sum(1 for j in case.model.ising.quadratic.values() if j != 0)

    assert report["reps"] == reps and report["scale"] == pytest.approx(case.scale)
    assert report["transpilation"] == {
        "basis_gates": BASIS_GATES,
        "optimization_level": TRANSPILE_OPTIMIZATION_LEVEL,
        "seed_transpiler": TRANSPILE_SEED,
    }
    assert [r["source"] for r in (logical, transpiled, measured)] == [
        LOGICAL,
        TRANSPILED,
        MEASURED,
    ]
    for r in (logical, transpiled, measured):
        assert r["qubits"] == case.qubits and r["parameters"] == 2 * reps
        assert sum(r["gate_counts"].values()) == r["gates"]

    # Logical: H layer + per layer one RZ per h_i, one RZZ per J_ij, one RX per qubit.
    assert logical["gate_counts"] == {
        "h": case.qubits,
        "rz": reps * linear,
        "rzz": reps * quadratic,
        "rx": reps * case.qubits,
    }
    assert logical["two_qubit_gates"] == reps * quadratic
    # Transpiled: basis gates only, each RZZ -> 2 CX, no measurements.
    assert set(transpiled["gate_counts"]) <= set(BASIS_GATES)
    assert transpiled["two_qubit_gates"] == transpiled["gate_counts"]["cx"]
    assert transpiled["gate_counts"]["cx"] == 2 * reps * quadratic
    assert transpiled["measurements"] == 0 and transpiled["clbits"] == 0
    # Measured: the transpiled circuit plus one measurement per qubit.
    assert measured["measurements"] == measured["clbits"] == case.qubits
    assert measured["gates"] == transpiled["gates"] + case.qubits
    assert measured["depth"] == transpiled["depth"] + 1
    assert measured["two_qubit_gates"] == transpiled["two_qubit_gates"]
    assert "barrier" not in measured["gate_counts"]


def test_resource_counts_are_reproducible_and_match_the_circuit(toy):
    assert qaoa_resource_report(toy, 2) == qaoa_resource_report(toy, 2)
    circuit, _ = build_qaoa_circuit(toy, 2)
    counts = resource_counts(circuit, TRANSPILED)
    assert counts["depth"] == circuit.depth() and counts["gates"] == circuit.size()
    assert counts == qaoa_resource_report(toy, 2)[TRANSPILED]
    # The established keys used by run results, the API and the benchmark are unchanged.
    legacy = circuit_resources_with_gate_counts(circuit)
    assert set(legacy) == {"qubits", "depth", "gates", "gate_counts"}
    assert legacy["depth"] == counts["depth"] and legacy["gates"] == counts["gates"]
    with pytest.raises(ValueError, match="source"):
        resource_counts(circuit, "hardware")


def test_transpilation_is_deterministic(toy):
    ansatz, _ = build_qaoa_ansatz(toy, 2)
    assert transpile_to_basis(ansatz) == transpile_to_basis(ansatz)


def test_two_qubit_count_ignores_barriers():
    qc = QuantumCircuit(3)
    qc.cx(0, 1)
    qc.rzz(0.3, 1, 2)
    qc.barrier()
    qc.ccx(0, 1, 2)  # three qubits: not a two-qubit gate
    assert two_qubit_gate_count(qc) == 2
    assert two_qubit_gate_count(measured_circuit(qc)) == 2
