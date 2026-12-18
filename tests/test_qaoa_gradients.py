"""Gradient of the QAOA objective (gradients.py), validated against an INDEPENDENT reference:
central differences of the exact energy computed with qiskit.quantum_info.Statevector (no
estimator, no gate unrolling) on the toy (9 qubits, p = 1, 2) and the real matrix (16 qubits).

Tolerance: the reference itself has truncation error ~ h^2 |E'''| / 6 with h = 1e-5, i.e. about
1e-7 to 1e-6 here (|E| ~ 1e2-1e3), so agreement is required to 1e-6 of the largest component.
"""

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.quantum_info import SparsePauliOp, Statevector

from atsp.core import PHNOM_PENH_MATRIX_PATH, TOY_MATRIX_PATH, load_matrix
from atsp.qaoa.circuit import build_qaoa_circuit, split_params
from atsp.qaoa.gradients import (
    finite_difference_gradient,
    gate_parameter_map,
    parameter_shift_gradient,
)
from atsp.qaoa.primitives import AER, REFERENCE, make_estimator
from atsp.qaoa.qiskit_operator import build_cost_hamiltonian

H = 1e-5


def exact_energy(circuit, op, x):
    return Statevector(circuit.assign_parameters(x)).expectation_value(op).real


def central_difference(circuit, op, x, k, h=H):
    e = np.eye(len(x))[k]
    return (
        exact_energy(circuit, op, x + h * e) - exact_energy(circuit, op, x - h * e)
    ) / (2 * h)


CASES = {
    ("toy", 1): (TOY_MATRIX_PATH, 20.0),
    ("toy", 2): (TOY_MATRIX_PATH, 20.0),
    ("real", 1): (PHNOM_PENH_MATRIX_PATH, 36.764375),
}


@pytest.fixture(scope="module", params=list(CASES), ids=lambda c: f"{c[0]}-p{c[1]}")
def case(request):
    """(op, circuit, x, gate map, Aer parameter-shift gradient, executions, reference)."""
    path, lam = CASES[request.param]
    op = build_cost_hamiltonian(load_matrix(path), lam)
    circuit, _ = build_qaoa_circuit(op, request.param[1])
    x = np.random.default_rng(3).uniform(0, 2, circuit.num_parameters)
    gate_map = gate_parameter_map(circuit)
    grad, executions = parameter_shift_gradient(gate_map, x, op, make_estimator(AER))
    reference = np.array([central_difference(circuit, op, x, k) for k in range(len(x))])
    return op, circuit, x, gate_map, grad, executions, reference


def test_gate_map_reproduces_the_energy(case):
    op, circuit, x, gate_map, *_ = case
    assert gate_map.jacobian.shape == (gate_map.num_gates, circuit.num_parameters)
    assert gate_map.circuit.num_parameters == gate_map.num_gates
    assert exact_energy(gate_map.circuit, op, gate_map.gate_angles(x)) == pytest.approx(
        exact_energy(circuit, op, x), abs=1e-9
    )
    # every gate angle depends on exactly one beta or gamma
    assert np.all(np.count_nonzero(gate_map.jacobian, axis=1) == 1)


def test_parameter_shift_matches_the_independent_reference(case):
    _, circuit, _, gate_map, grad, executions, reference = case
    assert grad.shape == (circuit.num_parameters,)
    assert np.isfinite(grad).all()
    assert executions == 2 * gate_map.num_gates
    assert np.abs(grad - reference).max() <= 1e-6 * max(1.0, np.abs(reference).max())


def test_naive_shared_parameter_shift_is_wrong(case):
    """Shifting a whole beta or gamma by +-pi/2 is NOT a valid gradient: the parameter drives
    many gates with different coefficients."""
    op, circuit, x, *_, reference = case
    # [E(x + pi/2 e_k) - E(x - pi/2 e_k)] / 2
    naive = np.array(
        [
            central_difference(circuit, op, x, k, h=np.pi / 2) * np.pi / 2
            for k in range(len(x))
        ]
    )
    assert np.abs(naive - reference).max() > 1.0


def test_gradient_order_matches_circuit_parameters(case):
    """Component k is dE/d(circuit.parameters[k]): betas first, then gammas."""
    _, circuit, _, _, grad, _, reference = case
    betas, gammas = split_params(circuit, grad)
    ref_betas, ref_gammas = split_params(circuit, reference)
    tol = 1e-6 * max(1.0, np.abs(reference).max())
    assert len(betas) == len(gammas) == circuit.num_parameters // 2
    assert np.abs(betas - ref_betas).max() <= tol
    assert np.abs(gammas - ref_gammas).max() <= tol


def test_small_step_along_minus_gradient_lowers_the_energy(case):
    op, circuit, x, _, grad, *_ = case
    step = 1e-4 / np.linalg.norm(grad)
    before = exact_energy(circuit, op, x)
    after = exact_energy(circuit, op, x - step * grad)
    # first-order prediction: E decreases by step * |g|^2
    assert after < before
    assert before - after == pytest.approx(step * grad @ grad, rel=1e-3)


def test_finite_difference_gradient_is_close_but_approximate(case):
    op, circuit, x, _, exact, *_ = case

    def energies(points):
        return np.array([exact_energy(circuit, op, point) for point in points])

    estimate, evaluations = finite_difference_gradient(energies, x, 1e-4)
    assert evaluations == 2 * circuit.num_parameters
    assert np.abs(estimate - exact).max() <= 1e-4 * max(1.0, np.abs(exact).max())


@pytest.mark.parametrize("p", [1, 2])
def test_both_simulators_give_the_same_exact_gradient(p):
    """Toy only: on 16 qubits the reference estimator needs ~0.9 s per shifted circuit (232 of
    them); Aer's 16-qubit gradient is checked against the independent reference above."""
    op = build_cost_hamiltonian(load_matrix(TOY_MATRIX_PATH), 20.0)
    circuit, _ = build_qaoa_circuit(op, p)
    x = np.random.default_rng(3).uniform(0, 2, circuit.num_parameters)
    gate_map = gate_parameter_map(circuit)
    aer, _ = parameter_shift_gradient(gate_map, x, op, make_estimator(AER))
    ref, _ = parameter_shift_gradient(gate_map, x, op, make_estimator(REFERENCE))
    assert np.abs(aer - ref).max() <= 1e-8 * max(1.0, np.abs(ref).max())


def test_unsupported_gates_are_rejected():
    theta = Parameter("θ")
    circuit = QuantumCircuit(1)
    circuit.u(theta, 0, 0, 0)  # U has three angles: no single-generator shift rule
    with pytest.raises(ValueError, match="parameter-shift"):
        gate_parameter_map(circuit)
    nonlinear = QuantumCircuit(1)
    nonlinear.rz(theta * theta, 0)
    with pytest.raises(ValueError, match="not linear"):
        gate_parameter_map(nonlinear)


def test_shift_rule_on_a_single_gate_is_exact():
    """Sanity check of the rule itself: d<Z>/dt for RY(t)|0> is -sin(t)."""
    t = Parameter("t")
    circuit = QuantumCircuit(1)
    circuit.ry(t, 0)
    grad, _ = parameter_shift_gradient(
        gate_parameter_map(circuit),
        np.array([0.7]),
        SparsePauliOp("Z"),
        make_estimator(REFERENCE),
    )
    assert grad[0] == pytest.approx(-np.sin(0.7), abs=1e-12)
