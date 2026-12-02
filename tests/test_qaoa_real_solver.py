"""Tests for the five-location QAOA run: optimizer reporting, measurement, decoding and the
penalty experiment (kept small: one 16-qubit evaluation takes about a second)."""

import csv
import json

import numpy as np
import pytest
from qiskit import QuantumCircuit
from scipy.optimize import OptimizeResult

from atsp.core import (
    PHNOM_PENH_MATRIX_PATH,
    TOY_MATRIX_PATH,
    all_tours,
    load_matrix,
    tour_cost,
)
from atsp.qaoa import real_experiment as experiment
from atsp.qaoa.circuit import build_qaoa_circuit
from atsp.qaoa.encoding import all_assignments, encode_tour, variable_index
from atsp.qaoa.optimizer import (
    CONVERGED,
    MAX_EVALUATIONS,
    OTHER_TERMINATION,
    classify_termination,
    expected_energy,
    optimize,
)
from atsp.qaoa.penalty import analyze_penalty
from atsp.qaoa.qiskit_operator import build_cost_hamiltonian
from atsp.qaoa.qubo_builder import build_qubo, calculate_qubo_energy
from atsp.qaoa.solver import decode_counts, run_qaoa, sample_counts

N = 5
LAMBDA = 36.764375
BEST_TOUR = (2, 4, 3, 1)


@pytest.fixture(scope="module")
def real() -> np.ndarray:
    return load_matrix(PHNOM_PENH_MATRIX_PATH)


@pytest.fixture(scope="module")
def toy() -> np.ndarray:
    return load_matrix(TOY_MATRIX_PATH)


@pytest.fixture(scope="module")
def toy_op(toy):
    return build_cost_hamiltonian(toy, 20)


@pytest.fixture(scope="module")
def toy_circuit(toy_op):
    return build_qaoa_circuit(toy_op, 1)[0]


# ------------------------------------------------------------ explicit penalty


def test_real_hamiltonian_needs_explicit_penalty(real, toy):
    with pytest.raises(ValueError, match="explicitly"):
        build_cost_hamiltonian(real)
    with pytest.raises(ValueError, match="explicit"):
        run_qaoa(real, None, reps=1, restarts=1, shots=1)
    assert build_cost_hamiltonian(toy) == build_cost_hamiltonian(
        toy, 20
    )  # toy unchanged


# ---------------------------------------------------------- optimizer reporting


def test_converged_run_is_reported(toy_op, toy_circuit):
    result = optimize(toy_circuit, toy_op, restarts=1, maxiter=500, seed=0)
    run = result.best_run
    assert run.termination == CONVERGED
    assert run.success and run.status == 0 and run.message
    assert run.nfev == len(result.energy_history[0]) < 500


def test_evaluation_limit_is_not_reported_as_converged(toy_op, toy_circuit):
    result = optimize(toy_circuit, toy_op, restarts=2, maxiter=8, seed=0)
    assert len(result.runs) == 2
    for k, run in enumerate(result.runs):
        assert run.termination == MAX_EVALUATIONS
        assert not run.success
        assert run.nfev == len(result.energy_history[k]) == 8
        assert "MAXFUN" in run.message
        assert run.initial_energy == result.energy_history[k][0]
        start = expected_energy(toy_circuit, run.initial_params, toy_op)
        assert run.initial_energy == pytest.approx(start)
        final = expected_energy(toy_circuit, run.params, toy_op)
        assert run.energy == pytest.approx(final)
    assert result.best_energy == min(run.energy for run in result.runs)
    assert np.array_equal(result.best_run.params, result.best_params)


@pytest.mark.parametrize(
    "success, nfev, history, expected",
    [
        (True, 20, [2.0, 1.0], CONVERGED),
        (False, 50, [2.0, 1.0], MAX_EVALUATIONS),
        (False, 20, [2.0, 1.0], OTHER_TERMINATION),
        (True, 20, [2.0, np.nan], OTHER_TERMINATION),
    ],
)
def test_classify_termination(success, nfev, history, expected):
    result = OptimizeResult(success=success, nfev=nfev)
    assert classify_termination(result, 50, history) == expected


def test_configurable_initial_point(toy_op, toy_circuit):
    result = optimize(
        toy_circuit,
        toy_op,
        restarts=2,
        maxiter=5,
        seed=0,
        initial_betas=[0.3],
        initial_gammas=[0.7],
    )
    assert result.runs[0].initial_params.tolist() == [0.3, 0.7]
    assert result.runs[1].initial_params.tolist() != [0.3, 0.7]
    with pytest.raises(ValueError, match="both"):
        optimize(toy_circuit, toy_op, initial_betas=[0.3])
    with pytest.raises(ValueError):
        optimize(toy_circuit, toy_op, initial_betas=[0.3, 0.1], initial_gammas=[0.7])


def check_report(run, matrix, lam, reps, qubits):
    report = run.report()
    json.dumps(report)  # JSON-friendly
    assert report["qubits"] == qubits
    assert report["p"] == reps == len(report["betas"]) == len(report["gammas"])
    assert report["penalty_weight"] == lam
    assert report["circuit_depth"] == run.circuit.depth()
    assert report["scale"] == run.scale
    assert report["optimizer"] == "COBYLA"
    for key in ("success", "status", "message", "termination", "nfev"):
        assert report[key] == getattr(run.optimization.best_run, key)
    assert report["physical_gammas"] == pytest.approx(
        [g / run.scale for g in report["gammas"]]
    )
    assert report["normalized_final_energy"] * run.scale == pytest.approx(
        report["final_energy"]
    )
    assert report["final_energy"] == pytest.approx(
        expected_energy(run.circuit, run.optimization.best_params, run.cost_op)
    )
    for s in run.decoded:
        assert (s.tour is not None) == (s.cost is not None) == s.valid
        if s.valid:
            assert s.cost == tour_cost(s.tour, matrix)


def test_toy_report(toy):
    run = run_qaoa(toy, 20, reps=2, restarts=2, shots=200, seed=1, maxiter=12)
    check_report(run, toy, 20, 2, 9)


@pytest.mark.parametrize("reps", [1, 2])
def test_real_end_to_end(real, reps):
    """The full 16-qubit pipeline runs; sampling the optimum is NOT required."""
    run = run_qaoa(real, LAMBDA, reps=reps, restarts=1, shots=512, seed=0, maxiter=6)
    check_report(run, real, LAMBDA, reps, 16)
    assert len(run.cost_op) == 101
    assert run.scale == pytest.approx(88.2045)
    assert run.report()["termination"] == MAX_EVALUATIONS
    assert sum(run.counts.values()) == run.metrics["shots"] == 512
    assert run.metrics["optimal_tour"] == BEST_TOUR
    assert run.metrics["optimal_cost"] == pytest.approx(44.085)
    if run.metrics["best_cost"] is not None:
        assert run.metrics["best_cost"] >= 44.085 - 1e-9


# ------------------------------------------------------ measurement and decoding


def displayed(bits) -> str:
    """As Qiskit prints it: qubit 0 rightmost."""
    return "".join(str(bit) for bit in reversed(bits))


@pytest.mark.parametrize("tour", all_tours(N))
def test_every_tour_decodes_with_its_distance(tour, real):
    [s] = decode_counts({displayed(encode_tour(tour, N)): 3}, real)
    assert s.valid and s.tour == tour and s.count == 3
    assert s.cost == tour_cost(tour, real)


def test_unreversed_optimum_would_be_another_valid_tour(real):
    """The trap: a bit-order bug gives a plausible route instead of an error."""
    optimum = encode_tour(BEST_TOUR, N)
    [right] = decode_counts({displayed(optimum): 1}, real)
    [wrong] = decode_counts({"".join(map(str, optimum)): 1}, real)
    assert (right.tour, right.cost) == (BEST_TOUR, pytest.approx(44.085))
    assert (wrong.tour, wrong.cost) == ((4, 2, 1, 3), pytest.approx(55.147))


def test_measured_circuit_round_trip(real):
    bits = encode_tour(BEST_TOUR, N)
    circuit = QuantumCircuit(16)
    circuit.x([k for k, bit in enumerate(bits) if bit])
    counts = sample_counts(circuit, np.zeros(0), shots=20, seed=0)
    assert counts == {"0010010000011000": 20}
    [s] = decode_counts(counts, real)
    assert (s.bits, s.tour) == (bits, BEST_TOUR)


@pytest.mark.parametrize(
    "ones",
    [
        [],
        [(1, 0), (2, 1), (3, 2)],
        [(1, 0), (1, 1), (2, 2), (3, 3)],
        [(1, 0), (2, 1), (3, 2), (4, 2)],
        [(1, 0), (2, 0), (3, 1), (4, 2)],
    ],
    ids=[
        "empty",
        "missing-city",
        "duplicate-city",
        "empty-position",
        "shared-position",
    ],
)
def test_invalid_measurements_are_never_scored(ones, real):
    bits = [0] * 16
    for city, position in ones:
        bits[variable_index(city, position, N)] = 1
    [s] = decode_counts({displayed(bits): 5}, real)
    assert not s.valid and s.tour is None and s.cost is None


# -------------------------------------------------------------------- experiment


@pytest.mark.parametrize("name", ["toy", "real"])
def test_diagonal_energies_match_qubo(name, request):
    matrix = request.getfixturevalue(name)
    n, lam = len(matrix), 25.0
    energies = experiment.diagonal_energies(build_cost_hamiltonian(matrix, lam))
    qubo = build_qubo(matrix, lam)
    for bits in all_assignments(n)[:: 1 if n == 4 else 97]:
        k = sum(bit << i for i, bit in enumerate(bits))
        assert energies[k] == pytest.approx(calculate_qubo_energy(bits, qubo), abs=1e-9)


@pytest.mark.parametrize("lam", [20.0, 22.0, 25.0, 28.0, 32.0, LAMBDA])
def test_every_tested_lambda_is_feasible(lam, real):
    analysis = analyze_penalty(real)
    row = experiment.verify_energy_spectrum(
        build_cost_hamiltonian(real, lam), real, analysis, lam
    )
    assert row["min_valid_energy"] == pytest.approx(44.085)
    assert row["max_valid_energy"] == pytest.approx(58.823)
    assert row["all_valid_below_invalid"]
    assert row["above_sufficient_bound"] == (lam > 29.4115)


def test_too_small_lambda_is_rejected(real):
    with pytest.raises(ValueError, match="ground state"):
        experiment.verify_energy_spectrum(
            build_cost_hamiltonian(real, 10.0), real, analyze_penalty(real), 10.0
        )


def test_uniform_baseline_values():
    b = experiment.uniform_baseline(24, 1, 65_536, 4096)
    assert b["expected_valid_samples"] == 1.5
    assert b["expected_optimal_samples"] == 0.0625
    assert b["p_at_least_one_valid"] == pytest.approx(
        -np.expm1(4096 * np.log1p(-24 / 65_536))
    )
    assert b["p_at_least_one_optimal"] == pytest.approx(
        -np.expm1(4096 * np.log1p(-1 / 65_536))
    )


def test_sampled_baseline_is_reproducible(real):
    first = experiment.sampled_uniform_baseline(real, 4096, seed=3)
    assert first == experiment.sampled_uniform_baseline(real, 4096, seed=3)
    assert 0 <= first["optimal_samples"] <= first["valid_samples"] <= 4096


def test_select_lambdas_uses_rank_sum():
    def row(lam, valid, optimal, progress):
        return {
            "lambda": lam,
            "mean_exact_p_valid": valid,
            "mean_exact_p_optimal": optimal,
            "mean_energy_progress": progress,
        }

    rows = [row(1.0, 0.1, 0.1, 0.1), row(2.0, 0.3, 0.3, 0.2), row(3.0, 0.2, 0.2, 0.3)]
    assert experiment.select_lambdas(rows) == [2.0, 3.0]


def test_experiment_writes_files_and_never_overwrites(toy, tmp_path):
    screening = experiment.Stage("screening", 1, (0, 1), 1, 6, 128)
    follow_up = experiment.Stage("follow_up", 2, (0,), 1, 6, 128)
    rows = experiment.run_experiment(toy, tmp_path, (12.0, 20.0), screening, follow_up)
    assert len(rows) == 3 * 2 + 2 * 1  # two lambdas + the candidate, then the best two
    assert {p.name for p in tmp_path.iterdir()} == set(experiment.FILENAMES.values())

    with (tmp_path / "qaoa_runs.csv").open(encoding="utf-8", newline="") as file:
        saved = list(csv.DictReader(file))
    assert len(saved) == len(rows)
    for row, text in zip(rows, saved):
        assert float(text["final_energy"]) == row["final_energy"]
        assert int(text["valid_samples"]) + int(text["invalid_samples"]) == 128
        assert text["termination"] == MAX_EVALUATIONS
        assert float(text["scale"]) > 0 and json.loads(text["betas"])
    best = json.loads((tmp_path / "best_runs.json").read_text(encoding="utf-8"))
    assert set(best) == {"selected_lambdas", "screening", "follow_up"}

    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    with pytest.raises(FileExistsError, match="overwrite"):
        experiment.run_experiment(toy, tmp_path, (12.0,), screening, follow_up)
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}
