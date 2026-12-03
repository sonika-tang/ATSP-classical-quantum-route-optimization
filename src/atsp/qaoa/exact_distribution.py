"""The exact measurement distribution of a QAOA state over the valid tours.

A simulator can return the final statevector, so the probability of every measurement outcome
is known exactly, without shot noise. This module reads those probabilities for the (n-1)!
valid tours and derives the solution-quality numbers used by the v2 benchmark:

    P(valid)                     probability that one shot is a valid tour
    P(optimal)                   probability that one shot is an optimal tour (ties all count)
    E[d | valid]                 expected distance of a shot, given that it is a valid tour
    P_S(any valid)               1 - (1 - P(valid))^S: S shots contain at least one valid tour
    P_S(optimum found)           1 - (1 - P(optimal))^S
    E[best-of-S gap | a valid]   expected optimality gap of the best valid tour among S shots

The P_S numbers are what an S-shot run would see on average; they are computed, not sampled,
so they are free of sampling noise and never saturate the way "the best sampled route" does.

Everything here is available in simulation only. A real quantum computer returns samples, not
amplitudes; the benchmark reports these numbers as simulation evidence, never as hardware
results.

Bit order: tour -> assignment (encoding.encode_tour) -> basis index (qubit k is bit k,
qiskit_operator.bits_to_basis_index). The estimator circuit of circuit.build_qaoa_circuit is
transpiled without a coupling map, so qubit k of the circuit is variable k.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from atsp.core import Tour, all_tours, tour_cost
from atsp.qaoa.circuit import check_params
from atsp.qaoa.encoding import encode_tour, num_variables
from atsp.qaoa.qiskit_operator import bits_to_basis_index

OPTIMUM_RTOL = 1e-9  # tours within this relative tolerance of the minimum are optimal


def _no_success_probability(p: float, shots: int) -> float:
    """(1 - p)^shots, accurate for tiny p."""
    if shots < 0:
        raise ValueError(f"shots must be >= 0, got {shots}.")
    p = min(max(float(p), 0.0), 1.0)
    if p == 1.0:
        return 0.0 if shots > 0 else 1.0
    return float(np.exp(shots * np.log1p(-p)))


@dataclass(frozen=True)
class ExactDistribution:
    """Exact probabilities of the valid tours of one state (or of a baseline)."""

    tours: tuple[Tour, ...]  # all (n-1)! tours, core.all_tours order
    costs: np.ndarray  # tour_cost of each tour (km)
    probabilities: np.ndarray  # probability of measuring each tour's assignment
    num_qubits: int

    def __post_init__(self):
        if not (len(self.tours) == len(self.costs) == len(self.probabilities)):
            raise ValueError(
                "tours, costs and probabilities must have the same length."
            )
        if np.any(np.asarray(self.probabilities) < -1e-12):
            raise ValueError("Probabilities must be non-negative.")

    # ------------------------------------------------------------- the optimum

    @property
    def optimal_cost(self) -> float:
        return float(np.min(self.costs))

    @property
    def optimal_mask(self) -> np.ndarray:
        return np.isclose(self.costs, self.optimal_cost, rtol=OPTIMUM_RTOL, atol=0.0)

    @property
    def num_optimal_tours(self) -> int:
        return int(self.optimal_mask.sum())

    # ------------------------------------------------------- one-shot numbers

    @property
    def p_valid(self) -> float:
        return float(np.sum(self.probabilities))

    @property
    def p_optimal(self) -> float:
        return float(np.sum(self.probabilities[self.optimal_mask]))

    @property
    def conditional_mean_distance(self) -> float | None:
        """E[d | valid]; None if no valid tour has non-zero probability."""
        total = self.p_valid
        if total <= 0:
            return None
        return float(self.probabilities @ self.costs / total)

    @property
    def conditional_distance_ratio(self) -> float | None:
        """E[d | valid] / optimum (1 = every valid shot is optimal)."""
        mean = self.conditional_mean_distance
        return None if mean is None else mean / self.optimal_cost

    # ---------------------------------------------- comparison with guessing

    @property
    def uniform_p_valid(self) -> float:
        """P(valid) of uniform random bitstrings (the |+>^n state): (n-1)! / 2^qubits."""
        return len(self.tours) / 2**self.num_qubits

    @property
    def uniform_p_optimal(self) -> float:
        return self.num_optimal_tours / 2**self.num_qubits

    @property
    def valid_enrichment(self) -> float:
        """P(valid) / uniform P(valid); 1 = no better than random guessing."""
        return self.p_valid / self.uniform_p_valid

    @property
    def optimal_enrichment(self) -> float:
        """P(optimal) / uniform P(optimal); 1 = no better than random guessing."""
        return self.p_optimal / self.uniform_p_optimal

    # ------------------------------------------------------- S-shot numbers

    def p_any_valid(self, shots: int) -> float:
        """Probability that `shots` shots contain at least one valid tour."""
        return 1.0 - _no_success_probability(self.p_valid, shots)

    def p_optimum_found(self, shots: int) -> float:
        """Probability that `shots` shots contain at least one optimal tour."""
        return 1.0 - _no_success_probability(self.p_optimal, shots)

    def expected_best_distance(self, shots: int) -> float | None:
        """E[distance of the best valid tour among `shots` shots | at least one is valid].

        With the distinct costs c_1 < c_2 < ... and F_k = P(one shot has cost <= c_k):
        P(best = c_k) = (1 - F_{k-1})^S - (1 - F_k)^S. None if no valid tour can be measured.
        """
        found = self.p_any_valid(shots)
        if found <= 0:
            return None
        levels = np.unique(self.costs)
        cumulative = 0.0
        previous_miss = 1.0  # (1 - F_0)^S
        expected = 0.0
        for level in levels:
            cumulative += float(self.probabilities[self.costs == level].sum())
            miss = _no_success_probability(min(cumulative, 1.0), shots)
            expected += float(level) * (previous_miss - miss)
            previous_miss = miss
        return expected / found

    def expected_best_gap_percent(self, shots: int) -> float | None:
        """Optimality gap (%) of expected_best_distance; None if no valid tour is possible."""
        best = self.expected_best_distance(shots)
        if best is None:
            return None
        return (best - self.optimal_cost) / self.optimal_cost * 100

    # ------------------------------------------------------------ serialization

    def summary(self, shots: Sequence[int] = ()) -> dict:
        """JSON-friendly numbers (the per-tour probabilities included, in tours order)."""
        return {
            "p_valid": self.p_valid,
            "p_optimal": self.p_optimal,
            "conditional_mean_distance_km": self.conditional_mean_distance,
            "conditional_distance_ratio": self.conditional_distance_ratio,
            "valid_enrichment": self.valid_enrichment,
            "optimal_enrichment": self.optimal_enrichment,
            "uniform_p_valid": self.uniform_p_valid,
            "uniform_p_optimal": self.uniform_p_optimal,
            "num_optimal_tours": self.num_optimal_tours,
            "per_shot_budget": {
                str(s): {
                    "p_any_valid": self.p_any_valid(s),
                    "p_optimum_found": self.p_optimum_found(s),
                    "expected_best_gap_percent": self.expected_best_gap_percent(s),
                }
                for s in shots
            },
            "tour_probabilities": [float(p) for p in self.probabilities],
        }


def tour_table(matrix: np.ndarray) -> tuple[tuple[Tour, ...], np.ndarray, np.ndarray]:
    """(tours, costs, basis indices of their assignments) for a matrix."""
    n = len(matrix)
    tours = tuple(all_tours(n))
    costs = np.array([tour_cost(tour, matrix) for tour in tours])
    indices = np.array([bits_to_basis_index(encode_tour(tour, n)) for tour in tours])
    return tours, costs, indices


def from_probabilities(
    probabilities: np.ndarray, matrix: np.ndarray
) -> ExactDistribution:
    """ExactDistribution from the full 2^qubits probability vector of a state."""
    matrix = np.asarray(matrix, dtype=float)
    probabilities = np.asarray(probabilities, dtype=float)
    qubits = num_variables(len(matrix))
    if probabilities.shape != (2**qubits,):
        raise ValueError(
            f"Expected {2**qubits} probabilities for {qubits} qubits, "
            f"got shape {probabilities.shape}."
        )
    tours, costs, indices = tour_table(matrix)
    return ExactDistribution(tours, costs, probabilities[indices], qubits)


def exact_distribution(
    circuit: QuantumCircuit, params: np.ndarray, matrix: np.ndarray
) -> ExactDistribution:
    """The exact tour distribution of `circuit` (the estimator circuit, no measurements)
    at `params` (circuit.parameters order)."""
    params = check_params(circuit, params)
    state = Statevector(circuit.assign_parameters(params))
    return from_probabilities(state.probabilities(), matrix)


def uniform_distribution(matrix: np.ndarray) -> ExactDistribution:
    """The random-guessing baseline: every bitstring equally likely."""
    matrix = np.asarray(matrix, dtype=float)
    qubits = num_variables(len(matrix))
    tours, costs, _ = tour_table(matrix)
    return ExactDistribution(tours, costs, np.full(len(tours), 2.0**-qubits), qubits)
