# Milestone 4: the five-location (16-qubit) cost Hamiltonian

Milestones 1–3 built and validated the cost Hamiltonian of the four-location toy problem
(9 qubits). This milestone applies the **same functions** to the real Phnom Penh matrix and
validates the resulting 16-qubit `SparsePauliOp` on all 65,536 assignments.

> **Later implementation changes (QAOA cleanup).** The mathematics and every number in this
> milestone are unchanged. Only names and locations moved:
> `hamiltonian.py` became `qubo_builder.py` (the old module name has since been retired);
> `build_cost_hamiltonian` lives in
> `qiskit_operator.py`; `PenaltyAnalysis.lower_bound` / `.candidate` are now
> `penalty_weight_bound` / `suggested_penalty_weight` (the old names still work, with a
> deprecation warning). See [`qaoa_api_migration.md`](qaoa_api_migration.md).

## 1. Why move from four to five locations

The toy matrix is invented: 6 tours, small integers, and an optimum whose bitstring is a
palindrome. The real instance has measured road distances, 24 tours and asymmetric non-integer
costs, so it tests the general formulas rather than the toy values. It is also the last size
that can still be checked exhaustively: 16 variables give 65,536 assignments, while six
locations would give 2²⁵ ≈ 33.5 million.

## 2. Locations and distances

`data/phnom_penh_matrix.csv` (OSRM driving distance, **km**), used unchanged. Location 0 is the
fixed start and end. Rows are origins and columns are destinations.

| from \ to | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| **0** CADT - Innovation Center | 0 | 12.127 | 17.362 | 13.141 | 16.854 |
| **1** AEON Mall Sen Sok City | 12.425 | 0 | 12.136 | 7.715 | 8.847 |
| **2** Chip Mong 271 Mega Mall | 18.170 | 12.831 | 0 | 7.077 | 4.071 |
| **3** National Olympic Stadium | 13.912 | 7.479 | 6.305 | 0 | 2.804 |
| **4** Toul Tompong Market | 16.986 | 8.844 | 3.835 | 2.748 | 0 |

## 3. Sixteen variables and their order

With n = N − 1 = 4 non-start cities there are n² = 16 variables: x[i, t] = 1 if city i is
visited at position t. The order is city-major, as in the toy problem:

```text
index = (city - 1) * 4 + position        city 1..4, position 0..3 (zero-based)

index : 0 1 2 3 | 4 5 6 7 | 8 9 10 11 | 12 13 14 15
city  :    1    |    2    |     3     |      4
```

Example: tour (2, 4, 3, 1) sets x[2,0], x[4,1], x[3,2], x[1,3], that is indices 4, 13, 10, 3:
`(0,0,0,1, 1,0,0,0, 0,0,1,0, 0,1,0,0)`.

**What had to be generalized.** `encoding.py`, `objective.py`, `constraints.py`, `qubo.py`,
`ising.py` and `qiskit_operator.py` were already written for any number of locations and were
not changed. The encoding functions default to 4 locations, so the real instance passes
`num_cities=5`. Forgetting it raises an error (wrong length) instead of giving a wrong answer.

## 4. Route cost

$$
C(x)=\sum_i d_{0i}\,x_{i,0}+\sum_{t=0}^{n-2}\sum_{i\neq j} d_{ij}\,x_{i,t}\,x_{j,t+1}+\sum_i d_{i0}\,x_{i,n-1}
$$

Distances are directed: "i at t, j at t+1" uses d[i][j]. For n = 4 there are 4 first-edge and
4 last-edge linear terms (8 in total) and 3 × 12 = 36 transition terms. The test writes these
coefficients out independently and compares them with `route_cost_qubo`.

## 5. Assignment penalties

$$
P_{\text{position}}=\sum_t\Big(\sum_i x_{i,t}-1\Big)^2,\qquad
P_{\text{city}}=\sum_i\Big(\sum_t x_{i,t}-1\Big)^2
$$

$$
Q(x)=C(x)+\lambda\,\big(P_{\text{position}}+P_{\text{city}}\big)
$$

## 6. QUBO expansion for n = 4

Each one-hot group gives 1 − Σxₖ + 2Σxₖxₗ. Four position groups and four city groups give:

| Part | Coefficient | Count |
|---|---|---:|
| Constant | 8λ | 1 |
| Penalty linear | −2λ on every variable | 16 |
| Same position | +2λ | 24 pairs |
| Same city | +2λ | 24 pairs |
| Transitions | d[i][j] | 36 pairs |

The 36 transition pairs do not overlap the 48 constraint pairs, so the QUBO has
**16 linear and 84 quadratic terms**.

## 7. Penalty weight

`penalty.analyze_penalty(matrix)` evaluates the 24 valid tours of the current matrix and uses the
proven constant P_min = 2 (below). It does **not** enumerate the 65,536 assignments: that took
about 1.4 s per call and was repeated on every QAOA request; the closed form takes about 0.3 ms
and gives bit-for-bit the same numbers (`exhaustive_min_invalid_penalty` keeps the enumeration
for the tests only).

    λ = 1.25 × C_max / P_min = 1.25 × C_max / 2,   C_max = max over the 24 tours of the matrix

| Quantity | Value |
|---|---:|
| C_min (cheapest valid tour) | 44.085 km |
| C_max (most expensive valid tour) | 58.823 km |
| P_min (smallest penalty of an invalid assignment) | 2 |
| Strict sufficient bound C_max / P_min | **λ > 29.4115** |
| Suggested penalty weight (provisional), 1.25 × bound | **λ = 36.764375** |

**Why the bound works.** All distances are non-negative, so C(x) ≥ 0 for every x. An invalid x
has Q(x) ≥ λP_min. A valid x has no penalty, so Q(x) = C(x) ≤ C_max. If λP_min > C_max, every
invalid assignment is above every valid one.

**Why P_min is 2 and not 1, for every matrix.** Write R_i for the number of positions given to city
i and K_t for the number of cities at position t. Both families count the same ones:
ΣR_i = ΣK_t = N. If P_position = 0, every K_t = 1, so N = 4 and the deviations R_i − 1 sum to
zero; the assignment is invalid, so some deviation is non-zero and another has the opposite sign,
giving P_city ≥ 2. The same holds with the families swapped, and if both parts are non-zero each
is ≥ 1. So P ≥ 2 for every invalid assignment, and clearing one bit of a valid tour gives exactly
P = 1 + 1 = 2. P_min therefore depends only on the encoding, never on the distances, so it is a
constant (`penalty.MIN_INVALID_PENALTY`). The exhaustive search confirms it for 2 to 5 locations
(`tests/test_qaoa_five_location_qubo.py`); for five locations 816 assignments have P = 2 and none
has P = 1.

**Input validation.** Before any penalty or QUBO is built, the matrix passes
`validation.validate_distance_matrix`: square; exactly 5 locations on the application path
(any size ≥ 2 for research and toy matrices); real numbers only; no missing or unreachable
distance (None / NaN); no ±∞; zero diagonal within 1e-8; no negative off-diagonal distance. The
values are never symmetrized or modified, and errors name the offending `from->to` pairs.
Negative or infinite distances would break the bound above (it needs C(x) ≥ 0 for every x), so
they are rejected for QAOA. `core.check_matrix`, which Brute Force and the CSV loader use, stays
permissive on purpose. A matrix whose every tour costs 0 is rejected by `analyze_penalty`, since
the bound would give λ = 0.

Energies with the suggested weight:

| Quantity | Energy |
|---|---:|
| Minimum valid | 44.085 |
| Maximum valid | 58.823 |
| Minimum invalid | 93.30875 |
| Minimum invalid − minimum valid | **49.22375** |
| Minimum invalid − maximum valid | 34.48575 |

The suggested weight is provisional. The 25% margin is an engineering choice, not a theoretical
constant, and it is **not** claimed to be the best λ for QAOA (section 15). In code it is
`analyze_penalty(matrix).suggested_penalty_weight` (called `candidate` in the original
implementation and its result files).

**The bound is conservative.** It ignores that most invalid assignments also have a positive
route cost. From the full enumeration, the exact thresholds for this matrix are:

| Property | Holds for |
|---|---|
| The global minimum is the optimal route | λ > 12.1525 |
| Every invalid energy is above every valid energy | λ > 19.5215 |

λ = 20 is therefore just above the second threshold, but by coincidence: it does not satisfy
the sufficient bound and leaves a gap of only 0.957 above the most expensive valid tour. The
toy value must not be assumed safe for other matrices. `build_qubo` now raises `ValueError` when λ is
omitted for anything other than 4 locations. The 4-location default is still 20.

## 8. QUBO to Ising

With xᵢ = (1 − Zᵢ)/2 (unchanged from Milestone 2):

$$
E_0=c+\tfrac12\sum_i a_i+\tfrac14\sum_{i<j} b_{ij},\qquad
h_i=-\tfrac{a_i}{2}-\tfrac14\sum_{j\ne i} b_{ij},\qquad
J_{ij}=\tfrac{b_{ij}}{4}
$$

Every stored pair contributes to the h of **both** of its variables. Result: 16 h, 84 J and
E₀ = 712.2375, which equals the mean energy over all assignments.

## 9. Ising to SparsePauliOp

`ising_to_sparse_pauli_op` is unchanged. The operator has 16 qubits and **101 terms**:
1 identity, 16 Z and 84 ZZ. Nothing cancels for this matrix. All coefficients are real and only
I and Z occur, so the operator is Hermitian and diagonal.

```text
IIIIIIIIIIIIIIII   712.2375      E0
IIIIIIIIIIIIIIIZ   -86.76675     h0    <- qubit 0 = rightmost
ZIIIIIIIIIIIIIII   -85.95225     h15   <- qubit 15 = leftmost
IIIIIIIIIIIIIIZZ    18.3821875   J01 = 2*lambda/4
```

## 10. Qiskit bit order

Variable i is qubit i, and Qiskit writes qubit 0 **rightmost** in Pauli labels and measured
bitstrings. A measured string must be reversed before `decode_assignment`.

**This matters more than in the toy problem.** The optimal tour is
`0001100000100100` in variable order and is measured as `0010010000011000`. Read without
reversing, that string is *also* a valid tour, 0 → 4 → 2 → 1 → 3 → 0 with cost 55.147, so a
bit-order bug would give a plausible wrong answer instead of an error. Gechty's
`decode_counts` reverses correctly.

## 11. Exhaustive results (65,536 assignments)

A dense matrix would have 65,536² entries (about 69 GB), so none is built. The test computes the
operator's diagonal from its Pauli labels: rightmost character = qubit 0, Z eigenvalue
1 − 2·bit, multiply the eigenvalues of each term, and sum the coefficients.

| Check | Result |
|---|---|
| Valid / invalid assignments | 24 / 65,512 |
| QUBO = C + λP | all match (tolerance 1e-9) |
| QUBO vs Ising | all match, maximum difference 1.8e-12 |
| Pauli diagonal vs Ising | all match, maximum difference 7.7e-12 |
| Every invalid assignment has P > 0 | yes |
| Every invalid energy above every valid energy | yes |
| Global minimum | unique, valid, 44.085 |
| Comparison detects a reversed qubit order | yes |

## 12. All 24 valid tours

Bits are in variable order (not Qiskit display order). QUBO, Ising and Pauli energies agree with
`tour_cost` to within 4e-13, so one energy column is shown.

| Route | Assignment | `tour_cost` (km) | Energy |
|---|---|---:|---:|
| 0 → 2 → 4 → 3 → 1 → 0 | `0001100000100100` | **44.085** | **44.085** |
| 0 → 1 → 3 → 4 → 2 → 0 | `1000000101000010` | 44.651 | 44.651 |
| 0 → 3 → 2 → 4 → 1 → 0 | `0001010010000010` | 44.786 | 44.786 |
| 0 → 1 → 2 → 4 → 3 → 0 | `1000010000010010` | 44.994 | 44.994 |
| 0 → 3 → 4 → 2 → 1 → 0 | `0001001010000100` | 45.036 | 45.036 |
| 0 → 1 → 4 → 2 → 3 → 0 | `1000001000010100` | 45.798 | 45.798 |
| 0 → 1 → 3 → 2 → 4 → 0 | `1000001001000001` | 47.204 | 47.204 |
| 0 → 4 → 2 → 3 → 1 → 0 | `0001010000101000` | 47.670 | 47.670 |
| 0 → 1 → 4 → 3 → 2 → 0 | `1000000100100100` | 48.197 | 48.197 |
| 0 → 2 → 3 → 4 → 1 → 0 | `0001100001000010` | 48.512 | 48.512 |
| 0 → 1 → 2 → 3 → 4 → 0 | `1000010000100001` | 51.130 | 51.130 |
| 0 → 4 → 3 → 2 → 1 → 0 | `0001001001001000` | 51.163 | 51.163 |
| 0 → 3 → 1 → 4 → 2 → 0 | `0100000110000010` | 51.472 | 51.472 |
| 0 → 2 → 4 → 1 → 3 → 0 | `0010100000010100` | 51.904 | 51.904 |
| 0 → 3 → 1 → 2 → 4 → 0 | `0100001010000001` | 53.813 | 53.813 |
| 0 → 3 → 4 → 1 → 2 → 0 | `0010000110000100` | 55.095 | 55.095 |
| 0 → 4 → 2 → 1 → 3 → 0 | `0010010000011000` | 55.147 | 55.147 |
| 0 → 2 → 1 → 4 → 3 → 0 | `0100100000010010` | 55.700 | 55.700 |
| 0 → 4 → 3 → 1 → 2 → 0 | `0010000101001000` | 57.387 | 57.387 |
| 0 → 2 → 1 → 3 → 4 → 0 | `0100100000100001` | 57.698 | 57.698 |
| 0 → 2 → 3 → 1 → 4 → 0 | `0010100001000001` | 57.751 | 57.751 |
| 0 → 4 → 1 → 3 → 2 → 0 | `0100000100101000` | 57.888 | 57.888 |
| 0 → 3 → 2 → 1 → 4 → 0 | `0010010010000001` | 58.110 | 58.110 |
| 0 → 4 → 1 → 2 → 3 → 0 | `0100001000011000` | 58.823 | 58.823 |

## 13. Comparison with Brute Force

`solve_brute_force` returns 24 distinct tours with optimum **0 → 2 → 4 → 3 → 1 → 0 = 44.085 km**
(CADT → Chip Mong 271 → Toul Tompong → Olympic Stadium → AEON Sen Sok → CADT). The global minimum
of the QUBO, Ising model and Pauli operator is the same route with the same value. Tests compare
against the Brute Force solver; production code contains no expected route or coefficient.

## 14. Using the operator

Always pass λ explicitly:

```python
from atsp.core import PHNOM_PENH_MATRIX_PATH, load_matrix
from atsp.qaoa.qubo_builder import build_qubo
from atsp.qaoa.ising import qubo_to_ising
from atsp.qaoa.penalty import analyze_penalty
from atsp.qaoa.qiskit_operator import ising_to_sparse_pauli_op

matrix = load_matrix(PHNOM_PENH_MATRIX_PATH)
# 36.764375, provisional
penalty_weight = analyze_penalty(matrix).suggested_penalty_weight

cost_op = ising_to_sparse_pauli_op(qubo_to_ising(build_qubo(matrix, penalty_weight)))
assert cost_op.num_qubits == 16
```

For Gechty, the existing solver already accepts this operator without changes:

- `build_cost_hamiltonian(matrix, penalty_weight)` returns the identical operator (now in
  `qiskit_operator.py`). `penalty_weight` may be omitted only for the four-location toy, where it
  defaults to 20; for any other size `build_qubo` raises `ValueError`, so the real matrix always
  needs an explicit λ.
- `build_qaoa_circuit(cost_op, reps)` was tried for construction only. It gives 16 qubits,
  2·reps parameters and scale 88.2045. Depth is 96 for p = 1 and 144 for p = 2.
- `decode_counts(counts, matrix)` decodes the optimal measured string to (2, 4, 3, 1) = 44.085.

No angles were optimized and no 16-qubit circuit was simulated.

## 15. Limitations and open points

- **λ needs joint tuning.** The suggested weight guarantees correct ordering, but a large λ makes the
  route costs a small part of the energy. The toy QAOA runs already showed this: they raised the
  share of valid tours much more than they favoured the cheapest one. Here the valid tours span only
  14.738 km, while energies reach about 3022. Values between about 20 and 37 are worth
  comparing; below 19.5215 some invalid assignments fall below the worst valid tours.
- **Close optimum.** The second-best tour is only 0.566 km (1.3%) longer, so QAOA may find it hard
  to separate the two.
- **No silent λ default for the real matrix.** `build_cost_hamiltonian` (now
  `qiskit_operator.build_cost_hamiltonian`) uses λ = 20 only for the four-location toy; any other
  size without an explicit λ raises `ValueError`, and `run_qaoa` always requires λ. (An earlier
  version of this document said the default applied to any size; that was not accurate.)
- **The exhaustive checks stop at 16 variables.** `analyze_penalty` rejects larger problems (the
  project's QAOA simulates at most 16 qubits), although its closed form no longer enumerates.
- **Problem size is explicit.** Encoding functions that receive an assignment derive the size from
  its length (16 values → 5 locations); those that cannot (`variable_index`, `encode_tour`,
  `num_variables`, …) fall back to the four-location toy only with a `DeprecationWarning`.
- Distances are a fixed snapshot from the routing server. Traffic and time are not modelled.
