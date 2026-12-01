# Milestone 1: the nine-variable QUBO for the toy ATSP

This milestone writes the four-location toy ATSP as a **QUBO** and checks it against the
brute-force solver on all 2⁹ = 512 binary assignments. Everything here is classical Python;
the QUBO → Ising conversion and the QAOA circuit come in later milestones.

| Module | Contents |
|---|---|
| `src/atsp/qaoa/encoding.py` | variable indexing, tour ↔ assignment, validity checks |
| `src/atsp/qaoa/objective.py` | route cost C(x): direct evaluation and QUBO coefficients |
| `src/atsp/qaoa/constraints.py` | the two one-hot penalties: direct evaluation and QUBO coefficients |
| `src/atsp/qaoa/qubo.py` | `QUBO` container (constant, linear, quadratic) that adds terms together |
| `src/atsp/qaoa/qubo_builder.py` | `build_qubo(matrix, penalty_weight=20)`, `calculate_qubo_energy(bits, qubo)` |
| `tests/test_qaoa_*.py` | encoding, objective, constraints and full QUBO tests (including all 512 assignments) |

## 1. What a QUBO is

A **Quadratic Unconstrained Binary Optimization** problem minimises a polynomial of degree
at most 2 in binary variables xᵢ ∈ {0, 1}:

$$
Q(x) = c + \sum_i a_i x_i + \sum_{i<j} b_{ij} x_i x_j .
$$

"Unconstrained" means there are no side conditions. The route constraints of the ATSP are
written into Q itself as penalty terms. QAOA needs this form: the substitution
xᵢ = (1 − Zᵢ)/2 turns any QUBO into a diagonal Ising Hamiltonian made of Z and ZZ terms
(next milestone).

## 2. The toy problem

```text
       A   B   C   D        (row = from, column = to)
A      0   2   5   4
B      3   0   3   6
C      4   2   0   2
D      3   5   4   0
```

A = 0 is the fixed start and end. B = 1, C = 2, D = 3 must each be visited once. The
matrix is asymmetric (A→B = 2 but B→A = 3), so every term below keeps the direction
d[from][to].

There are (4 − 1)! = 6 tours (reference values from `core.tour_cost` / `solve_brute_force`):

| Tour | Route | Distance |
|---|---|---:|
| (1, 2, 3) | A → B → C → D → A | **10** |
| (1, 3, 2) | A → B → D → C → A | 16 |
| (2, 1, 3) | A → C → B → D → A | 16 |
| (2, 3, 1) | A → C → D → B → A | 15 |
| (3, 1, 2) | A → D → B → C → A | 16 |
| (3, 2, 1) | A → D → C → B → A | 13 |

## 3. Why nine binary variables

$$
x_{i,t} = \begin{cases} 1 & \text{city } i \text{ is visited at position } t \\ 0 & \text{otherwise} \end{cases}
$$

City A is fixed and gets no variables. The remaining 3 cities × 3 visiting positions give
**3 × 3 = 9 variables**, one qubit each in the direct mapping. A valid tour is exactly an
assignment whose 3 × 3 grid (rows = cities, columns = positions) is a **permutation
matrix**: one 1 in every row and every column.

## 4. City-major variable indexing

```text
index = (city - 1) * 3 + position        city ∈ {1, 2, 3}, position ∈ {0, 1, 2} (zero-based)
```

| Index | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| Variable | x[B,1] | x[B,2] | x[B,3] | x[C,1] | x[C,2] | x[C,3] | x[D,1] | x[D,2] | x[D,3] |

In the maths and in the labels, positions are numbered 1–3. In code they are 0–2.

## 5. Encoding a route

`encode_tour(tour)` sets x[city, position] = 1 for every (position, city) in the tour.
`decode_assignment(bits)` reverses this. It raises `ValueError` if a position is empty,
a position holds several cities, a city is missing or a city appears twice.
`is_valid_assignment(bits)` gives the same check as a boolean.

Worked example, A → B → C → D → A = tour (1, 2, 3):

```text
            pos1 pos2 pos3
city B:      1    0    0
city C:      0    1    0      ->  assignment  1 0 0  0 1 0  0 0 1
city D:      0    0    1
```

All six tours round-trip (`decode(encode(t)) == t`, tested).

Assignments are sequences of 0/1 integers where element k is variable k. Bitstrings such
as `"100010001"` are rejected on purpose. Qiskit prints measurement bitstrings in reverse
qubit order, so that conversion has to be an explicit step in the circuit milestone.

## 6. Route-cost objective C(x)

$$
C(x)=\underbrace{\sum_{i=1}^{3} d_{0i}\,x_{i,1}}_{\text{A}\to\text{first}}
+\underbrace{\sum_{t=1}^{2}\sum_{i=1}^{3}\sum_{j=1}^{3} d_{ij}\,x_{i,t}\,x_{j,t+1}}_{\text{consecutive positions}}
+\underbrace{\sum_{i=1}^{3} d_{i0}\,x_{i,3}}_{\text{last}\to\text{A}}
$$

- The product x[i,t]·x[j,t+1] is 1 exactly when i is at position t and j at position t+1.
  It is weighted with d[i][j] (from i to j), never d[j][i]. This is where the asymmetry
  enters.
- Terms with i = j have d[i][i] = 0 and are skipped.
- For a valid assignment, each of the three sums selects exactly one edge, so
  C(x) = `tour_cost(decoded tour)`. This is tested for all six tours.

`calculate_route_cost(assignment, matrix)` evaluates this formula directly.
`route_cost_qubo(matrix)` produces its coefficients: linear d[0][i] on the position-1
variables, linear d[i][0] on the position-3 variables, and 12 directed quadratic terms
(2 transitions × 6 ordered city pairs).

## 7. The two one-hot constraints

$$
P_{\text{position}}=\sum_{t=1}^{3}\Big(\sum_{i=1}^{3}x_{i,t}-1\Big)^2
\qquad
P_{\text{city}}=\sum_{i=1}^{3}\Big(\sum_{t=1}^{3}x_{i,t}-1\Big)^2
$$

Each bracket is an integer (column sum − 1 or row sum − 1). Each penalty is therefore a sum
of squared integers: **0 exactly when its constraints hold, and an integer ≥ 1 otherwise**.

Both constraints are needed:

| Assignment | Problem | P_position | P_city |
|---|---|---:|---:|
| `1 0 0 0 1 0 0 0 0` | D missing, position 3 empty | 1 | 1 |
| `1 1 0 0 0 0 0 0 1` | B repeated, C missing | **0** | 2 |
| `1 0 0 1 0 0 1 0 0` | B, C, D all at position 1 | 6 | **0** |

The second row passes the position constraint and the third row passes the city constraint.
Neither constraint alone defines a tour.

## 8. Expanding a penalty into QUBO form

For one group S of three variables, using xₖ² = xₖ:

$$
\Big(\sum_{k\in S}x_k-1\Big)^2
=\sum_k x_k^2+2\sum_{k<l}x_kx_l-2\sum_k x_k+1
=1-\sum_k x_k+2\sum_{k<l}x_kx_l .
$$

Each group contributes **+1** to the constant, **−1** to each of its variables and **+2** to
each of its 3 pairs. There are 6 groups (3 positions + 3 cities), and every variable belongs
to exactly one position group and one city group. After multiplying by λ:

- constant: 6λ
- every variable: −2λ
- every same-position pair and every same-city pair: +2λ (9 + 9 pairs)

`QUBO.add_*` always **adds** to an existing coefficient instead of overwriting it, and it
stores every unordered pair once as (i, j) with i < j. So no term is lost or counted twice.

## 9. Complete QUBO

$$
\boxed{Q(x)=C(x)+\lambda P_{\text{position}}(x)+\lambda P_{\text{city}}(x),\qquad \lambda=20}
$$

Coefficients generated by `build_qubo(load_matrix(TOY_MATRIX_PATH), 20)` (identical to the
hand-derived values in `tests/test_qaoa_qubo_builder.py`):

**Constant:** c = 6λ = **120**

**Linear** (−2λ = −40, plus the first/return edge where applicable):

| i | Variable | Derivation | aᵢ |
|---|---|---|---:|
| 0 | x[B,1] | −40 + d[A][B]=2 | −38 |
| 1 | x[B,2] | −40 | −40 |
| 2 | x[B,3] | −40 + d[B][A]=3 | −37 |
| 3 | x[C,1] | −40 + d[A][C]=5 | −35 |
| 4 | x[C,2] | −40 | −40 |
| 5 | x[C,3] | −40 + d[C][A]=4 | −36 |
| 6 | x[D,1] | −40 + d[A][D]=4 | −36 |
| 7 | x[D,2] | −40 | −40 |
| 8 | x[D,3] | −40 + d[D][A]=3 | −37 |

**Quadratic** (30 pairs; no pair belongs to two categories):

| Category | Pairs (i, j) | bᵢⱼ |
|---|---|---:|
| Same position (2λ) | (0,3) (0,6) (3,6) · (1,4) (1,7) (4,7) · (2,5) (2,8) (5,8) | 40 |
| Same city (2λ) | (0,1) (0,2) (1,2) · (3,4) (3,5) (4,5) · (6,7) (6,8) (7,8) | 40 |
| B→C | (0,4) = x[B,1]x[C,2], (1,5) = x[B,2]x[C,3] | 3 |
| B→D | (0,7), (1,8) | 6 |
| C→B | (1,3) = x[C,1]x[B,2], (2,4) = x[C,2]x[B,3] | 2 |
| C→D | (3,7), (4,8) | 2 |
| D→B | (1,6), (2,7) | 5 |
| D→C | (4,6), (5,7) | 4 |

The asymmetry is visible: pair (0,4) (B then C) has 3 = d[B][C], while pair (1,3) (C then B)
has 2 = d[C][B]. The 6 pairs that appear nowhere are x[i,1]·x[j,3] with i ≠ j. Those
positions are not adjacent and the cities differ, so no term involves them.

**Worked example** `1 0 0 0 1 0 0 0 1`:

```text
Q = 120 + (a0 + a4 + a8) + (b04 + b08 + b48)
  = 120 + (−38 − 40 − 37) + (3 + 0 + 2)
  = 10  =  2 + 3 + 2 + 3  =  tour_cost((1, 2, 3))
```

`calculate_qubo_energy(bits, qubo)` evaluates c + Σ aᵢxᵢ + Σ bᵢⱼxᵢxⱼ in plain Python
(no Qiskit). It rejects inputs that are not exactly 9 binary integers.

## 10. Why λ = 20 is safe

1. All distances are ≥ 0, and every coefficient of C(x) is a distance, so **C(x) ≥ 0 for
   every x**.
2. An invalid x violates at least one integer one-hot equality, so
   P_position + P_city ≥ 1, and therefore **Q(x_invalid) ≥ 0 + 20·1 = 20**.
3. Every valid x has zero penalty, so Q = C ≤ 16 (the most expensive toy tour).
4. Hence **every valid tour (Q ≤ 16) beats every invalid assignment (Q ≥ 20)**, and the
   minimum of Q is the brute-force optimum, 10.

**A tighter bound, proved and observed.** Let S = Σ x be the number of ones. Every row sum
and every column sum adds up to S. Since (k − 1)² ≡ k − 1 (mod 2):

$$
P_{\text{position}} \equiv \sum_t (r_t-1) = S-3,\qquad
P_{\text{city}} \equiv \sum_i (c_i-1) = S-3 \pmod 2 .
$$

The two penalties always have the same parity. So if one is positive, their sum is even and
at least 2. Every invalid assignment therefore has **Q ≥ 2λ = 40**. This is checked in
`test_penalties_share_parity`. The real minimum over the 506 invalid assignments is 45, for
example `1 0 0 0 1 0 0 0 0` (A→B→C with no return edge: cost 5, penalty 2).
Consequences for later tuning:

- λ > 5 already makes the optimum valid (2λ > 10).
- λ > 8 already makes every valid tour beat every invalid one (2λ > 16).
- λ = 20 has a wide safety margin. A smaller λ may make the QAOA landscape easier, but
  that is a decision for the QAOA milestone and is not changed here.

These bounds use the fact that all distances are nonnegative. They are specific to the toy
matrix. The five-location instance needs its own λ (larger tour costs).

## 11. Validation on all 512 assignments

`tests/test_qaoa_qubo_builder.py` enumerates `itertools.product((0, 1), repeat=9)`. It
compares against `all_tours`, `tour_cost`, `is_valid_tour` and `solve_brute_force`.

| Check | Result |
|---|---:|
| Assignments evaluated | 512 |
| Valid (both penalties 0) | 6 |
| Invalid | 506 |
| Valid assignments = the six brute-force tours | yes |
| Valid energy = `tour_cost` of decoded tour | 6 / 6 |
| Invalid assignments with positive penalty | 506 / 506 |
| Q = C + 20·(P_position + P_city) for every assignment | 512 / 512 |
| Lowest invalid energy | 45 (≥ 40 ≥ 20) |
| Highest valid energy | 16 |
| Global minimum energy | **10**, unique |
| Minimiser | `1 0 0 0 1 0 0 0 1` → (1, 2, 3) = A → B → C → D → A |
| Brute-force optimum | (1, 2, 3), 10.0 — agrees |

Energies of the valid assignments:

| Assignment | Route | Distance | QUBO energy |
|---|---|---:|---:|
| `100010001` | A → B → C → D → A | 10 | 10 |
| `001010100` | A → D → C → B → A | 13 | 13 |
| `001100010` | A → C → D → B → A | 15 | 15 |
| `010001100` | A → D → B → C → A | 16 | 16 |
| `010100001` | A → C → B → D → A | 16 | 16 |
| `100001010` | A → B → D → C → A | 16 | 16 |

Total penalty (P_position + P_city) over the 506 invalid assignments. Every value is even,
as the parity argument predicts:

| Penalty | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 18 | 24 |
|---|---|---|---|---|---|---|---|---|---|
| Count | 99 | 144 | 94 | 81 | 36 | 24 | 18 | 9 | 1 |

## 12. QUBO energy vs brute-force distance

On the 6 valid assignments, **Q(x) is the tour distance**: the penalties vanish, and C(x)
equals `tour_cost` term by term. On the other 506 assignments Q is at least 40 above zero,
which is well above the worst tour. The QUBO is therefore an exact reformulation of the toy
ATSP: its ground state is the brute-force optimum, and the ordering of energies among valid
states matches the ordering of tour distances. The QAOA milestones will try to sample this
ground state with high probability.
