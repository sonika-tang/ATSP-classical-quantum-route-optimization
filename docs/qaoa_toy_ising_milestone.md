# Milestone 2: QUBO → Ising conversion for the toy ATSP

Milestone 1 built the nine-variable toy QUBO, Q(x), with λ = 20
(see [`qaoa_toy_qubo_milestone.md`](qaoa_toy_qubo_milestone.md)). This milestone rewrites the
same function in **spin variables** Zᵢ ∈ {+1, −1}.

**This is still a classical mathematical conversion.** It produces numbers (E₀, hᵢ, Jᵢⱼ) and a
plain-Python energy function. No Pauli operators, `SparsePauliOp`, circuits or optimizers
are involved yet. Those belong to the next milestones.

## 1. Why convert QUBO to Ising form

QAOA applies the cost unitary e^{−iγH_C} to qubits. For that, H_C must be an operator on
qubits. The natural building blocks are the Pauli operators Zᵢ and ZᵢZⱼ, which are
diagonal in the computational basis:

- Zᵢ|0⟩ = +|0⟩ and Zᵢ|1⟩ = −|1⟩. Each Zᵢ therefore has eigenvalues ±1, not 0/1.
- A polynomial in the Zᵢ's with degree ≤ 2 is an **Ising Hamiltonian**. Each Zᵢ term becomes a
  single-qubit RZ rotation, and each ZᵢZⱼ term becomes a two-qubit RZZ interaction.

So the QUBO in 0/1 variables has to be rewritten in ±1 variables. The function stays the
same; only the variables change.

## 2. Binary → spin mapping

$$
x_i=\frac{1-Z_i}{2}\qquad\Longleftrightarrow\qquad Z_i=1-2x_i
$$

| bit xᵢ | qubit state | Zᵢ |
|---:|---|---:|
| 0 | \|0⟩ | +1 |
| 1 | \|1⟩ | −1 |

Variable i of the QUBO is spin/qubit i. The city-major ordering of Milestone 1
(`index = (city − 1)·3 + position`) is unchanged.

## 3. Deriving the coefficients

Starting from

$$
Q(x)=c+\sum_i a_ix_i+\sum_{i<j}b_{ij}x_ix_j ,
$$

substitute xᵢ = (1 − Zᵢ)/2 term by term.

**Linear term:**

$$
a_i x_i = a_i\frac{1-Z_i}{2}=\frac{a_i}{2}-\frac{a_i}{2}Z_i .
$$

**Quadratic term:**

$$
b_{ij}x_ix_j=\frac{b_{ij}}{4}(1-Z_i)(1-Z_j)
=\frac{b_{ij}}{4}-\frac{b_{ij}}{4}Z_i-\frac{b_{ij}}{4}Z_j+\frac{b_{ij}}{4}Z_iZ_j .
$$

Collecting constants, Zᵢ terms and ZᵢZⱼ terms gives

$$
H_C=E_0+\sum_i h_iZ_i+\sum_{i<j}J_{ij}Z_iZ_j
$$

$$
\boxed{E_0=c+\tfrac12\sum_i a_i+\tfrac14\sum_{i<j}b_{ij}}\qquad
\boxed{h_i=-\tfrac{a_i}{2}-\tfrac14\sum_{j\ne i}b_{ij}}\qquad
\boxed{J_{ij}=\tfrac{b_{ij}}{4}}
$$

**Pitfall.** The QUBO stores every pair once, as (i, j) with i < j. In the quadratic term above,
the pair contributes −b/4 to **both** hᵢ and hⱼ. The code therefore subtracts b/4 from both
ends of every stored pair. If only the first index were updated, hᵢ for large i would be
wrong and the 512-assignment check would fail. The test `test_linear_uses_pairs_on_both_sides`
guards this.

## 4. Toy results (λ = 20)

**Offset:**

```text
E0 = c + Σa/2 + Σb/4 = 120 + (−339)/2 + 764/4 = 120 − 169.5 + 191 = 141.5
```

**Linear coefficients** (same variable order as the QUBO):

| i | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| var | x[B,1] | x[B,2] | x[B,3] | x[C,1] | x[C,2] | x[C,3] | x[D,1] | x[D,2] | x[D,3] |
| hᵢ | −23.25 | −24.00 | −23.25 | −23.50 | −22.75 | −23.75 | −24.25 | −24.25 | −23.50 |

Example: h₀ = −(−38)/2 − (40 + 40 + 40 + 40 + 3 + 6)/4 = 19 − 42.25 = −23.25. The sum covers
the pairs (0,1), (0,2), (0,3), (0,6), (0,4) and (0,7).

**Quadratic coefficients:** 30 nonzero values (Jᵢⱼ = bᵢⱼ/4):

| Group | Pairs | Jᵢⱼ |
|---|---|---:|
| 9 same-position + 9 same-city constraint pairs | (as in Milestone 1) | 2λ/4 = **10** |
| B→C: (0,4), (1,5) | d = 3 | 0.75 |
| B→D: (0,7), (1,8) | d = 6 | 1.50 |
| C→B: (1,3), (2,4) | d = 2 | 0.50 |
| C→D: (3,7), (4,8) | d = 2 | 0.50 |
| D→B: (1,6), (2,7) | d = 5 | 1.25 |
| D→C: (4,6), (5,7) | d = 4 | 1.00 |

**Known route:** for `100010001` (Z = −1, +1, +1, +1, −1, +1, +1, +1, −1), the decoded tour is
A → B → C → D → A. Its QUBO energy is 10 and its Ising energy is 10.

## 5. Implementation structure

`src/atsp/qaoa/ising.py` (pure Python, no new dependencies):

| Name | Purpose |
|---|---|
| `IsingModel` | dataclass: `num_variables`, `offset` (E₀), `linear` {i: hᵢ} for every i, `quadratic` {(i, j): Jᵢⱼ} with i < j |
| `qubo_to_ising(qubo)` | applies the three formulas to the Milestone 1 `QUBO` object without modifying it |
| `bits_to_spins(bits, num_variables)` | Zᵢ = 1 − 2xᵢ, after the same validation as the QUBO energy function |
| `calculate_ising_energy(bits, ising)` | E₀ + Σ hᵢZᵢ + Σ JᵢⱼZᵢZⱼ for a binary assignment |

Reuse of Milestone 1 code:

- The input is the existing `QUBO` from `qubo_builder.build_qubo`. No second QUBO representation
  is created.
- Validation uses `encoding.validate_bits`, so the Ising and QUBO energy functions accept and
  reject exactly the same inputs: the wrong length raises `ValueError`, values outside {0, 1}
  raise `ValueError`, and floats or strings raise `TypeError`.
- The tests use `all_assignments`, `is_valid_assignment`, `decode_assignment`, `encode_tour`,
  `calculate_qubo_energy`, `all_tours` and `tour_cost`.

No existing module was modified.

## 6. The 512-assignment validation

`tests/test_qaoa_ising.py` enumerates all 2⁹ = 512 assignments with `all_assignments()`. For
each one it evaluates both `calculate_qubo_energy` and `calculate_ising_energy` and checks
|H − Q| ≤ 1e−9. Because the substitution is an identity for binary x, the two functions must
agree everywhere, on invalid assignments as well as valid ones. A single wrong coefficient
would show up as a mismatch somewhere in the 512 cases.

The tests also check that:

- The 6 valid assignments decode to the 6 brute-force tours, and their Ising energies equal
  `tour_cost` (10, 13, 15, 16, 16, 16).
- The Ising ground state is `100010001` = (1, 2, 3), with energy 10, matching the
  brute-force optimum.
- A 2-variable hand-worked example matches.
- The conversion leaves the input QUBO unchanged.

## 7. Results

| Check | Result |
|---|---|
| E₀ | 141.5 |
| hᵢ | matches the table above |
| Nonzero Jᵢⱼ | 30 (18 × 10, plus 12 transitions = d/4) |
| 512 assignments, QUBO = Ising | all match. Maximum difference 0.0 (every coefficient is a multiple of 0.25, so it is exact in floating point) |
| Valid routes: Ising energy = route distance | 6 / 6 |
| `pytest tests/test_qaoa_ising.py` | 19 passed |
| Full suite | 199 passed |
| Ruff check / format on the new files | passing |

## 8. Limitations and next steps

- Validated only for the 4-location toy QUBO. The conversion is general, but the five-location
  instance needs its own λ (Milestone 1, section 10).
- **Bit order.** Element k of an assignment is qubit k. Qiskit prints measured bitstrings with
  qubit 0 as the **rightmost** character, so a measured string must be reversed before it is
  passed to these functions. That step belongs to the circuit milestone, and that is why strings
  are rejected here.
- E₀ is a global phase in e^{−iγH_C} and does not affect QAOA dynamics. It is kept so that
  energies equal route distances.
- Next milestone: build `SparsePauliOp` terms from (E₀, h, J), then the cost and mixer
  unitaries.
