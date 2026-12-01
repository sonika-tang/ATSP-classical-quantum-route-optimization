# Milestone 3: the toy cost Hamiltonian as a Qiskit `SparsePauliOp`

Milestone 2 turned the toy QUBO into an Ising model, `IsingModel(offset=E₀, linear=h,
quadratic=J)` (see [`qaoa_toy_ising_milestone.md`](qaoa_toy_ising_milestone.md)). This
milestone writes that model as a Qiskit operator:

$$
H_C = E_0\,I + \sum_i h_i Z_i + \sum_{i<j} J_{ij} Z_i Z_j .
$$

The coefficients are copied from the `IsingModel` unchanged. They are not recomputed,
rounded or simplified.

## 1. What `SparsePauliOp` is

`qiskit.quantum_info.SparsePauliOp` stores an operator on n qubits as a weighted sum of Pauli
strings:

$$
H=\sum_k c_k P_k,\qquad P_k\in\{I,X,Y,Z\}^{\otimes n}.
$$

It keeps only the listed terms (40 here) instead of a 2ⁿ × 2ⁿ matrix (512 × 512 here). This is
the operator type that Qiskit's estimators, `PauliEvolutionGate` and `QAOAAnsatz` take as a
cost Hamiltonian.

## 2. Why Pauli operators

Each spin variable Zᵢ = ±1 from Milestone 2 corresponds to an eigenvalue of the Pauli
operator Z acting on qubit i: Z|0⟩ = +|0⟩ and Z|1⟩ = −|1⟩. Replacing each number Zᵢ by that
operator turns the energy function into an **observable**: a Hermitian, diagonal operator
whose eigenvalue on basis state |x⟩ is exactly the Ising energy of x. QAOA needs the cost
function in this form, because it evolves states under e^{−iγH_C} and estimates ⟨H_C⟩.

## 3. Building the terms

`src/atsp/qaoa/qiskit_operator.py`:

| Ising term | Pauli string | Coefficient |
|---|---|---|
| E₀ | `IIIIIIIII` (identity) | E₀ = 141.5 |
| hᵢZᵢ | Z on qubit i | hᵢ |
| JᵢⱼZᵢZⱼ | Z on qubits i and j | Jᵢⱼ |

- `z_label(qubits, num_qubits)` is the single place where labels are built. It is tested on its
  own and rejects out-of-range or repeated qubits.
- `ising_to_sparse_pauli_op(ising)` lists the identity first, then the Z terms by increasing
  i, then the ZZ terms by increasing (i, j). It passes them to
  `SparsePauliOp.from_list(terms, num_qubits=ising.num_variables)`.
- **The identity is always kept.** It does not change which route is optimal, but it makes the
  eigenvalues equal route distances.
- Linear and quadratic terms with coefficient **exactly** 0 are omitted. There is no
  tolerance: a tiny nonzero value such as 1e−15 is kept (this is tested). `simplify()` is not
  called, because its default tolerance could drop terms.
- The `IsingModel` is only read, never modified (tested with a deep copy).

Toy result (λ = 20): **9 qubits, 40 terms** = 1 identity + 9 Z + 30 ZZ. All coefficients are
real (imaginary part exactly 0).

```text
IIIIIIIII  141.5      (E0)
IIIIIIIIZ  -23.25     h0  x[B,1]   <- qubit 0 = rightmost
IIIIIIIZI  -24.0      h1  x[B,2]
...
ZIIIIIIII  -23.5      h8  x[D,3]   <- qubit 8 = leftmost
IIIIIIIZZ   10.0      J01 (same-city pair B,1 / B,2)
IIIIZIIIZ    0.75     J04 (B at 1 -> C at 2: d[B][C]/4 = 3/4)
...
```

## 4. Qiskit's qubit ordering

Qiskit is **little-endian**:

- In a Pauli label, the **rightmost** character acts on qubit 0. Variable i therefore goes at
  string position `num_qubits − 1 − i`. For 3 qubits: Z on q0 is `IIZ`, Z on q1 is `IZI`,
  Z on q2 is `ZII`, and ZZ on q0, q1 is `IZZ`.
- In a computational-basis integer, qubit 0 is the **least significant bit**:
  `basis_index = Σ bitᵢ · 2ⁱ`.

Both rules follow the same convention. So with logical variable i = qubit i, diagonal entry
[k, k] of the operator matrix is the energy of the assignment whose bits are the binary digits
of k, least significant first.

**A trap specific to this toy problem.** The optimal assignment `100010001` (basis index
1 + 16 + 256 = 273) reads the same forwards and backwards. A bit-reversal bug would leave this
one state, and its energy of 10, unchanged. The ordering is therefore checked separately:

- variable 0 must be the rightmost character and variable 8 the leftmost;
- pair (0, 4) must have Z on exactly qubits 0 and 4;
- the mirror pairs (1, 3) = C→B (J = 0.5) and (5, 7) = D→C (J = 1.0) must not be swapped;
- all 512 states are compared, which includes every non-palindromic one.

## 5. The 512-state matrix validation

In the tests only (never in production code), `op.to_matrix()` builds the dense 512 × 512
matrix. Then, for each of the 512 assignments from `all_assignments()`:

1. compute `basis_index = sum(bit << q for q, bit in enumerate(bits))`;
2. read the diagonal entry `M[basis_index, basis_index]`;
3. check that its imaginary part is 0, and that its real part equals
   `calculate_ising_energy(bits, ising)` **and** `calculate_qubo_energy(bits, qubo)` within 1e−9.

The test also checks that every basis index 0–511 was visited exactly once, that the matrix
has no off-diagonal entries, and that it is Hermitian (M = M†, and `op.equiv(op.adjoint())`).

## 6. Results

| Check | Result |
|---|---|
| Qiskit | `qiskit==2.6.2` (already in `requirements.txt` and `pyproject.toml`; nothing added) |
| Qubits / terms | 9 / 40 (1 I + 9 Z + 30 ZZ) |
| Identity coefficient | 141.5 |
| Diagonal vs Ising energy, 512 states | all match, maximum difference 0.0 |
| Diagonal vs QUBO energy, 512 states | all match, maximum difference 0.0 |
| Six valid routes | diagonal energy = `tour_cost` (10, 13, 15, 16, 16, 16) |
| Ground state | basis index 273 = `100010001` → A → B → C → D → A, energy **10** |
| Smallest eigenvalue | 10 |
| Hermitian, diagonal | yes |
| `pytest tests/test_qaoa_qiskit_operator.py` | 21 passed |
| Full suite | 220 passed |

## 7. Why this is not a circuit yet

`SparsePauliOp` describes an **observable**: which energy belongs to which basis state. No
gates have been applied, no state has been prepared and nothing has been measured. The next
milestones will:

- build the cost unitary e^{−iγH_C} (RZ/RZZ gates, or `PauliEvolutionGate`) and the mixer;
- prepare the initial state and tune (γ, β) with a classical optimizer;
- map measured bitstrings back to assignments. Qiskit prints qubit 0 as the **rightmost**
  character of a measured string, so a string must be reversed before it is passed to
  `decode_assignment`.

Limitations: only the 4-location toy instance has been validated. The dense-matrix check
scales as 4ⁿ, which is fine for 9 qubits, and is used only in tests.
