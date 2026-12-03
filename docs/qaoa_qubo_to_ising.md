# QUBO → Ising → Qiskit cost Hamiltonian (5-location reference)

This is the reference for how the 16-variable ATSP QUBO becomes the QAOA cost Hamiltonian, where
the energy offset lives, and how qubits map to Pauli labels and measured bitstrings. The
step-by-step derivations are in the milestone documents
([toy Ising](qaoa_toy_ising_milestone.md), [toy Qiskit operator](qaoa_toy_qiskit_hamiltonian_milestone.md),
[real Hamiltonian](qaoa_real_hamiltonian_milestone.md)).

## 1. Modules and data flow

```
distance matrix ─► qubo_builder.build_qubo      QUBO(c, a_i, b_ij)          qubo.py container
                ─► ising.qubo_to_ising          IsingModel(E0, h_i, J_ij)    pure Python
                ─► qiskit_operator.ising_to_sparse_pauli_op   SparsePauliOp  = H_C (identity kept)
                ─► circuit.build_qaoa_circuit   qaoa_ansatz(H_C / s), s = max |non-identity coef|
                   optimizer / estimator         <ψ|H_C|ψ> with the UNSCALED H_C
```

| Module | Responsibility |
|---|---|
| `qubo.py` | QUBO container. Each unordered pair is stored once as (i, j), i < j; additions accumulate. |
| `qubo_builder.py` | C_route + λ(P_position + P_location), after strict matrix validation. |
| `ising.py` | The substitution x = (1 − Z)/2 and the `IsingModel`. No Qiskit. |
| `qiskit_operator.py` | `IsingModel` → `SparsePauliOp`, the bit-order convention, operator energies, and the `CostHamiltonian` bundle. |
| `circuit.py` | Builds the QAOA circuit from `H_C / s`; accepts a `CostHamiltonian` or a `SparsePauliOp` (see [qaoa_circuit.md](qaoa_circuit.md)). |

`ising.py` and `qiskit_operator.py` stay separate on purpose. The mathematics can be tested
without Qiskit, and the Qiskit conventions can be tested on hand-made Ising models.

## 2. The conversion

QUBO: E(x) = c + Σᵢ aᵢxᵢ + Σ_{i<j} b_{ij}xᵢxⱼ, with xᵢ ∈ {0, 1}. Substituting xᵢ = (1 − Zᵢ)/2,
where Zᵢ = ±1 is the eigenvalue of Pauli Z on qubit i (|0⟩ → +1, |1⟩ → −1):

| Ising coefficient | Formula |
|---|---|
| Offset | E₀ = c + ½ Σᵢ aᵢ + ¼ Σ_{i<j} b_{ij} |
| Linear | hᵢ = −aᵢ/2 − ¼ Σ_{j≠i} b_{ij} (every stored pair that contains i) |
| Quadratic | J_{ij} = b_{ij}/4 |

One pair term expands to b xᵢxⱼ = b/4 − (b/4)Zᵢ − (b/4)Zⱼ + (b/4)ZᵢZⱼ, so it adds b/4 to E₀, −b/4
to **both** hᵢ and hⱼ, and b/4 to J_{ij}. Every formula is linear in a and b, so negative
coefficients need no special case. Because the QUBO already folds x_j x_i into (i, j), every
interaction reaches exactly one J_{ij}. Non-finite coefficients are rejected.

For the real instance (λ = 36.764375):

| Quantity | Value |
|---|---|
| QUBO constant c | 294.115 = 8λ (8 one-hot groups) |
| Ising offset E₀ | 712.2375 |
| Terms | 101 = 1 identity + 16 Z + 84 ZZ, all labels unique (`simplify()` keeps 101) |
| Zero coefficients | none (exactly-zero terms would be omitted; small ones never are) |
| Largest non-identity \|coefficient\| (circuit scale s) | 88.2045 |

## 3. The offset: four quantities, applied once

| # | Quantity | Code |
|---|---|---|
| 1 | Operator part H′ = Σ hᵢZᵢ + Σ J_{ij}ZᵢZⱼ | `without_identity(op)`, `CostHamiltonian.operator_without_identity` |
| 2 | Offset E₀ (the identity coefficient) | `identity_offset(op)`, `CostHamiltonian.offset`, `IsingModel.offset` |
| 3 | QUBO energy Q(x) = E₀ + ⟨x\|H′\|x⟩ = ⟨x\|H_C\|x⟩ | `operator_energy(op, bits)`, `calculate_ising_energy(bits, ising)`, `calculate_qubo_energy` |
| 4 | Circuit scale s: the circuit evolves exp(−iγ H_C/s) | `hamiltonian_scale(op)` (the one rule); `CostHamiltonian.scale`; returned by `circuit.build_qaoa_circuit` |

- The operator `H_C` built by `ising_to_sparse_pauli_op` **always contains** E₀·I. An estimator
  evaluating ⟨ψ|H_C|ψ⟩ therefore returns real cost units (km) with the offset already included.
  **Never add E₀ again.**
- `calculate_ising_energy(bits, ising, include_offset=False)` gives ⟨x|H′|x⟩. Then
  Q(x) = `ising.offset` + that value.
- In the circuit, the identity term only produces a global phase exp(−iγE₀/s), which no
  measurement or expectation value can see. A circuit built with and without it prepares the
  same state; the tests check this.
- E₀ equals ⟨+|H_C|+⟩, the energy of the uniform superposition (γ = β = 0). It is also the mean of
  Q over all 65,536 states, because H′ is traceless.
- Scaling changes only the angle convention (γ_physical = γ/s). The optimizer minimizes the
  unscaled ⟨H_C⟩, so reported energies are physical. `normalized_final_energy` in the reports is
  ⟨H_C⟩/s, i.e. it includes E₀/s.

## 4. Qubit, Pauli and bitstring order

The authoritative variable order is `encoding.py`'s city-major index. Everything else follows it.

| Step | Convention |
|---|---|
| variable → qubit | x[city, position] = variable k = (city − 1)·4 + position → **qubit k** (city 1: qubits 0–3, …, city 4: qubits 12–15) |
| qubit → Pauli label | little-endian: qubit k is character `num_qubits − 1 − k` of the label (qubit 0 is the **rightmost** character): `IIZ` = Z on qubit 0 |
| bits → basis index | Σ bit_k · 2^k (`bits_to_basis_index`) |
| bits ↔ measured bitstring | Qiskit prints qubit 0 **last**: bitstring = reversed(bits) (`bits_to_bitstring`, `bitstring_to_bits`; `solver.decode_counts` uses the same reversal) |

Worked example, the optimal tour S → 2 → 4 → 3 → 1 → S (44.085 km):

| Representation | Value |
|---|---|
| Set variables | x[2,1], x[4,2], x[3,3], x[1,4] |
| Qubits = 1 | 4, 13, 10, 3 |
| Basis index | 2³ + 2⁴ + 2¹⁰ + 2¹³ = 9240 |
| Qiskit bitstring | `0010010000011000` (= `format(9240, "016b")`) |
| ⟨x\|H_C\|x⟩ | 44.085 = the route distance (no penalty) |

`Statevector.from_label("0010010000011000")` evaluates to the same 44.085, and `decode_counts`
decodes that string back to (2, 4, 3, 1). Reading the bits in the wrong order would give 16 of the
24 tours a wrong energy, the optimum included. (The other 8 tours are mapped onto themselves by the
reversal x[i,t] → x[5−i, 3−t].)

## 5. Interface

```python
from atsp.qaoa.penalty import analyze_penalty
from atsp.qaoa.qiskit_operator import (
    build_cost_hamiltonian,
    build_cost_hamiltonian_model,
)

lam = analyze_penalty(matrix).suggested_penalty_weight
op = build_cost_hamiltonian(matrix, lam)  # SparsePauliOp, unchanged public function
h = build_cost_hamiltonian_model(matrix, lam)  # the same operator, plus:
h.operator, h.offset, h.num_qubits, h.scale  # H_C, E0, 16, circuit scale s
h.operator_without_identity  # H'
h.qubit_variables()  # [(qubit, city, position), ...]
h.energy(bits)  # Q(x) from the operator
h.qubo, h.ising  # the coefficient layers it came from
```

`CostHamiltonian` stores nothing twice. The offset, qubit count and scale are read from the
operator, and its constructor rejects an operator whose identity term or size disagrees with the
Ising model. The scale rule is the public `qiskit_operator.hamiltonian_scale`; `CostHamiltonian.scale`
and `circuit.py` both call it, so `qiskit_operator` never imports `circuit`.

## 6. Verification (tests)

| Check | Test file |
|---|---|
| Hand-computed coefficients: one variable, negative pair, reversed and duplicate pairs, x² folding, zero terms | `test_qaoa_ising_operator.py` (A) |
| Q = E₀ + ⟨x\|H′\|x⟩ on every state; the offset not applied twice (uniform state and γ = β = 0 circuit) | `test_qaoa_ising_operator.py` (B) |
| 5-location operator: 16 qubits, 101 unique terms, offset, all 24 tours, Brute Force optimum, mapping, scale | `test_qaoa_ising_operator.py` (C) |
| All 65,536 states: operator vs QUBO vs Ising, max error < 1e-9 | `test_qaoa_ising_operator.py` (D), `test_qaoa_real_hamiltonian.py` |
| Random QUBOs (1–7 variables, negative, zero and duplicate coefficients) vs Qiskit's dense diagonal | `test_qaoa_ising_operator.py` (E) |
| Known bitstrings vs `Statevector.from_label`, single-Z and ZZ signs, decoder round trip, reversed order detected | `test_qaoa_ising_operator.py` (F) |

**Timing** (real instance, median): QUBO → Ising 0.06 ms; Ising → `SparsePauliOp` 1.6 ms; matrix →
operator 2.1 ms; all 65,536 diagonal energies 69 ms. Nothing here needs optimising.
