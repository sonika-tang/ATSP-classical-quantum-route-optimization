# QAOA circuit (5-location reference)

How `src/atsp/qaoa/circuit.py` turns the verified cost Hamiltonian into the QAOA circuit. It
covers the initial state, cost and mixer layers, scaling, parameter order, the Estimator and
Sampler circuits, and resource counting. The Hamiltonian itself (QUBO → Ising →
`SparsePauliOp`, the offset and bit order) is documented in
[qaoa_qubo_to_ising.md](qaoa_qubo_to_ising.md).

Real instance: 5 locations, start fixed at 0, a 4 × 4 one-hot assignment, so 16 qubits.
λ = 36.764375, E₀ = 712.2375, 101 Pauli terms (1 identity, 16 Z, 84 ZZ), s = 88.2045.

## 1. Data flow

```
matrix ─► qiskit_operator.build_cost_hamiltonian_model   CostHamiltonian (preferred input)
          (or build_cost_hamiltonian → bare SparsePauliOp, still accepted)
       ─► circuit.build_qaoa_circuit(h, p)               (estimator circuit, s)
            build_qaoa_ansatz: qaoa_ansatz(H_C / s, reps=p)   logical: h, rz, rzz, rx
            transpile_to_basis                                cx, rz, sx, x
       ─► optimizer.optimize(circuit, cost_operator(h))  minimizes the UNSCALED ⟨H_C⟩
       ─► circuit.measured_circuit(circuit)              sampler copy (solver.sample_counts)
       ─► solver.decode_counts                            bitstring → tour
```

`circuit.py` builds and describes circuits only. It chooses no optimizer or simulator. Any V2
Estimator or Sampler from `primitives.py` (Aer or Reference) runs the same circuit.

### Experimental depths vs circuit-verification depths

| Purpose | Depths | Where |
|---|---|---|
| **Experiments and the final application** | **p = 2 (primary)** and **p = 1 (comparison)** only | `experiments.optimizer_simulator_benchmark.DEPTHS = (1, 2)`; the frozen v1 benchmark in `results/archive/old_benchmark_v1/`; benchmark v2 (`docs/qaoa_benchmark_v2.md`) also uses p = 1, 2 |
| Circuit verification (unit tests only) | p = 1, 2, 3 (state, angles, energies, resources, gradients); up to 11 (parameter order only) | `tests/test_qaoa_circuit_construction.py`, `tests/test_qaoa_circuit.py` |

The circuit code is generic in p because the mathematics is the same at every depth. Testing
p = 3 checks layer-by-layer angles and parameter order beyond the two experimental depths. It
is **not** an experimental configuration: no benchmark, result or application setting uses p = 3.
The p = 3 rows in the resource table (section 7) are circuit-size facts, not experiment results.

## 2. Formulation

$$H_C = c_0 I + \sum_i h_i Z_i + \sum_{i<j} J_{ij} Z_i Z_j,\qquad H_B = \sum_{q=0}^{15} X_q$$

$$U_C(\gamma) = e^{-i\gamma H_C/s},\qquad U_B(\beta) = e^{-i\beta H_B}$$

$$|\gamma,\beta\rangle = \prod_{\ell=1}^{p} U_B(\beta_\ell)\,U_C(\gamma_\ell)\,|+\rangle^{\otimes 16}$$

The circuit is built by `qiskit.circuit.library.qaoa_ansatz(H_C / s, reps=p)`, which produces:

| Part | Gates | Angle |
|---|---|---|
| Initial state | one `h` per qubit, once | none |
| Cost layer ℓ, term h_i Z_i | `rz` on qubit i | 2 γ_ℓ h_i / s |
| Cost layer ℓ, term J_ij Z_i Z_j | `rzz` on (i, j) | 2 γ_ℓ J_ij / s |
| Cost layer ℓ, identity c₀ I | none: global phase e^{−iγ_ℓ c₀/s} | none |
| Mixer layer ℓ | one `rx` per qubit | 2 β_ℓ |

These match Qiskit's definitions RZ(θ) = e^{−iθZ/2}, RZZ(θ) = e^{−iθZ⊗Z/2} and
RX(θ) = e^{−iθX/2}. Each layer applies the cost terms first and then the mixer. Cost gates
depend only on γ_ℓ and mixer gates only on β_ℓ. Tests check every angle layer by layer at p = 3.

**Identity term.** It becomes only the global phase −γ c₀ / s (−8.0748 γ for the real instance),
which no expectation value or measurement can detect. A circuit built without the identity
prepares the same state up to that phase. The Estimator, however, is given the full `H_C` with
the identity, so the offset appears in energies **exactly once**. It is never added again.

The mixer is the standard X mixer. No constraint-preserving mixer is used.

## 3. Hamiltonian input

`build_qaoa_ansatz` and `build_qaoa_circuit` accept either type:

| Input | Operator used | Scale used |
|---|---|---|
| `CostHamiltonian` (recommended) | `h.operator` | `h.scale` |
| `SparsePauliOp` (backward compatible) | the operator itself | `hamiltonian_scale(op)` |

Both are computed by the same rule, so they give a gate-for-gate identical circuit (tested for
p = 1, 2, 3 on the toy and real instances). `cost_operator(h)` returns the unscaled operator to
give the Estimator or optimizer. For a `SparsePauliOp` it returns the operator unchanged. Any
other type raises `TypeError`.

## 4. Scaling

`qiskit_operator.hamiltonian_scale(op)` is the single scaling rule. It returns the largest
|coefficient| among the non-identity terms (24.25 for the toy instance at λ = 20, 88.2045 for the
real instance). It lives next to `identity_mask`, and both `CostHamiltonian.scale` and
`circuit.py` call it. Earlier, `CostHamiltonian.scale` imported the private
`circuit._scale_factor` lazily to avoid an import cycle. That function is gone, and
`qiskit_operator` no longer imports `circuit`.

- The circuit evolves exp(−iγ H_C/s), so γ_physical = γ / s. Scaling `H_C` by any factor k changes
  s by k and leaves the circuit unchanged.
- **Energies are never scaled.** The optimizer's objective is ⟨ψ|H_C|ψ⟩ with the unscaled `H_C`
  (offset included), in km. Since s > 0 is a constant, scaling changes only the angle
  convention, not the minimizer. `normalized_final_energy = E / s` is a reported value only.

## 5. Depth and parameters

`reps` is Qiskit's name for the depth p. The experiments use only p = 1 and p = 2 (section 1).
The builder itself accepts any integer ≥ 1 (`check_reps`), so verification tests can go deeper; 0,
negative values, floats, booleans and strings raise `ValueError`. The circuit has 2p
parameters, ordered like `circuit.parameters`:

    [β₀, …, β_{p−1}, γ₀, …, γ_{p−1}]

Qiskit sorts parameters by vector name (β before γ) and then by **numeric** index, so β[10]
follows β[9]. This is tested up to p = 11. Every consumer uses this order: `random_initial_point`, the
optimizers, `gradients.gate_parameter_map` (gradient component k = ∂E/∂`parameters[k]`, tested
at p = 3), saved `OptimizerRun.params`, and the benchmark records.

| Helper | Purpose |
|---|---|
| `split_params(circuit, x)` | `x` → (betas, gammas), each in layer order |
| `join_params(circuit, betas, gammas)` | the inverse |
| `bind_params(circuit, x)` | a bound copy (checks the length first; the input is unchanged) |
| `check_params(circuit, x)` | `x` as floats; rejects the wrong length |
| `parameter_kind(p)` | `"β"` or `"γ"` |

All of them convert by parameter kind, never by position, so nothing is reordered silently.

## 6. Estimator and Sampler circuits

| Circuit | Built by | Measurements | Used by |
|---|---|---|---|
| Estimator | `build_qaoa_circuit` | none (0 classical bits) | `optimizer.expected_energy`, `ObjectiveEvaluator`, gradients |
| Sampler | `measured_circuit(circuit)` | `measure_all` on every qubit, clbit k = qubit k | `solver.sample_counts` |

There is one construction. The Sampler circuit is a copy of the Estimator circuit with
measurements added, and the Estimator circuit is never modified. `measured_circuit` refuses a
circuit that already has measurements or classical bits. A measured Qiskit bitstring shows
qubit 0 as its **rightmost** character, and `decode_counts` reverses it. The optimal route
0‑2‑4‑3‑1‑0 is measured as `0010010000011000` and decodes back to (2, 4, 3, 1), 44.085 km
(tested end to end with the Reference sampler).

## 7. Resource counting

`resource_counts(circuit, source)` labels each count with where it comes from.
`qaoa_resource_report(h, p)` builds the logical, transpiled and measured circuits once and
reports all three, along with the transpilation settings. The settings are fixed:
`BASIS_GATES = ["cx", "rz", "sx", "x"]` (defined in `atsp.core` and shared with Grover, so
their gate counts compare), `TRANSPILE_OPTIMIZATION_LEVEL = 1` and
`TRANSPILE_SEED = 0`. The seed changes nothing here (level 1 without a coupling map is
deterministic), but it makes reproducibility explicit.

Fields: `source`, `qubits`, `clbits`, `depth`, `gates` (`circuit.size()`: barriers excluded,
measurements included), `two_qubit_gates`, `measurements`, `parameters`, `gate_counts`.

Real instance (16 qubits). p = 1 and 2 are the experimental depths; p = 3 is shown only as a
circuit-verification reference:

| p | Logical depth / gates / 2q | Transpiled depth / gates / CX | Measured depth / gates |
|---|---|---|---|
| 1 (comparison) | 32 / 132 / 84 | 96 / 396 / 168 | 97 / 412 |
| 2 (primary) | 48 / 248 / 168 | 144 / 744 / 336 | 145 / 760 |
| 3 (verification only) | 68 / 364 / 252 | 204 / 1092 / 504 | 205 / 1108 |

Logical: 16 H, plus per layer 16 RZ, 84 RZZ and 16 RX. After transpilation each RZZ becomes 2 CX.
The measured circuit adds 16 measurements and one level of depth. These counts describe circuit
size only. Simulator wall-clock time is never reported as quantum hardware time.

`circuit_resources_with_gate_counts` (`qubits`, `depth`, `gates`, `gate_counts`) is unchanged,
because run results, the API (`circuit_depth`, `gate_count`, `cx_count`) and the benchmark
records already use it. It describes the **transpiled Estimator** circuit.

## 8. Verification

The depths below are circuit-verification depths (section 1), not experimental configurations.

| Check | Test file |
|---|---|
| Exact statevector vs a NumPy reference at p = 1, 2, including global phase; cost-layer phases of basis states; mixer on every qubit; summed RZ/RZZ angles | `test_qaoa_circuit.py` |
| `CostHamiltonian` = `SparsePauliOp` circuit; one public scale rule and no import cycle; scale invariance; H layer; \|+⟩ at zero angles for p = 1–3 and for another matrix; per-layer RZ/RZZ/RX angles at p = 3; γ only in cost gates, β only in mixer gates; identity = global phase; state vs reference at p = 1–3 (up to global phase); unscaled energy with the offset once; parameter count and order up to p = 11; invalid depths; binding; gradient order at p = 3; no measurements in the Estimator circuit; Sampler measures qubit k into clbit k; a known bitstring decodes to its tour; resource report and reproducibility | `test_qaoa_circuit_construction.py` |
| Offset applied once; identity only a global phase; `CostHamiltonian.scale` equals the circuit scale | `test_qaoa_ising_operator.py` |
| Exact parameter-shift gradients | `test_qaoa_gradients.py` |
