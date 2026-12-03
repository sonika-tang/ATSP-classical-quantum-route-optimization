# Five-location QAOA: implementation and simulator experiments

This document covers the complete 16-qubit QAOA path: Hamiltonian, circuit, optimizer,
measurement, decoding and penalty experiments. The Hamiltonian derivation is in
[`qaoa_real_hamiltonian_milestone.md`](qaoa_real_hamiltonian_milestone.md).

> **Historical record.** The penalty experiment described in sections 3 and 11–13
> (`atsp.qaoa.real_experiment`, results in `results/qaoa_real/`) has been **retired**: the script
> and its result files are no longer in the repository. Its numbers are kept here as a record of
> what was observed. The current, supported experiment is the optimizer × simulator benchmark
> (COBYLA, SPSA, Adam on Aer and Reference): see [`qaoa_optimizers.md`](qaoa_optimizers.md)
> section 6 and `results/QAOA_Benchmark/REPORT.md`. The implementation sections (Hamiltonian,
> circuit, optimizer, measurement, decoding) still describe the current code.

Statements are labelled by how they are known:

- **[Theory]** follows from the formulas.
- **[Validated]** checked numerically, exhaustively or exactly, by the test suite.
- **[Observed]** seen in a few simulator runs. It may change with other seeds or budgets.

**Main results.** The 16-qubit pipeline runs end to end. QAOA samples valid routes far more often
than uniform random sampling does, and all p = 2 runs sampled the optimal route (44.085 km). However,
**among valid routes it shows almost no preference for short ones**, so it has mostly learned the
constraints and not the distances. No quantum advantage is claimed: Brute Force solves this
instance exactly by checking 24 routes.

## 1. Problem

Five locations, location 0 (CADT) fixed as start and end, driving distances in km from
`data/phnom_penh_matrix.csv` (unchanged, asymmetric).

| Quantity | Value |
|---|---:|
| Variables = qubits | 16 |
| Assignments / valid / invalid | 65,536 / 24 / 65,512 |
| Brute Force optimum | 0 → 2 → 4 → 3 → 1 → 0 = 44.085 km |
| Second best | 0 → 1 → 3 → 4 → 2 → 0 = 44.651 km (+0.566 km) |
| Mean over the 24 routes | 51.417 km |

## 2. Hamiltonian

x[i, t] = 1 if city i is visited at position t. The order is city-major,
`index = (city - 1) * 4 + position`, and variable i is qubit i.

$$
Q(x)=C(x)+\lambda\,(P_{\text{position}}+P_{\text{city}}),\qquad x_i=\frac{1-Z_i}{2}
$$

$$
H_C=E_0 I+\sum_i h_i Z_i+\sum_{i<j}J_{ij}Z_iZ_j
$$

**[Validated]** 101 Pauli terms (1 I, 16 Z, 84 ZZ). QUBO, Ising and Pauli energies agree on all
65,536 assignments. All 24 valid energies equal `tour_cost`.

## 3. Penalty weight

**[Theory]** λ > C_max / P_min = 58.823 / 2 = 29.4115 is sufficient for every valid assignment to
lie below every invalid one. The suggested penalty weight (provisional) is 1.25 × that bound,
36.764375 (`analyze_penalty(...).suggested_penalty_weight`, stored as `candidate` in the
retired experiment's schema-1 `penalty_analysis.json`).

**[Validated]** the retired experiment's `verify_energy_spectrum` rebuilt the operator for each λ and evaluated all 65,536
energies. In all cases the ground state is the optimal route and every valid assignment is below
every invalid one:

| λ | Minimum valid | Maximum valid | Minimum invalid | Above sufficient bound |
|---:|---:|---:|---:|---|
| 20 | 44.085 | 58.823 | 59.780 | no |
| 22 | 44.085 | 58.823 | 63.780 | no |
| 25 | 44.085 | 58.823 | 69.780 | no |
| 28 | 44.085 | 58.823 | 75.780 | no |
| 32 | 44.085 | 58.823 | 83.780 | yes |
| 36.764375 | 44.085 | 58.823 | 93.309 | yes |

"No" is not an error: the bound is sufficient, not necessary. The exact threshold is 19.5215.

**λ is never implied for the real matrix.** `build_cost_hamiltonian` no longer has a default of 20:
omitting λ is accepted only for a 4-location matrix and raises `ValueError` otherwise. `run_qaoa`
always requires it.

## 4. From Hamiltonian to circuit

```python
from atsp.core import PHNOM_PENH_MATRIX_PATH, load_matrix
from atsp.qaoa.penalty import analyze_penalty
from atsp.qaoa.solver import run_qaoa

matrix = load_matrix(PHNOM_PENH_MATRIX_PATH)
penalty_weight = analyze_penalty(matrix).suggested_penalty_weight

run = run_qaoa(
    matrix,
    penalty_weight=penalty_weight,
    reps=1,
    restarts=1,
    shots=4096,
    seed=0,
    maxiter=60,
)
print(run.report())  # optimizer outcome, angles, scale, energies
print(run.metrics["best_tour"], run.metrics["best_cost"])
```

The existing solver was extended, not duplicated. It already accepted any diagonal operator.

## 5. Circuit construction

The current circuit reference (CostHamiltonian input, Estimator vs Sampler circuits, labelled
resource counts for p = 1–3) is [qaoa_circuit.md](qaoa_circuit.md); the figures below agree with it.

`build_qaoa_ansatz` returns the logical circuit and `build_qaoa_circuit` transpiles it to
`cx, rz, sx, x`:

| | p = 1 | p = 2 |
|---|---:|---:|
| Qubits | 16 | 16 |
| Logical gates | 16 H, 16 RZ, 84 RZZ, 16 RX | 16 H, 32 RZ, 168 RZZ, 32 RX |
| Transpiled depth | 96 | 144 |
| Transpiled gates (CX) | 396 (168) | 744 (336) |
| Parameters | 2 | 4 |

## 6. Cost and mixer

$$
U_C(\gamma)=e^{-i\gamma H_C},\qquad U_M(\beta)=e^{-i\beta\sum_q X_q}
$$

On the normalized operator this gives RZ(2γhᵢ/s), RZZ(2γJᵢⱼ/s) and RX(2β), with s the scale of
section 8. The identity term creates no gate. It is kept as the circuit's global phase and in every
energy.

**[Validated]** in `tests/test_qaoa_circuit.py`, for both the toy and the real problem:

- every h and J appears with the right sign and factor of two, and RX(2β) acts on every qubit;
- the full bound statevector for p = 1 and 2 equals a NumPy reference state built from
  `calculate_ising_energy`, **including the global phase**, within 1e-9;
- computational-basis states (best route, worst route, all-zero, single-variable) receive exactly
  e^{−iγE(x)/s}. The single-variable state has a different energy from its mirror image, so a
  reversed qubit order would fail;
- the state is normalized, no parameter is left unbound, and all angles are independent.

No dense operator or unitary is built. Six deliberate faults (negated cost, halved cost, missing ZZ,
reversed qubits, missing H, mixer on one qubit fewer) were injected in memory. All six fail the new
tests; five of them passed the earlier ones.

## 7. Parameters

Qiskit orders parameters by name, so a vector is [β₀ … β₍p−1₎, γ₀ … γ₍p−1₎]. `split_params` and
`join_params` convert by name, so callers never rely on positions. Each layer has its own β and γ.

## 8. Energy normalization

The circuit uses H_C / s, where s is the largest |coefficient| among the non-identity terms. It is
computed from each operator and never reused between problems:

| Problem | s |
|---|---:|
| Toy, λ = 20 | 24.25 |
| Real, λ = 20 / 22 / 25 | 54.67575 / 58.67575 / 64.67575 |
| Real, λ = 28 / 32 / 36.764375 | 70.67575 / 78.67575 / 88.20450 |

$$
\gamma_{\text{physical}}=\gamma/s,\qquad E_{\text{normalized}}=E_{\text{physical}}/s
$$

`cost_op` itself is never modified. The optimizer minimizes the **physical** expected energy. s is a
positive constant, so the normalized energy has the same minimizer. `report()` contains both, and tests
check the conversion. A normalized γ means a different physical evolution for each λ.

## 9. Optimizer and convergence reporting

COBYLA on the exact expected energy (the experiments below used `StatevectorEstimator`; the
current default is Aer, see section 10), with seeded random starts (β in [0, π], γ in
[0, 2π]). `initial_betas` / `initial_gammas` set the first start. `maxiter` is the number of objective
evaluations allowed per restart.

Each restart is stored as an `OptimizerRun` with `success`, `status`, `message`, `nfev`, start and
final values, and a `termination`:

| `termination` | Meaning |
|---|---|
| `converged` | SciPy reports success and every evaluated energy was finite |
| `max_evaluations` | The evaluation limit was reached |
| `other` | Anything else, e.g. a non-finite energy |

**Converged means that COBYLA's trust region became small, i.e. a local minimum.** It does not mean
the global minimum or the optimal route.

## 10. Measurement and decoding

Sampling uses `StatevectorSampler` (4096 shots). `decode_counts` reverses each string (qubit 0 is
rightmost), rejects invalid assignments, and scores valid routes with `tour_cost`. The penalized
energy is never used as a distance.

> **Simulator change (after these experiments).** The code now defaults to Qiskit Aer's
> `EstimatorV2` and `SamplerV2` (statevector method) instead of `StatevectorEstimator` /
> `StatevectorSampler`. Energies agree to about 1e-11 (both exact, precision 0); one 16-qubit
> evaluation drops from about 0.6–1.0 s to about 0.05–0.1 s. Sampled counts and COBYLA paths for a
> given seed differ, because Aer uses a different random generator and COBYLA amplifies
> 1e-12 energy differences. The (now retired) penalty-experiment results were produced with the
> old primitives, which remain available as `run_qaoa(..., simulator="reference")`. Before the
> experiment was retired, re-running its recorded runs this way reproduced every stored field
> (see [`qaoa_cleanup_and_backend_maintenance.md`](qaoa_cleanup_and_backend_maintenance.md)).

**[Validated]** all 24 routes decode with their distance. Empty, missing-city, duplicate-city,
empty-position and shared-position strings get no route and no cost. Reading the optimal string without
reversal would give another valid route (55.147 km); a test covers this.

## 11. Sampling baseline

**[Theory]** uniform random bitstrings, 4096 shots:

| | Valid | Optimal |
|---|---:|---:|
| Probability per shot | 24/65536 = 0.0366% | 1/65536 = 0.00153% |
| Expected samples | 1.5 | 0.0625 |
| P(at least one) | 77.69% | 6.06% |

**[Observed]** two simulated uniform draws (seeds 0 and 1) gave 1 valid sample each, 0 optimal, best
45.798 km.

A second baseline matters: choosing uniformly **among the 24 valid routes** gives the optimum with
probability 1/24 = 4.17% and a mean of 51.417 km.

## 12. Penalty experiments

The (since retired) `python -m atsp.qaoa.real_experiment` ran in full. Screening: p = 1, six λ, seeds 0 and 1, one restart,
at most 60 evaluations. Follow-up: p = 2, two λ, seeds 0 and 1, at most 100 evaluations. 4096 shots each.

The follow-up λ were selected by a rule fixed before the results were known: the rank sum of exact
P(valid), exact P(optimal) and energy progress, averaged over the seeds.

Raw energies cannot be compared between λ, because λ changes the energy of every invalid
assignment. *Progress* = (E₀ − E_final) / (E₀ − 44.085) is 0 for the uniform superposition and 1 for the
ground state. It is only a rough guide, because the shape of the spectrum also depends on λ.

**[Observed]** screening, p = 1:

| λ | Seed | Evaluations | Termination | E initial | E final | Progress | Valid | Valid % | Optimal shots | Exact P(opt) | Best km (gap) | Mean valid km |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | 0 | 49 | converged | 409.84 | 112.91 | 0.828 | 78 | 1.904 | 4 | 0.0871% | 44.085 (0%) | 50.120 |
| 20 | 1 | 53 | converged | 444.75 | 273.03 | 0.428 | 7 | 0.171 | 0 | 0.0033% | 44.994 (2.06%) | 50.491 |
| 22 | 0 | 47 | converged | 439.32 | 121.15 | 0.822 | 81 | 1.978 | 6 | 0.0905% | 44.085 (0%) | 50.468 |
| 22 | 1 | 43 | converged | 477.21 | 255.87 | 0.510 | 5 | 0.122 | 1 | 0.0040% | 44.085 (0%) | 51.317 |
| 25 | 0 | 47 | converged | 483.49 | 191.86 | 0.692 | 89 | 2.173 | 7 | 0.0968% | 44.085 (0%) | 50.215 |
| 25 | 1 | 43 | converged | 526.13 | 234.71 | 0.603 | 5 | 0.122 | 0 | 0.0064% | 44.651 (1.28%) | 54.260 |
| 28 | 0 | 42 | converged | 527.65 | 212.54 | 0.681 | 89 | 2.173 | 4 | 0.1071% | 44.085 (0%) | 51.760 |
| 28 | 1 | 60 | **max_evaluations** | 575.29 | 222.38 | 0.662 | 7 | 0.171 | 0 | 0.0084% | 44.994 (2.06%) | 55.063 |
| 32 | 0 | 44 | converged | 586.57 | 161.15 | 0.802 | 89 | 2.173 | 4 | 0.1000% | 44.085 (0%) | 51.208 |
| 32 | 1 | 55 | converged | 641.18 | 220.11 | 0.703 | 4 | 0.098 | 0 | 0.0089% | 51.130 (15.98%) | 54.449 |
| 36.764375 | 0 | 45 | converged | 656.82 | 179.81 | 0.797 | 104 | 2.539 | 4 | 0.1023% | 44.085 (0%) | 51.227 |
| 36.764375 | 1 | 31 | converged | 720.06 | 231.82 | 0.719 | 28 | 0.684 | 1 | 0.0195% | 44.085 (0%) | 51.524 |

Selected: λ = 36.764375 and λ = 28.

**[Observed]** follow-up, p = 2:

| λ | Seed | Evaluations | Termination | E initial | E final | Progress | Valid | Valid % | Optimal shots | Exact P(opt) | Best km (gap) | Mean valid km |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 36.764375 | 0 | 100 | max_evaluations | 442.85 | 178.37 | 0.799 | 84 | 2.051 | 5 | 0.0824% | 44.085 (0%) | 50.567 |
| 36.764375 | 1 | 100 | max_evaluations | 697.59 | 178.00 | 0.800 | 102 | 2.490 | 5 | 0.1027% | 44.085 (0%) | 51.330 |
| 28 | 0 | 100 | max_evaluations | 364.38 | 143.69 | 0.811 | 73 | 1.782 | 1 | 0.0737% | 44.085 (0%) | 51.428 |
| 28 | 1 | 100 | max_evaluations | 517.30 | 140.24 | 0.818 | 142 | 3.467 | 3 | 0.1255% | 44.085 (0%) | 51.479 |

Invalid samples are 4096 minus the valid ones. All values, including angles, were recorded in
`results/qaoa_real/`, which has since been retired with the experiment:

| File | Content |
|---|---|
| `penalty_analysis.json` | Bounds, feasibility per λ, baselines, budgets |
| `qaoa_runs.csv` | One row per run |
| `penalty_comparison.csv` | Seed means per λ and stage |
| `best_runs.json` | Best runs per stage |
| `experiment_summary.md` | Generated tables |


## 13. Comparison with Brute Force and the baselines

| | Uniform bitstrings | p = 1 (range) | p = 2 (range) | Brute Force |
|---|---:|---:|---:|---:|
| Valid samples in 4096 | 1.5 expected | 4 – 104 | 73 – 142 | – |
| Exact P(valid) | 0.0366% | 0.106% – 2.46% | 1.61% – 3.53% | – |
| Exact P(optimal) | 0.00153% | 0.0033% – 0.107% | 0.074% – 0.126% | – |
| Runs that sampled the optimum | 6% expected | 8 of 12 | 4 of 4 | always |
| Exact mean valid distance | 51.417 km | 51.00 – 53.06 km | 51.12 – 51.80 km | 44.085 km |
| **P(optimal given valid)** | **4.17%** | **3.1% – 5.2%** | **3.6% – 4.6%** | 100% |

- **[Observed] Validity improves strongly.** At p = 2, P(valid) is about 44–96 times the uniform value.
- **[Observed] Distance is hardly used.** P(optimal given valid) stays near 1/24, and the mean valid
  distance stays near the 51.417 km of a random valid route. The optimum appears because many valid
  routes are drawn: 89 random valid routes would already contain it with probability
  1 − (23/24)⁸⁹ ≈ 98%. Sampling 44.085 km is therefore **not** evidence that QAOA found it by optimizing
  distance.
- **[Observed] Final energies of 113–273 remain far above 44.085.** The states are still mostly invalid.

A plausible cause is the penalty scale: valid routes span 14.7 km, while the energies span thousands.
It has not been tested separately.

## 14. Limitations

- **Two seeds are too few to rank λ.** The starting point matters more than λ: at p = 1, seed 0 gives
  78–104 valid samples at every λ and seed 1 gives only 4–28. Runs also settle in different local minima
  (for seed 0, β ≈ 2.65 for some λ and 2.09 for others). The experiment does not establish a best λ.
  λ = 36.764375 and 28 were only the highest ranked here.
- **Seeds are shared but the physical starts differ.** The same normalized start is used for each λ,
  so γ_physical differs.
- **All p = 2 runs hit the 100-evaluation limit.** Their results are not converged.
- **p = 2 was not always better than p = 1.** For λ = 36.764375, seed 0, the exact P(valid) fell from
  2.30% to 1.85%.
- **Optimal counts are small** (0–7 shots), so use the exact probabilities for comparison.
- **The selection rule and `exact_*` columns use the full statevector**, which is available only in a simulator.
- **No noise model or hardware run.** The circuits have 168 and 336 CX gates and assume all-to-all
  connectivity.
- **The 4-location λ default is recognized by matrix size**, not by the toy matrix's values.

Suggested next steps: more seeds and restarts, a larger p = 2 budget, starting p = 2 from the best p = 1
angles (`initial_betas` / `initial_gammas`), and checking whether distance preference improves for p ≥ 3 or with a
constraint-preserving mixer.

> **Since these experiments:** starting each depth from the previous one is implemented as layerwise
> INTERP initialization (`run_qaoa(..., initialization="layerwise")`, `optimizer.optimize_layerwise`).
> It has a 16-qubit smoke test but has **not** been used in the penalty experiment, so no result above
> depends on it.
