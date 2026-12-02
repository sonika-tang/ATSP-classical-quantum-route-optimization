# QAOA classical optimizers

QAOA has two halves. The quantum half prepares
|ψ(β, γ)⟩ = e^{−iβ_p B} e^{−iγ_p H_C/s} ⋯ e^{−iβ_1 B} e^{−iγ_1 H_C/s} |+⟩^n
and measures the energy E(θ) = ⟨ψ(θ)|H_C|ψ(θ)⟩. The classical half searches the 2p angles
θ = (β_1..β_p, γ_1..γ_p) for a low energy. This document covers the classical half: the five
optimizers the project supports, how they are compared fairly, and how to read the results.

Nothing else changed. The Hamiltonian, penalty weight, identity offset, γ normalization
(γ_physical = γ / s), circuit, sampling and route decoding are the ones validated in the
earlier milestones. Every optimizer minimizes **the same objective**: the exact expected energy
of the same transpiled circuit, in the same parameter order (`[β…, γ…]`).

## 1. Why the optimizer matters

E(θ) is a smooth but non-convex function with many local minima, flat regions (plateaus) and
narrow valleys. With 2p parameters and an exact objective, an optimizer can:

- stop in a different local minimum from the same start;
- spend its budget differently: many cheap steps, or few expensive, well-informed ones;
- stall on a plateau. On the toy problem one start sits near the uniform-superposition energy:
  COBYLA stops at 140.5, while Adam (learning rate 0.2) reaches about 81 from the same point.

How well an optimizer does depends on the Hamiltonian, the depth p, the initialization, the
simulator, shot noise, hardware noise and the evaluation budget. **No optimizer is best
everywhere**, and results from one instance and a few seeds are indicative only.

## 2. The optimizers

| Identifier | Method | Uses gradients | Implementation |
|---|---|---|---|
| `COBYLA` (default) | Linear-approximation trust region (Powell 1994) | No | `scipy.optimize.minimize`; the original path, unchanged |
| `NELDER_MEAD` | Simplex reflections and contractions (Nelder & Mead 1965) | No | scipy |
| `POWELL` | Line searches along a set of conjugate directions (Powell 1964) | No | scipy |
| `SPSA` | Stochastic gradient approximation (Spall 1992, 1998) | Estimate, two evaluations | `atsp.qaoa.optimizers.run_spsa` |
| `ADAM` | Adaptive first-order (Kingma & Ba 2015) | Exact (default) or finite differences | `atsp.qaoa.optimizers.run_adam` |

The installed Qiskit 2.6 no longer ships `qiskit.algorithms`, and `qiskit_algorithms` is not a
dependency of this project. Its SPSA, ADAM and gradient classes are therefore unavailable.
SPSA and Adam are implemented in about 100 lines instead of adding a dependency. They follow
the published update rules and are tested.

### COBYLA
Builds a linear model of E from the last 2p + 1 points inside a trust region, and shrinks the
region from `rhobeg` towards `tol`. It needs about one objective evaluation per step and no
gradients. With default settings the call is identical to the original code, and the
historical results still reproduce bit for bit.

### Nelder–Mead
Keeps 2p + 1 points (a simplex) and replaces the worst one by reflection, expansion,
contraction or shrinking. It is robust and derivative-free, but slow in many dimensions.
`adaptive` uses the dimension-dependent coefficients of Gao & Han (2012).

### Powell
Minimizes along each direction of a direction set in turn (a line search per direction), then
updates the set. It is derivative-free, and line searches can use many evaluations. No
gradient is ever supplied to it.

### SPSA
Each step draws a random direction Δ ∈ {±1}^{2p} and estimates the gradient from **two**
energies, whatever the number of parameters:

ĝ_k = [E(θ + c_k Δ) − E(θ − c_k Δ)] / (2 c_k) · Δ,  θ ← θ − a_k ĝ_k,
a_k = a / (k + A)^α, c_k = c / k^γ (Spall's gains, α = 0.602, γ = 0.101).

- **ĝ is a stochastic estimate,** not the gradient: its expectation is close to ∇E, but a
  single estimate can point the wrong way. It is reported as a "stochastic gradient
  evaluation", never as an exact gradient.
- **Learning rate.** If `learning_rate` is left empty, a is calibrated, as in Qiskit's SPSA: 5
  extra perturbation pairs at the start set a so that the first step moves each angle by about
  2π/10. These 10 evaluations are charged to the budget.
- **Blocking.** `blocking` evaluates each candidate point (one more evaluation per step) and
  rejects steps that raise the energy.
- **Randomness.** The directions come from their own random stream: `seed`, or a seed derived
  from the run seed and recorded in `optimizer_seed`. The start points are therefore identical
  to those of every other optimizer.
- **Termination.** SPSA has no convergence test. It ends after `maxiter` steps or when the
  budget runs out.

### Adam
Moving averages of the gradient (m) and of its square (v), with bias correction:
θ ← θ − η m̂ / (√v̂ + ε). The first step moves every angle by about η, whatever the gradient's
size. The energy is evaluated at every iterate (one evaluation per step), and the run stops when
a step is shorter than `tol`.

## 3. Adam's gradient

**The naive rule is wrong.** The two-term parameter-shift rule
dF/dt = [F(t + π/2) − F(t − π/2)]/2 is exact for a gate e^{−i t P/2} whose generator P/2 has the
two eigenvalues ±1/2 (Mitarai et al. 2018; Schuld et al. 2019). A QAOA parameter is *shared*:
γ_k enters every cost gate with a different coefficient (2γ_k h_i/s, 2γ_k J_ij/s). E(γ_k) is
therefore a trigonometric sum with many non-integer frequencies (Wierichs et al. 2022), and
shifting γ_k itself by ±π/2 gives a wrong value. The test
`test_naive_shared_parameter_shift_is_wrong` shows errors as large as the gradient itself
(e.g. 2,759 on the real problem).

**What is implemented** (`atsp.qaoa.gradients.PARAMETER_SHIFT`, the default):

1. In the transpiled circuit the objective evaluates, every parameter occurrence is an `rz` gate
   whose angle is linear in one parameter: t_g = a_g θ_k + b_g. There are 48 such gates on the
   toy and 116 on 16 qubits at p = 1, and twice as many at p = 2.
2. Each gate gets its own angle (`gate_parameter_map`). The two-term rule is exact for each
   one.
3. The chain rule combines them:
   ∂E/∂θ_k = Σ_g a_g [F(t + π/2 e_g) − F(t − π/2 e_g)] / 2.

This costs **2 G circuit executions per gradient**: 96 on the toy at p = 1, 232 on 16 qubits at
p = 1 and 464 at p = 2. All of them go to the estimator as one batched call, about 4 s on
16 qubits with Aer.

**Validation** (`tests/test_qaoa_gradients.py`), on the toy at p = 1 and 2 and on the real
problem at p = 1:
- **Unrolled circuit:** the gate-unrolled circuit reproduces E to 1e-9.
- **Agreement:** the gradient agrees with an independent reference, central differences of the
  exact `Statevector` energy, to within 1e-6 of the largest component. That tolerance is set by
  the reference's own O(h²) error; the observed differences are 3e-8 to 6e-7 on gradients of
  100 to 2,759.
- **Shape and order:** dimensions, finiteness and parameter order (β first, then γ) are checked.
- **Direction:** a small step along −∇E lowers E by the first-order amount.
- **Simulators:** Aer and the reference estimator give the same gradient.
- **Rule itself:** a single-gate check of the rule (d⟨Z⟩/dt of RY(t)|0⟩ = −sin t) passes.

**Shot noise.** Both simulators compute exact expectation values (precision 0), so these
gradients are exact up to floating point. With a shot-based estimator each term would be an
unbiased estimate with variance of about σ²/shots, which Adam's moving averages partly smooth.
Such a gradient must then be described as an estimate.

**`finite_difference`** (optional) uses central differences of E with step h:
2 × 2p evaluations per gradient, error O(h²). It is approximate, valid only because the
objective is exact, and labelled as such. With shot noise its error would grow like σ/h.

## 4. Budget and counters

All optimizers share one budget, `maxiter` (per restart), counted in **circuit executions**:
one expectation value of one circuit at one parameter point. A parameter-shift gradient costs
2G executions, an SPSA step 2, a COBYLA step 1. The shared `ObjectiveEvaluator` refuses to go
over the budget: an optimizer that needs more stops with `termination = "max_evaluations"`.
For COBYLA the budget is its `maxiter`, as before.

Reported for every run (`OptimizerRun`, `QAOARunResult.report()`, API `result.optimizer`):

| Field | Meaning |
|---|---|
| `nfev` (`nfev_best_restart`) | Objective evaluations E(θ), including SPSA and finite-difference perturbations |
| `gradient_evaluations` | Gradient vectors: exact, finite-difference or SPSA estimates |
| `gradient_circuit_executions` | Shifted circuits of the parameter-shift rule |
| `circuit_executions` | `nfev + gradient_circuit_executions`, the amount charged to the budget |
| `primitive_calls` | `estimator.run` calls; a batch counts once |
| `iterations` | Optimizer steps (scipy's `nit`, SPSA or Adam steps) |
| `termination` | `converged`, `max_evaluations` (budget), `max_iterations` (own limit) or `other` |
| `energy_source` | `recorded` (evaluated by the optimizer at its answer) or `verified` (re-evaluated afterwards) |
| `optimizer_seed` | SPSA's direction seed |

**The final energy is never the optimizer's own report.** It is the shared objective at the
returned angles. If the optimizer never evaluated that point (SPSA, or a budget stop), it is
re-evaluated. Non-finite energies, and returned angles that are not finite, are never selected
as the best restart.

Angles are not wrapped or clipped. β has period π, but the normalized γ multiplies non-integer
coefficients and has no simple period, so every optimizer moves freely in ℝ^{2p}.

## 5. Configuration

**Python:**

```python
from atsp.qaoa.optimizers import AdamConfig, make_optimizer_config
from atsp.qaoa.solver import run_qaoa

run = run_qaoa(
    matrix,
    penalty_weight,
    reps=1,
    restarts=1,
    shots=4096,
    seed=0,
    maxiter=1000,
    optimizer=AdamConfig(learning_rate=0.1),
)
run = run_qaoa(..., optimizer=make_optimizer_config("NELDER_MEAD", xatol=1e-3))
```

**REST API.** `config.qaoa.optimizer` is an object with `name` plus that optimizer's settings
only. A setting of another optimizer, an unknown name, or a NaN or infinite value is rejected
with HTTP 422. The old form `"optimizer": "COBYLA"` still works.

```json
{"qaoa": {"p": 1, "maxiter": 1000,
          "optimizer": {"name": "SPSA", "maxiter": 200, "perturbation": 0.15, "seed": 3}}}
```

`GET /api/capabilities` → `algorithms.qaoa.optimizers` and `optimizer_details[NAME].options`
give every option's type, default, bounds and choices. The React settings panel is generated
from it, so it shows only settings the backend accepts.

| Optimizer | Settings |
|---|---|
| COBYLA | `rhobeg`, `tol` (empty = scipy defaults 1.0 and 1e-4) |
| NELDER_MEAD | `maxiter`, `xatol`, `fatol`, `adaptive` |
| POWELL | `maxiter`, `xtol`, `ftol` |
| SPSA | `maxiter`, `learning_rate` (empty = calibrate), `perturbation`, `alpha`, `gamma`, `stability_constant`, `blocking`, `seed` |
| ADAM | `maxiter`, `learning_rate`, `beta1`, `beta2`, `epsilon`, `tol`, `gradient` (`parameter_shift` or `finite_difference`), `finite_difference_step` |

## 6. The comparison experiment

```bash
python -m atsp.qaoa.optimizer_experiment                     # p = 1, 2; seeds 0, 1, 2; budget 1000
python -m atsp.qaoa.optimizer_experiment --output DIR --reps 1 --seeds 0 1 2 3 4 --budget 500 \
       --shots 4096 --simulator reference
```

**Held fixed within each (p, seed) group:**
- the matrix (`data/phnom_penh_matrix.csv`, read-only), the Hamiltonian, the penalty weight
  (the suggested λ = 36.764375 unless `--penalty` is given), the simulator and primitives, and
  the objective;
- the start angles: one start per (p, seed), drawn exactly as `optimize(seed=seed)` would, and
  given to every optimizer;
- the circuit-execution budget;
- the sampling settings (shots, sampler seed = seed).

**Per-optimizer settings.** Each optimizer uses its default settings. SPSA and Adam get a large
iteration cap, so the shared budget is what stops them. A sixth row, `ADAM_FD` (Adam with
finite-difference gradients), shows how much the exact gradient's cost matters under a fixed
budget.

**Outputs** go to `results/qaoa_optimizer_comparison/` (never overwritten):
- `runs.csv`: one row per run;
- `results.json`: schema `atsp.qaoa.optimizer_comparison/1`, with settings, problem, simulator
  provenance (primitives, Qiskit and Qiskit Aer versions), the summary and every row;
- `summary.md`: means over seeds and the per-run table.

### Reading the metrics

- **Final energy** is the penalized QUBO/Ising energy at the optimized angles, not a distance.
  Lower is better for the *objective*, but energies of different λ are not comparable.
- **Energy progress** = (uniform energy − final) / (uniform energy − optimum). 0 is the starting
  superposition; 1 would be the ground state.
- **Exact P(valid) and P(optimal)** come from the final statevector. They are available in
  simulation only and free of sampling noise.
- **Sampled metrics** come from the measured shots: valid rate, best, mean and median valid
  distance, and the gap to the Brute Force optimum. With 24 valid tours out of 65,536 states,
  a "best valid distance" equal to the optimum can occur by chance (see
  `qaoa_real_implementation_and_experiments.md`).
- **Executions, gradients and time** measure classical and simulation cost. Fewer iterations is
  not automatically better: an Adam step costs 233 executions, a COBYLA step 1.
- **Termination** says what stopped the run. Only `converged` means the optimizer's own
  criterion was met, and even then it is only a local criterion.

## 7. Known limitations

- **Exact simulators only.** Both simulators compute exact expectation values, so the
  comparison has no shot or hardware noise. SPSA's advantages under noise do not show here.
- **Budget scale.** At p = 1 on 16 qubits one exact gradient costs 232 executions. Under a budget
  of 1,000, Adam (parameter shift) takes only about 4 steps, so its result reflects the budget
  as much as the method.
- **Defaults.** Default settings are used; the hyperparameters (learning rates, tolerances,
  perturbation) were not tuned per optimizer, and tuning could change the ranking.
- **Sample size.** One instance, p ≤ 2 and three seeds: the differences are indicative, not
  statistically established.
- **SPSA calibration** uses 5 fixed calibration pairs and Qiskit's target step of 2π/10.
- **Custom primitives.** Injected primitives are recorded by class name only, so such runs
  cannot be reproduced automatically.
- **Grover** is unchanged (still unavailable on this branch).

## References

- E. Farhi, J. Goldstone, S. Gutmann, *A Quantum Approximate Optimization Algorithm*,
  arXiv:1411.4028 (2014).
- M. J. D. Powell, *A direct search optimization method that models the objective and constraint
  functions by linear interpolation*, in Advances in Optimization and Numerical Analysis (1994).
- J. A. Nelder, R. Mead, *A simplex method for function minimization*, Computer Journal 7, 308
  (1965); F. Gao, L. Han, Comput. Optim. Appl. 51, 259 (2012).
- M. J. D. Powell, *An efficient method for finding the minimum of a function of several variables
  without calculating derivatives*, Computer Journal 7, 155 (1964).
- J. C. Spall, IEEE Trans. Autom. Control 37, 332 (1992); *Implementation of the simultaneous
  perturbation algorithm for stochastic optimization*, IEEE Trans. Aerosp. Electron. Syst. 34,
  817 (1998).
- D. P. Kingma, J. Ba, *Adam: A Method for Stochastic Optimization*, ICLR (2015),
  arXiv:1412.6980.
- K. Mitarai et al., Phys. Rev. A 98, 032309 (2018); M. Schuld et al., Phys. Rev. A 99, 032331
  (2019): parameter-shift rules.
- D. Wierichs et al., *General parameter-shift rules for quantum gradients*, Quantum 6, 677 (2022).
- L. Zhou et al., Phys. Rev. X 10, 021067 (2020): QAOA performance and initialization.
