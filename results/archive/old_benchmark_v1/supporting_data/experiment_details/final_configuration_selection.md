# Final QAOA configuration: selection

**Selected: COBYLA optimizer on the Aer simulator** (random initialization, existing default
COBYLA settings). The web application now runs every normal QAOA request with this
configuration (see `selected_configuration.json`).

Evidence: benchmark `benchmark_20261202_134734`, 36 of 36 planned runs completed, 0 failed,
none skipped (3 optimizers x 2 simulators x p in {1, 2} x seeds {0, 1, 2}). Run sequentially on one computer
(`environment.json`). Frozen configuration: `experiment_config.json` (fingerprint
`996fbd55…`). Generated tables: `optimizer_comparison.md`, `simulator_comparison.md`,
`summary.csv`, `summary.json`. Per-run records: `runs/`, raw counts: `raw_counts/`.

Common conditions: five-location Phnom Penh matrix (16 qubits, 24 valid tours of 65,536
assignments), penalty weight λ = 36.764375 (`analyze_penalty`, 1.25 x the sufficient bound
29.4115, frozen for all runs), budget of 100 circuit executions per run, 4096 shots, the same
initial angles for every optimizer and simulator within a (seed, p). The Brute Force optimum,
verified in the configuration, is 0-2-4-3-1-0 = 44.085 km. The uniform-random baseline has a
P(valid) of 0.0366 %.

## 1. Optimizer

Both simulators are pooled, 12 runs per optimizer:

| | COBYLA | SPSA | Adam (finite differences) |
|---|---:|---:|---:|
| Runs with ≥ 1 valid sample | **12/12** | 10/12 | 11/12 |
| Runs whose samples contain the 44.085 km optimum | **11/12** | 4/12 | 4/12 |
| Mean valid-solution rate (sampled) | **1.94 %** | 0.41 % | 0.55 % |
| Range of valid-solution rate | 0.56 – 2.93 % | 0.00 – 1.88 % | 0.00 – 2.03 % |
| Mean exact P(valid) of final state | **1.92 %** | 0.41 % | 0.52 % |

The same comparison split by depth, from `optimizer_comparison.md` (6 runs per cell):

| p | optimizer | valid % mean (std) | mean best km | mean gap % | optimum found | E final mean (std) | circuit exec. | converged |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | **COBYLA** | **1.900 (1.025)** | **44.085** | **0.00** | **6/6** | **228.1 (41.7)** | **41.5** | **6/6** |
| 1 | SPSA | 0.208 (0.070) | 45.079 | 2.25 | 2/6 | 712.2 (1.1) | 99.0 | 0/6 |
| 1 | Adam | 0.224 (0.202) | 44.660 | 1.31 | 1/6 | 476.0 (147.5) | 100.0 | 0/6 |
| 2 | **COBYLA** | **1.969 (0.476)** | **44.179** | **0.21** | **5/6** | **193.7 (24.1)** | 100.0 | 0/6 |
| 2 | SPSA | 0.618 (0.940) | 46.181 | 4.76 | 2/6 | 491.8 (241.3) | 99.0 | 0/6 |
| 2 | Adam | 0.883 (0.799) | 45.959 | 4.25 | 3/6 | 389.2 (242.8) | 100.0 | 0/6 |

The priorities were applied in order:

1. **Valid routes.** COBYLA is the only optimizer that produced valid samples in every run,
   and its mean valid-solution rate is about 3.5 to 4.7 times that of Adam and SPSA, at both
   depths. Its worst run (0.56 %) is still about 15 times the uniform baseline. SPSA (twice)
   and Adam (once) each had a run with zero valid samples.
2. **Route quality.** COBYLA's best sampled route was the optimum in 11 of 12 runs. The one
   exception (Aer, p = 2, seed 2) returned 44.651 km, a 1.28 % gap. Its paired Reference run
   had the *identical* final state (exact P(valid) 1.337 % for both) and sampled the optimum,
   so that miss is sampling noise. Mean and median valid distances (about 51 km) are similar
   for all optimizers: none concentrates probability on short tours *within* the valid
   subspace. The main difference is how much probability reaches the valid subspace at all.
3. **Consistency across seeds.** COBYLA has the smallest relative spread in valid-solution
   rate at p = 2 (std/mean 0.24, against 0.9 for Adam and 1.5 for SPSA). At p = 2 it also has
   the narrowest spread of final energies (std 24 against 241 and 243). At p = 1, SPSA's
   energy spread is smaller (1.1), but only because SPSA made no progress from its starts.
   It ended at 711 to 713 from starts of 657 to 720; with seed 0 it ended above its start,
   because SPSA returns its last iterate. COBYLA's valid-rate spread at p = 1 is
   real (0.56 to 2.93 %): the outcome depends on the random start, a known property of QAOA
   landscapes.
4. **Optimality gap.** Mean gap: COBYLA 0.00 % (p = 1) and 0.21 % (p = 2), against 1.3 to
   4.8 % for the others.
5. **Convergence.** COBYLA met its own convergence test in all 6 p = 1 runs, using 31 to 49
   of the 100 executions. At p = 2 every run (all optimizers) used the full budget. SPSA has
   no convergence test, and Adam with lr 0.05 stays far from its step tolerance.
6. **Evaluation cost.** At p = 1 COBYLA needs about 42 executions against 99 to 100 for the
   others. At p = 2 all use the budget. COBYLA needs no gradient evaluations; SPSA used 44
   two-point estimates, and Adam used 20 (p = 1) or 11 (p = 2) central-difference gradients.
7. **Time.** On Aer: COBYLA 6.4 s (p = 1) and 12.6 s (p = 2), SPSA 6.1 / 8.8 s, Adam
   5.9 / 6.1 s. COBYLA is slightly slower per run at p = 2 only because scipy evaluates
   one point per call, while SPSA and Adam batch their perturbations into one primitive
   call. This does not outweigh items 1 to 4.

The energy also favours COBYLA (lowest mean final ⟨H_C⟩ at both depths), but it was **not**
used as a criterion: a lower penalized energy is not a shorter route.

### Trade-offs and caveats

- **Defaults, not tuned.** Every optimizer used its existing default settings. A tuned SPSA
  or Adam might do better. For example, Adam's learning rate of 0.05 moves the angles only a
  little in 11 to 20 steps. With 3 seeds, this benchmark ranks the optimizers *as configured
  in this application under a 100-execution budget*. It is not a general ranking.
- **Adam used finite differences.** The exact parameter-shift gradient costs 232 (p = 1) or
  464 (p = 2) circuit executions, more than the whole budget, so Adam with that gradient
  could not take a single step. Central differences are accurate here because both
  estimators are exact (validated to a relative error of about 2e-8 in
  `gradient_validation.json`).
- **A larger budget changes Adam's position.** In the earlier comparison with a
  1000-execution budget (`results/qaoa_optimizer_comparison/`), Adam with finite differences
  and SPSA got closer at p = 2. COBYLA still converged with the fewest evaluations at p = 1.
- **COBYLA has the most seed variance at p = 1.** This is inherent to a local optimizer
  started from one random point. Restarts (an existing application setting) are the
  standard remedy.

## 2. Simulator

Both simulators compute **exact** expectation values (Aer `EstimatorV2`, statevector method,
and Qiskit `StatevectorEstimator`, both at precision 0). They differ only in floating-point
details, speed, and the random generator of the 4096-shot sampler. The benchmark confirms
this (`simulator_comparison.md`, paired runs):

- In 17 of 18 pairs the final energies agree to within 3e-6, and the exact P(valid) of the
  final state is identical, so the optimizer took the same path.
- In one pair (COBYLA, p = 2, seed 1) a floating-point difference of about 1e-11 sent COBYLA
  down a slightly different path: ΔE = 0.16 (177.84 on Aer, 178.00 on Reference), with the
  same quality of result.
- COBYLA at p = 1 used slightly different execution counts on the two simulators (48/45,
  33/31, 49/43) yet reached the same energy. Its convergence test reacts to differences of
  about 1e-12.
- The sampled metrics (valid %, best km) differ between simulators only through the
  samplers' random generators. The pooled means are equal within that noise. At p = 1 the
  valid rate was 0.770 % on Aer and 0.784 % on Reference, and the exact P(valid) was 0.808 %
  and 0.809 %. At p = 2 the valid rate was 1.169 % and 1.145 %, and the exact P(valid) was
  1.090 % and 1.086 %.
- **Speed:** Reference took 9.5 times as long as Aer on the paired runs (median; range 1.8 to
  18.6 times). A COBYLA run at p = 2 took 12.6 s on Aer and 102.8 s on Reference.

**Selected: Aer.** It produces the same optimization result (identical objective
semantics) and statistically indistinguishable sampled results, at a fraction of the
wall-clock time. That matters for an interactive web application. Reference stays available
in the research code (`atsp.qaoa.primitives`) to reproduce the historical
`results/qaoa_real/` runs.

## 3. Depth (p = 1 versus p = 2) with COBYLA

| p | valid % mean (std) | optimum found | E final mean | executions | converged | time (Aer) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.900 (1.025) | 6/6 | 228.1 | 41.5 | 6/6 | 6.4 s |
| 2 | 1.969 (0.476) | 5/6 | 193.7 | 100 (budget) | 0/6 | 12.6 s |

p = 2 lowers the energy and narrows the spread across seeds, but its valid rate is about the
same. With 100 executions it is budget-limited: every p = 2 run (all optimizers) hit the
budget. The application keeps depth p (default 1) and the evaluation budget (default 60) as
user settings, unchanged from the approved design. The benchmark suggests a budget of at
least 100 for p = 2.

## 4. Why this configuration suits this project

- It is the most reliable at producing valid ATSP tours, the first requirement for showing
  any route from QAOA.
- It is derivative-free and needs no gradient machinery or hyper-parameters (scipy
  defaults). It matches the project's earlier COBYLA results. With the same λ, start and seed
  (p = 1, seed 0), `results/qaoa_real/` and `results/qaoa_optimizer_comparison/` both report
  E = 179.81, the same as run_001 and run_007 here.
- Aer keeps interactive runs at seconds instead of minutes, with the same objective.
- No quantum advantage is claimed. Brute Force solves this 24-tour instance exactly and
  instantly. QAOA here is a demonstration of the method on a simulator.

## 5. Limitations

- **Three seeds and one problem instance** form an initial benchmark, not statistical proof.
  No significance test was run. The COBYLA lead on valid-solution rate is consistent across
  both depths and both simulators, but its size is uncertain.
- **Optimizer hyper-parameters were not tuned**, and the budget (100) was the established
  project value, not a sweep.
- **Noise-free statevector simulation only.** On noisy hardware, or with a shot-based
  objective, SPSA's robustness to noise could change the ranking.
- **Timings come from one Windows laptop** (8 logical CPUs; see `environment.json`) with
  default threading. They are comparable within this benchmark only.
- **Sampled best-route metrics are noisy** at valid rates of about 1 to 2 % of 4096 shots
  (about 40 to 80 valid samples). The exact P(valid) and P(optimal) columns are the
  noise-free counterpart.

## 6. Further research

1. Use more seeds (for example 20) and report confidence intervals or a paired test against
   COBYLA.
2. Tune hyper-parameters per optimizer under the same budget, for example Adam's learning
   rate and SPSA's calibration target.
3. Sweep the budget (100, 250, 500, 1000), especially for p = 2.
4. Compare random and layerwise (INTERP) initialization with COBYLA.
5. Sweep the penalty weight jointly with the optimizer, since λ changes the landscape.
6. Repeat under a noise model or with a shot-based estimator, where SPSA is expected to gain.
