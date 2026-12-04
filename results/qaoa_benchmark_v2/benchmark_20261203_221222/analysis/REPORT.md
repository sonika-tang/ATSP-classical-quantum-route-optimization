# QAOA benchmark v2 — results

Benchmark `benchmark_20261203_221222` · configuration `6322b36041de…` · 128 of 128 planned runs completed (120 of 120 Stage B, 8 of 8 Stage D), 0 failed, 0 pending.

**Scope.** One instance only (I1, Phnom Penh OSRM matrix, 5 locations): the conclusions apply to this instance and do not establish generalization to other road networks. Road distances from the OSRM demo server, OpenStreetMap data © OpenStreetMap contributors (ODbL). Times are simulation times on the benchmark computer, not quantum hardware times. Exact probabilities come from the simulated statevector (simulation only). The pilot is not part of these results.

**Comparison point.** Every optimizer is compared at its *best candidate*: the actually evaluated candidate point with the lowest measured energy within the 1,000-execution budget (COBYLA: every evaluated point; Adam: start and iterates, not its finite-difference probes; SPSA: start and iterates, each measured at its own parameters and charged to the budget, not its probe or calibration pairs). Exact probabilities, the final 8,192-shot sampling and the decoded route all refer to that point. The native returned point is reported separately (exact metrics and a second sampling).

## Decision

- Optimizer (p = 2, Aer, 10 seeds): no decision (no eligible optimizer)
- Simulator: **Aer** — Aer faster (ratio CI > 1) (median Reference/Aer time ratio 9.27, 95 % CI 7.72–10.53).

Primary statistics (log10 enrichment of exact P(optimal), seeds as blocks):


With 10 seeds the smallest possible two-sided Wilcoxon p-value is about 0.002, so only consistent differences across nearly all seeds can be significant.

Supporting evidence (does not override the decision):

- Same procedure at p = 1 (Aer): no decision (no eligible optimizer)
- Same procedure on Reference (p = 2): no decision (no eligible optimizer)
- Same procedure at the native returned points (p = 2, Aer): no decision (no eligible optimizer)

The full trail of every step, with test statistics, is in `selection.json`.

## Optimizers

| p | simulator | optimizer | runs | median exact P(optimal) % | 25th pct % | 75th pct % | worst seed % | runs at 0 | seeds won | × random guess | median exact P(valid) % | E[d|valid]/optimum | returned point P(optimal) % | executions | time per run s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | Aer | COBYLA | 10/10 | 0.029 | 0.013 | 0.032 | 7.11e-04 | 0 | 4 | 18.845 | 1.564 | 1.182 | 0.029 | 182.500 | 21.536 |
| 2 | Aer | SPSA | 10/10 | 0.011 | 0.007 | 0.031 | 0.003 | 0 | 2 | 7.429 | 0.157 | 1.164 | 0.006 | 998.000 | 91.007 |
| 2 | Aer | ADAM | 10/10 | 0.024 | 0.020 | 0.047 | 0.007 | 0 | 4 | 15.575 | 0.546 | 1.171 | 0.024 | 1000.000 | 59.687 |
| 2 | Reference | COBYLA | 10/10 | 0.029 | 0.013 | 0.032 | 7.12e-04 | 0 | 3 | 18.824 | 1.563 | 1.182 | 0.029 | 163.500 | 158.688 |
| 2 | Reference | SPSA | 10/10 | 0.011 | 0.007 | 0.031 | 0.002 | 0 | 2 | 7.429 | 0.157 | 1.164 | 0.008 | 998.000 | 1005.634 |
| 2 | Reference | ADAM | 10/10 | 0.024 | 0.020 | 0.047 | 0.007 | 0 | 5 | 15.575 | 0.546 | 1.171 | 0.024 | 1000.000 | 994.560 |
| 1 | Aer | COBYLA | 10/10 | 0.027 | 0.014 | 0.102 | 2.42e-04 | 0 | 4 | 17.448 | 0.675 | 1.163 | 0.027 | 44.000 | 4.505 |
| 1 | Aer | SPSA | 10/10 | 0.003 | 0.001 | 0.014 | 2.06e-05 | 0 | 2 | 2.101 | 0.074 | 1.166 | 0.006 | 998.000 | 74.132 |
| 1 | Aer | ADAM | 10/10 | 0.019 | 0.003 | 0.027 | 2.42e-04 | 0 | 4 | 12.776 | 0.471 | 1.165 | 0.019 | 1000.000 | 52.083 |
| 1 | Reference | COBYLA | 10/10 | 0.023 | 0.005 | 0.083 | 2.42e-04 | 0 | 5 | 15.130 | 0.593 | 1.165 | 0.023 | 42.500 | 23.671 |
| 1 | Reference | SPSA | 10/10 | 0.003 | 0.001 | 0.014 | 2.06e-05 | 0 | 2 | 2.101 | 0.074 | 1.166 | 0.006 | 998.000 | 523.560 |
| 1 | Reference | ADAM | 10/10 | 0.019 | 0.003 | 0.027 | 2.42e-04 | 0 | 3 | 12.776 | 0.471 | 1.165 | 0.019 | 1000.000 | 541.073 |

Exact metrics at the best candidate unless marked “returned point”. “× random guess” = exact P(optimal) divided by the probability of guessing the optimum uniformly. “Seeds won” counts the seeds where an optimizer had the highest P(optimal) (ties credit each tied optimizer).

![Optimizer performance](figures/1_optimizer_performance.png)

![Optimization convergence](figures/2_optimization_convergence.png)

## Simulators

| p | simulator | runs | median time per run s | estimator s | sampler s | 1 estimator call s | batch of 100 s | 8,192-shot sampler s | peak memory MB |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Aer | 30 | 52.083 | 51.581 | 0.098 | 0.052 | 2.817 | 0.073 | 208.934 |
| 1 | Reference | 30 | 514.614 | 513.282 | 1.038 | 0.539 | 60.455 | 1.025 | 405.273 |
| 2 | Aer | 30 | 68.032 | 67.635 | 0.127 | 0.120 | 5.053 | 0.121 | 208.934 |
| 2 | Reference | 30 | 979.545 | 977.740 | 1.494 | 0.994 | 144.244 | 1.343 | 405.273 |

Stage A: estimator equivalence passed (largest relative Aer–Reference difference 1.04e-14); 8 of 8 sampler cases consistent with the exact distribution (Monte Carlo calibrated total variation and Hamming-weight chi-square, exact binomial test on valid shots; each at alpha = 1e-3).

Paired Stage B runs whose final angles differ by more than 1e-6 between the simulators: 18 of 60 (floating-point path divergence; counts are never compared because the samplers use different random generators).

![Simulator runtime](figures/3_simulator_runtime.png)

## p = 1 versus p = 2 (Aer)

- COBYLA: median exact P(optimal) 0.0266 % (p = 1) vs 0.0288 % (p = 2); p = 2 higher in 5 of 10 seeds, Wilcoxon p = 0.4316.
- SPSA: median exact P(optimal) 0.0032 % (p = 1) vs 0.0113 % (p = 2); p = 2 higher in 7 of 10 seeds, Wilcoxon p = 0.1309.
- ADAM: median exact P(optimal) 0.0195 % (p = 1) vs 0.0238 % (p = 2); p = 2 higher in 6 of 10 seeds, Wilcoxon p = 0.2324.

## Consistency across seeds (p = 2, Aer)

- COBYLA: highest P(optimal) in 4 of 10 seeds; worst seed 0.0007 %, IQR 0.0194 points; median best-so-far at checkpoints 100: 0.0281 %, 250: 0.0303 %, 500: 0.0288 %, 1000: 0.0288 %.
- SPSA: highest P(optimal) in 2 of 10 seeds; worst seed 0.0031 %, IQR 0.0233 points; median best-so-far at checkpoints 100: 0.0072 %, 250: 0.0096 %, 500: 0.0113 %, 1000: 0.0113 %.
- ADAM: highest P(optimal) in 4 of 10 seeds; worst seed 0.0070 %, IQR 0.0261 points; median best-so-far at checkpoints 100: 0.0279 %, 250: 0.0163 %, 500: 0.0212 %, 1000: 0.0238 %.

## Adam: parameter shift vs finite differences (Stage D)

- p = 1, seed 0: largest angle difference 1.13e-08, executions 4661 vs 101 (46.1× more for parameter shift).
- p = 1, seed 1: largest angle difference 9.26e-09, executions 4661 vs 101 (46.1× more for parameter shift).
- p = 2, seed 0: largest angle difference 1.32e-08, executions 9301 vs 181 (51.4× more for parameter shift).
- p = 2, seed 1: largest angle difference 3.26e-08, executions 9301 vs 181 (51.4× more for parameter shift).

## Limitations and unexpected results

- 12 Stage B runs ended below random guessing.
- 43 Stage B runs returned a point with lower P(optimal) than their best candidate.
- Checkpoints 100–500 are read from the 1,000-execution runs, which assumes an optimizer's first evaluations do not depend on the budget (verified for COBYLA by the pilot, first 100 evaluations). The I1 checkpoint check (Aer, seed 0, budgets 100 vs 250, all three optimizers, p = 1 and 2) passed.
- One instance only (I1, Phnom Penh OSRM matrix, 5 locations): the conclusions apply to this instance and do not establish generalization to other road networks.
- 10 seeds per comparison: modest statistical power; non-significant differences are not evidence of equivalence.
- One computer, sequential runs: absolute times do not transfer to other machines.
- Noise-free simulation only; a noisy device could change the ranking.
- Default optimizer settings (pre-registered, not tuned).
- The best candidate is chosen by its measured (noise-free) energy, not by P(optimal); a lower energy does not guarantee a higher P(optimal).
- SPSA pays one extra execution per step to measure its iterate, so it takes fewer steps (329) within the budget than it would without that measurement.
