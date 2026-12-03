# Simulator comparison (Aer vs Reference)

Benchmark `benchmark_20261202_134734` - 36 of 36 runs completed, 0 failed. Penalty weight 36.764375, budget 100 circuit executions per run, 4096 shots, random initialization shared per (seed, p), seeds [0, 1, 2]. Brute Force optimum 0-2-4-3-1-0 = 44.085 km.

Valid-solution rate = valid samples / all samples x 100. Gap = (best valid distance - optimum) / optimum x 100, only for runs with at least one valid sample. Std is the sample standard deviation over seeds. Three seeds are an initial benchmark, not statistical proof. A lower penalized energy is not a shorter route.

Semantics: Both estimators are exact, so the optimization objective is identical up to ~1e-11 floating-point differences; both samplers draw the same number of shots from the exact output distribution but with different random generators. Differences between simulators therefore come from floating-point divergence of the optimizer path, sampling noise and speed - not from shot noise in the objective.

- Aer: qiskit_aer.primitives.EstimatorV2 / qiskit_aer.primitives.SamplerV2, method statevector.
- Reference: qiskit.primitives.StatevectorEstimator / qiskit.primitives.StatevectorSampler.

## p = 1: simulators (all optimizers pooled, 9 runs each)

| simulator | runs w/ valid | valid % mean (std) | min valid % | best km | mean best km | mean valid km | median valid km | gap % mean | optimum found | E final mean (std) | exact P(valid) % | obj. evals | grad. evals | circuit exec. | iterations | converged | time s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| aer | 9/9 | 0.770 (1.024) | 0.049 | 44.085 | 44.786 | 51.640 | 51.616 | 1.59 | 5/9 | 472.1 (226.5) | 0.808 | 80.8 | 21.3 | 80.8 | 32.0 | 0.33 | 6.2 |
| reference | 8/9 | 0.784 (1.027) | 0.000 | 44.085 | 44.402 | 50.832 | 50.573 | 0.72 | 4/9 | 472.1 (226.5) | 0.809 | 79.6 | 21.3 | 79.6 | 32.0 | 0.33 | 47.4 |

## p = 2: simulators (all optimizers pooled, 9 runs each)

| simulator | runs w/ valid | valid % mean (std) | min valid % | best km | mean best km | mean valid km | median valid km | gap % mean | optimum found | E final mean (std) | exact P(valid) % | obj. evals | grad. evals | circuit exec. | iterations | converged | time s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| aer | 8/9 | 1.169 (0.959) | 0.000 | 44.085 | 45.323 | 51.692 | 51.677 | 2.81 | 4/9 | 358.2 (232.4) | 1.090 | 99.7 | 18.3 | 99.7 | 27.5 | 0.00 | 9.2 |
| reference | 8/9 | 1.145 (0.970) | 0.000 | 44.085 | 45.372 | 50.909 | 50.807 | 2.92 | 6/9 | 358.2 (232.4) | 1.086 | 99.7 | 18.3 | 99.7 | 27.5 | 0.00 | 104.9 |

## Paired runs (same optimizer, p, seed and start; only the simulator differs)

| optimizer | p | seed | E Aer | E Reference | abs dE | max abs d(angle) | same exec. | valid % Aer | valid % Ref | exact P(valid) Aer % | exact P(valid) Ref % | best km Aer | best km Ref | time Aer s | time Ref s |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| COBYLA | 1 | 0 | 179.8093 | 179.8093 | 1.54e-06 | 2.24e-05 | False | 2.100 | 2.539 | 2.297 | 2.297 | 44.085 | 44.085 | 4.1 | 33.2 |
| COBYLA | 1 | 1 | 231.8225 | 231.8225 | 3.73e-07 | 4.39e-05 | False | 0.562 | 0.684 | 0.511 | 0.512 | 44.085 | 44.085 | 9.3 | 16.9 |
| COBYLA | 1 | 2 | 272.7811 | 272.7811 | 2.59e-06 | 7.54e-05 | False | 2.930 | 2.588 | 2.971 | 2.973 | 44.085 | 44.085 | 5.8 | 23.6 |
| COBYLA | 2 | 0 | 178.3681 | 178.3681 | 2.64e-08 | 1.07e-08 | True | 1.953 | 2.051 | 1.846 | 1.846 | 44.085 | 44.085 | 13.7 | 96.8 |
| COBYLA | 2 | 1 | 177.8412 | 178.0017 | 1.60e-01 | 9.08e-02 | True | 2.466 | 2.490 | 2.556 | 2.525 | 44.085 | 44.085 | 12.1 | 111.4 |
| COBYLA | 2 | 2 | 224.7483 | 224.7483 | 7.06e-10 | 2.07e-10 | True | 1.318 | 1.538 | 1.337 | 1.337 | 44.651 | 44.085 | 11.9 | 100.1 |
| SPSA | 1 | 0 | 711.0016 | 711.0016 | 4.21e-12 | 2.74e-13 | True | 0.146 | 0.146 | 0.193 | 0.193 | 45.798 | 44.085 | 5.8 | 55.9 |
| SPSA | 1 | 1 | 713.4430 | 713.4430 | 7.28e-12 | 1.76e-12 | True | 0.269 | 0.317 | 0.331 | 0.331 | 44.085 | 44.651 | 6.2 | 54.7 |
| SPSA | 1 | 2 | 712.0144 | 712.0144 | 7.05e-12 | 4.22e-14 | True | 0.195 | 0.171 | 0.225 | 0.225 | 47.204 | 44.651 | 6.4 | 54.7 |
| SPSA | 2 | 0 | 572.1302 | 572.1302 | 3.98e-12 | 1.65e-14 | True | 0.024 | 0.000 | 0.034 | 0.034 | 51.904 | — | 8.9 | 99.7 |
| SPSA | 2 | 1 | 190.9947 | 190.9947 | 3.61e-10 | 1.09e-10 | True | 1.782 | 1.880 | 1.592 | 1.592 | 44.085 | 44.085 | 8.6 | 102.7 |
| SPSA | 2 | 2 | 712.2403 | 712.2403 | 7.28e-12 | 1.55e-12 | True | 0.000 | 0.024 | 0.056 | 0.056 | — | 44.651 | 8.8 | 110.7 |
| ADAM | 1 | 0 | 287.7929 | 287.7929 | 2.40e-10 | 1.12e-11 | True | 0.171 | 0.195 | 0.241 | 0.241 | 44.085 | 44.786 | 5.6 | 63.3 |
| ADAM | 1 | 1 | 544.5221 | 544.5221 | 7.79e-09 | 2.49e-11 | True | 0.513 | 0.415 | 0.492 | 0.492 | 44.651 | 44.786 | 6.0 | 64.6 |
| ADAM | 1 | 2 | 595.6256 | 595.6256 | 3.44e-10 | 7.94e-12 | True | 0.049 | 0.000 | 0.015 | 0.015 | 44.994 | — | 6.2 | 59.3 |
| ADAM | 2 | 0 | 191.3739 | 191.3739 | 2.83e-09 | 1.74e-11 | True | 0.854 | 0.708 | 0.766 | 0.766 | 44.085 | 44.085 | 6.0 | 107.6 |
| ADAM | 2 | 1 | 277.4903 | 277.4903 | 9.23e-10 | 9.89e-12 | True | 2.026 | 1.587 | 1.596 | 1.596 | 44.651 | 44.085 | 6.4 | 105.4 |
| ADAM | 2 | 2 | 698.6105 | 698.6105 | 7.74e-11 | 1.35e-10 | True | 0.098 | 0.024 | 0.026 | 0.026 | 45.036 | 53.813 | 5.9 | 110.3 |

Largest final-energy difference between simulators: 1.605e-01. Reference / Aer wall-clock ratio: median 9.5x (min 1.8x, max 18.6x).
