# QAOA optimizer comparison (COBYLA, SPSA, Adam)

Benchmark `benchmark_20261202_134734` - 36 of 36 runs completed, 0 failed. Penalty weight 36.764375, budget 100 circuit executions per run, 4096 shots, random initialization shared per (seed, p), seeds [0, 1, 2]. Brute Force optimum 0-2-4-3-1-0 = 44.085 km.

Valid-solution rate = valid samples / all samples x 100. Gap = (best valid distance - optimum) / optimum x 100, only for runs with at least one valid sample. Std is the sample standard deviation over seeds. Three seeds are an initial benchmark, not statistical proof. A lower penalized energy is not a shorter route.

Adam uses the finite-difference gradient (see experiment_config.json, budget.adam_gradient_adjustment). SPSA spends 1 + 10 executions on its baseline and learning-rate calibration, then 2 per step.

## p = 1: optimizers (both simulators pooled, 6 runs each)

| optimizer | runs w/ valid | valid % mean (std) | min valid % | best km | mean best km | mean valid km | median valid km | gap % mean | optimum found | E final mean (std) | exact P(valid) % | obj. evals | grad. evals | circuit exec. | iterations | converged | time s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| COBYLA | 6/6 | 1.900 (1.025) | 0.562 | 44.085 | 44.085 | 51.315 | 50.847 | 0.00 | 6/6 | 228.1 (41.7) | 1.927 | 41.5 | 0.0 | 41.5 | — | 1.00 | 15.5 |
| SPSA | 6/6 | 0.208 (0.070) | 0.146 | 44.085 | 45.079 | 51.110 | 51.389 | 2.25 | 2/6 | 712.2 (1.1) | 0.249 | 99.0 | 44.0 | 99.0 | 44.0 | 0.00 | 30.6 |
| ADAM | 5/6 | 0.224 (0.202) | 0.000 | 44.085 | 44.660 | 51.371 | 51.143 | 1.31 | 1/6 | 476.0 (147.5) | 0.249 | 100.0 | 20.0 | 100.0 | 20.0 | 0.00 | 34.2 |

## p = 2: optimizers (both simulators pooled, 6 runs each)

| optimizer | runs w/ valid | valid % mean (std) | min valid % | best km | mean best km | mean valid km | median valid km | gap % mean | optimum found | E final mean (std) | exact P(valid) % | obj. evals | grad. evals | circuit exec. | iterations | converged | time s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| COBYLA | 6/6 | 1.969 (0.476) | 1.318 | 44.085 | 44.179 | 51.467 | 51.162 | 0.21 | 5/6 | 193.7 (24.1) | 1.908 | 100.0 | 0.0 | 100.0 | — | 0.00 | 57.7 |
| SPSA | 4/6 | 0.618 (0.940) | 0.000 | 44.085 | 46.181 | 49.725 | 49.720 | 4.76 | 2/6 | 491.8 (241.3) | 0.561 | 99.0 | 44.0 | 99.0 | 44.0 | 0.00 | 56.6 |
| ADAM | 6/6 | 0.883 (0.799) | 0.024 | 44.085 | 45.959 | 52.184 | 52.337 | 4.25 | 3/6 | 389.2 (242.8) | 0.796 | 100.0 | 11.0 | 100.0 | 11.0 | 0.00 | 56.9 |

## Optimizer x simulator x depth (3 seeds each)

| optimizer / simulator / p | runs w/ valid | valid % mean (std) | min valid % | best km | mean best km | mean valid km | median valid km | gap % mean | optimum found | E final mean (std) | exact P(valid) % | obj. evals | grad. evals | circuit exec. | iterations | converged | time s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| COBYLA / aer / 1 | 3/3 | 1.864 (1.202) | 0.562 | 44.085 | 44.085 | 51.154 | 50.382 | 0.00 | 3/3 | 228.1 (46.6) | 1.927 | 43.3 | 0.0 | 43.3 | — | 1.00 | 6.4 |
| COBYLA / aer / 2 | 3/3 | 1.912 (0.575) | 1.318 | 44.085 | 44.274 | 51.630 | 51.161 | 0.43 | 2/3 | 193.7 (26.9) | 1.913 | 100.0 | 0.0 | 100.0 | — | 0.00 | 12.6 |
| COBYLA / reference / 1 | 3/3 | 1.937 (1.086) | 0.684 | 44.085 | 44.085 | 51.477 | 51.312 | 0.00 | 3/3 | 228.1 (46.6) | 1.927 | 39.7 | 0.0 | 39.7 | — | 1.00 | 24.6 |
| COBYLA / reference / 2 | 3/3 | 2.026 (0.477) | 1.538 | 44.085 | 44.085 | 51.304 | 51.163 | 0.00 | 3/3 | 193.7 (26.9) | 1.903 | 100.0 | 0.0 | 100.0 | — | 0.00 | 102.8 |
| SPSA / aer / 1 | 3/3 | 0.203 (0.061) | 0.146 | 44.085 | 45.696 | 52.129 | 52.264 | 3.65 | 1/3 | 712.2 (1.2) | 0.249 | 99.0 | 44.0 | 99.0 | 44.0 | 0.00 | 6.1 |
| SPSA / aer / 2 | 2/3 | 0.602 (1.022) | 0.000 | 44.085 | 47.995 | 51.353 | 51.534 | 8.87 | 1/3 | 491.8 (269.8) | 0.561 | 99.0 | 44.0 | 99.0 | 44.0 | 0.00 | 8.8 |
| SPSA / reference / 1 | 3/3 | 0.212 (0.092) | 0.146 | 44.085 | 44.462 | 50.091 | 50.514 | 0.86 | 1/3 | 712.2 (1.2) | 0.249 | 99.0 | 44.0 | 99.0 | 44.0 | 0.00 | 55.1 |
| SPSA / reference / 2 | 2/3 | 0.635 (1.078) | 0.000 | 44.085 | 44.368 | 48.096 | 47.907 | 0.64 | 1/3 | 491.8 (269.8) | 0.561 | 99.0 | 44.0 | 99.0 | 44.0 | 0.00 | 104.3 |
| ADAM / aer / 1 | 3/3 | 0.244 (0.240) | 0.049 | 44.085 | 44.577 | 51.636 | 52.202 | 1.12 | 1/3 | 476.0 (165.0) | 0.249 | 100.0 | 20.0 | 100.0 | 20.0 | 0.00 | 5.9 |
| ADAM / aer / 2 | 3/3 | 0.993 (0.972) | 0.098 | 44.085 | 44.591 | 51.980 | 52.288 | 1.15 | 1/3 | 389.2 (271.4) | 0.796 | 100.0 | 11.0 | 100.0 | 11.0 | 0.00 | 6.1 |
| ADAM / reference / 1 | 2/3 | 0.203 (0.208) | 0.000 | 44.786 | 44.786 | 50.974 | 49.554 | 1.59 | 0/3 | 476.0 (165.0) | 0.249 | 100.0 | 20.0 | 100.0 | 20.0 | 0.00 | 62.4 |
| ADAM / reference / 2 | 3/3 | 0.773 (0.783) | 0.024 | 44.085 | 47.328 | 52.388 | 52.386 | 7.36 | 2/3 | 389.2 (271.4) | 0.796 | 100.0 | 11.0 | 100.0 | 11.0 | 0.00 | 107.7 |

## p = 1 versus p = 2 per optimizer

| optimizer / p | runs w/ valid | valid % mean (std) | min valid % | best km | mean best km | mean valid km | median valid km | gap % mean | optimum found | E final mean (std) | exact P(valid) % | obj. evals | grad. evals | circuit exec. | iterations | converged | time s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| COBYLA / p=1 | 6/6 | 1.900 (1.025) | 0.562 | 44.085 | 44.085 | 51.315 | 50.847 | 0.00 | 6/6 | 228.1 (41.7) | 1.927 | 41.5 | 0.0 | 41.5 | — | 1.00 | 15.5 |
| COBYLA / p=2 | 6/6 | 1.969 (0.476) | 1.318 | 44.085 | 44.179 | 51.467 | 51.162 | 0.21 | 5/6 | 193.7 (24.1) | 1.908 | 100.0 | 0.0 | 100.0 | — | 0.00 | 57.7 |
| SPSA / p=1 | 6/6 | 0.208 (0.070) | 0.146 | 44.085 | 45.079 | 51.110 | 51.389 | 2.25 | 2/6 | 712.2 (1.1) | 0.249 | 99.0 | 44.0 | 99.0 | 44.0 | 0.00 | 30.6 |
| SPSA / p=2 | 4/6 | 0.618 (0.940) | 0.000 | 44.085 | 46.181 | 49.725 | 49.720 | 4.76 | 2/6 | 491.8 (241.3) | 0.561 | 99.0 | 44.0 | 99.0 | 44.0 | 0.00 | 56.6 |
| ADAM / p=1 | 5/6 | 0.224 (0.202) | 0.000 | 44.085 | 44.660 | 51.371 | 51.143 | 1.31 | 1/6 | 476.0 (147.5) | 0.249 | 100.0 | 20.0 | 100.0 | 20.0 | 0.00 | 34.2 |
| ADAM / p=2 | 6/6 | 0.883 (0.799) | 0.024 | 44.085 | 45.959 | 52.184 | 52.337 | 4.25 | 3/6 | 389.2 (242.8) | 0.796 | 100.0 | 11.0 | 100.0 | 11.0 | 0.00 | 56.9 |

## All runs

| run | optimizer | simulator | p | seed | status | termination | valid % | valid n | best km | route | median km | gap % | E init | E final | exec | time s |
|---|---|---|---:|---:|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| run_001 | COBYLA | aer | 1 | 0 | completed | converged | 2.100 | 86 | 44.085 | 0-2-4-3-1-0 | 48.512 | 0.00 | 656.8 | 179.8 | 48 | 4.1 |
| run_002 | COBYLA | aer | 1 | 1 | completed | converged | 0.562 | 23 | 44.085 | 0-2-4-3-1-0 | 51.472 | 0.00 | 720.1 | 231.8 | 33 | 9.3 |
| run_003 | COBYLA | aer | 1 | 2 | completed | converged | 2.930 | 120 | 44.085 | 0-2-4-3-1-0 | 51.163 | 0.00 | 718.4 | 272.8 | 49 | 5.8 |
| run_004 | COBYLA | aer | 2 | 0 | completed | max_evaluations | 1.953 | 80 | 44.085 | 0-2-4-3-1-0 | 48.197 | 0.00 | 442.8 | 178.4 | 100 | 13.7 |
| run_005 | COBYLA | aer | 2 | 1 | completed | max_evaluations | 2.466 | 101 | 44.085 | 0-2-4-3-1-0 | 51.472 | 0.00 | 697.6 | 177.8 | 100 | 12.1 |
| run_006 | COBYLA | aer | 2 | 2 | completed | max_evaluations | 1.318 | 54 | 44.651 | 0-1-3-4-2-0 | 53.813 | 1.28 | 768.0 | 224.7 | 100 | 11.9 |
| run_007 | COBYLA | reference | 1 | 0 | completed | converged | 2.539 | 104 | 44.085 | 0-2-4-3-1-0 | 51.163 | 0.00 | 656.8 | 179.8 | 45 | 33.2 |
| run_008 | COBYLA | reference | 1 | 1 | completed | converged | 0.684 | 28 | 44.085 | 0-2-4-3-1-0 | 51.301 | 0.00 | 720.1 | 231.8 | 31 | 16.9 |
| run_009 | COBYLA | reference | 1 | 2 | completed | converged | 2.588 | 106 | 44.085 | 0-2-4-3-1-0 | 51.472 | 0.00 | 718.4 | 272.8 | 43 | 23.6 |
| run_010 | COBYLA | reference | 2 | 0 | completed | max_evaluations | 2.051 | 84 | 44.085 | 0-2-4-3-1-0 | 48.512 | 0.00 | 442.8 | 178.4 | 100 | 96.8 |
| run_011 | COBYLA | reference | 2 | 1 | completed | max_evaluations | 2.490 | 102 | 44.085 | 0-2-4-3-1-0 | 51.163 | 0.00 | 697.6 | 178.0 | 100 | 111.4 |
| run_012 | COBYLA | reference | 2 | 2 | completed | max_evaluations | 1.538 | 63 | 44.085 | 0-2-4-3-1-0 | 53.813 | 0.00 | 768.0 | 224.7 | 100 | 100.1 |
| run_013 | SPSA | aer | 1 | 0 | completed | max_evaluations | 0.146 | 6 | 45.798 | 0-1-4-2-3-0 | 47.437 | 3.89 | 656.8 | 711.0 | 99 | 5.8 |
| run_014 | SPSA | aer | 1 | 1 | completed | max_evaluations | 0.269 | 11 | 44.085 | 0-2-4-3-1-0 | 55.095 | 0.00 | 720.1 | 713.4 | 99 | 6.2 |
| run_015 | SPSA | aer | 1 | 2 | completed | max_evaluations | 0.195 | 8 | 47.204 | 0-1-3-2-4-0 | 54.258 | 7.07 | 718.4 | 712.0 | 99 | 6.4 |
| run_016 | SPSA | aer | 2 | 0 | completed | max_evaluations | 0.024 | 1 | 51.904 | 0-2-4-1-3-0 | 51.904 | 17.74 | 442.8 | 572.1 | 99 | 8.9 |
| run_017 | SPSA | aer | 2 | 1 | completed | max_evaluations | 1.782 | 73 | 44.085 | 0-2-4-3-1-0 | 51.163 | 0.00 | 697.6 | 191.0 | 99 | 8.6 |
| run_018 | SPSA | aer | 2 | 2 | completed | max_evaluations | 0.000 | 0 | — | — | — | — | 768.0 | 712.2 | 99 | 8.8 |
| run_019 | SPSA | reference | 1 | 0 | completed | max_evaluations | 0.146 | 6 | 44.085 | 0-2-4-3-1-0 | 47.934 | 0.00 | 656.8 | 711.0 | 99 | 55.9 |
| run_020 | SPSA | reference | 1 | 1 | completed | max_evaluations | 0.317 | 13 | 44.651 | 0-1-3-4-2-0 | 55.095 | 1.28 | 720.1 | 713.4 | 99 | 54.7 |
| run_021 | SPSA | reference | 1 | 2 | completed | max_evaluations | 0.171 | 7 | 44.651 | 0-1-3-4-2-0 | 48.512 | 1.28 | 718.4 | 712.0 | 99 | 54.7 |
| run_022 | SPSA | reference | 2 | 0 | completed | max_evaluations | 0.000 | 0 | — | — | — | — | 442.8 | 572.1 | 99 | 99.7 |
| run_023 | SPSA | reference | 2 | 1 | completed | max_evaluations | 1.880 | 77 | 44.085 | 0-2-4-3-1-0 | 51.163 | 0.00 | 697.6 | 191.0 | 99 | 102.7 |
| run_024 | SPSA | reference | 2 | 2 | completed | max_evaluations | 0.024 | 1 | 44.651 | 0-1-3-4-2-0 | 44.651 | 1.28 | 768.0 | 712.2 | 99 | 110.7 |
| run_025 | ADAM | aer | 1 | 0 | completed | max_evaluations | 0.171 | 7 | 44.085 | 0-2-4-3-1-0 | 51.163 | 0.00 | 656.8 | 287.8 | 100 | 5.6 |
| run_026 | ADAM | aer | 1 | 1 | completed | max_evaluations | 0.513 | 21 | 44.651 | 0-1-3-4-2-0 | 55.095 | 1.28 | 720.1 | 544.5 | 100 | 6.0 |
| run_027 | ADAM | aer | 1 | 2 | completed | max_evaluations | 0.049 | 2 | 44.994 | 0-1-2-4-3-0 | 50.347 | 2.06 | 718.4 | 595.6 | 100 | 6.2 |
| run_028 | ADAM | aer | 2 | 0 | completed | max_evaluations | 0.854 | 35 | 44.085 | 0-2-4-3-1-0 | 51.904 | 0.00 | 442.8 | 191.4 | 100 | 6.0 |
| run_029 | ADAM | aer | 2 | 1 | completed | max_evaluations | 2.026 | 83 | 44.651 | 0-1-3-4-2-0 | 53.813 | 1.28 | 697.6 | 277.5 | 100 | 6.4 |
| run_030 | ADAM | aer | 2 | 2 | completed | max_evaluations | 0.098 | 4 | 45.036 | 0-3-4-2-1-0 | 51.146 | 2.16 | 768.0 | 698.6 | 100 | 5.9 |
| run_031 | ADAM | reference | 1 | 0 | completed | max_evaluations | 0.195 | 8 | 44.786 | 0-3-2-4-1-0 | 47.204 | 1.59 | 656.8 | 287.8 | 100 | 63.3 |
| run_032 | ADAM | reference | 1 | 1 | completed | max_evaluations | 0.415 | 17 | 44.786 | 0-3-2-4-1-0 | 51.904 | 1.59 | 720.1 | 544.5 | 100 | 64.6 |
| run_033 | ADAM | reference | 1 | 2 | completed | max_evaluations | 0.000 | 0 | — | — | — | — | 718.4 | 595.6 | 100 | 59.3 |
| run_034 | ADAM | reference | 2 | 0 | completed | max_evaluations | 0.708 | 29 | 44.085 | 0-2-4-3-1-0 | 48.197 | 0.00 | 442.8 | 191.4 | 100 | 107.6 |
| run_035 | ADAM | reference | 2 | 1 | completed | max_evaluations | 1.587 | 65 | 44.085 | 0-2-4-3-1-0 | 55.147 | 0.00 | 697.6 | 277.5 | 100 | 105.4 |
| run_036 | ADAM | reference | 2 | 2 | completed | max_evaluations | 0.024 | 1 | 53.813 | 0-3-1-2-4-0 | 53.813 | 22.07 | 768.0 | 698.6 | 100 | 110.3 |
