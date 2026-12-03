# QAOA benchmark: which optimizer and which simulator?

**Result in one line:** the web application runs QAOA with **COBYLA + Aer + random
initialization**. COBYLA found valid routes in every run and found the best route most often,
and Aer gives the same answers as Reference about 9.5 times faster.

Benchmark ID `benchmark_20261202_134734` · 36 of 36 runs completed, 0 failed · run on
2 December 2026, one laptop, one run at a time.

---

## 1. Why we ran this experiment

QAOA has two parts. A **quantum circuit** prepares a state that depends on a few angles
(β and γ). A **classical optimizer** keeps changing those angles to lower the circuit's
*energy* ⟨H_C⟩. The circuit runs on a **simulator**, because we do not use real quantum
hardware.

The web app needs one fixed choice for each, so we compared:

| What | Options tested |
|---|---|
| Classical optimizer | **COBYLA**: no gradients, small trust-region steps (SciPy) · **SPSA**: estimates the slope from two random probes · **Adam**: gradient descent with adaptive step sizes |
| Simulator | **Aer** (`qiskit-aer`, fast C++ statevector) · **Reference** (Qiskit's built-in `Statevector`, slower) |

We do not want the lowest energy for its own sake. We want **valid, short routes**. The energy
includes penalty terms, so a lower energy does *not* automatically mean a shorter route.

## 2. How the experiment was set up

| Setting | Value |
|---|---|
| Problem | 5 locations in Phnom Penh (`data/phnom_penh_matrix.csv`): 24 possible tours, 16 qubits |
| Best possible route | 0 → 2 → 4 → 3 → 1 → 0 = **44.085 km** (found by Brute Force) |
| QAOA depth | p = 1 and p = 2 |
| Random seeds | 0, 1, 2 |
| Runs | 3 optimizers × 2 simulators × 2 depths × 3 seeds = **36** |
| Budget per run | 100 circuit executions (all optimizers counted the same way) |
| Measurements | 4096 shots of the final circuit per run |
| Penalty weight λ | 36.764375 (from the project's penalty analysis, the same in every run) |

**Fairness:**
- every optimizer and both simulators started from the **same random angles** for a given
  seed and depth;
- they had the **same budget**, the same penalty weight and the same number of shots;
- every optimizer used its default settings, with no tuning.

**One adjustment:** Adam's exact gradient method needs 232 to 464 circuit executions for a
single step, which is more than the whole budget. Adam therefore estimated its gradient with
finite differences (4 to 8 executions per step). We checked that these estimates are correct
before the benchmark started.

**Two measures in the tables:**
- *Valid-solution rate*: the share of the 4096 measured samples that are real tours. Guessing
  at random gives only 0.037 %.
- *Optimality gap*: how far the best valid route is above 44.085 km.

## 3. Optimizer comparison

Each row pools Aer and Reference: 6 runs per optimizer at each depth.

| Depth | Optimizer | Valid-solution rate (mean) | Runs with a valid route | Runs that found 44.085 km | Mean best route | Final energy (mean) | Circuit executions used |
|---|---|---:|---:|---:|---:|---:|---:|
| p = 1 | **COBYLA** | **1.90 %** | **6 / 6** | **6 / 6** | **44.09 km** | **228.1** | **41.5** (finished early) |
| p = 1 | SPSA | 0.21 % | 6 / 6 | 2 / 6 | 45.08 km | 712.2 | 99 |
| p = 1 | Adam | 0.22 % | 5 / 6 | 1 / 6 | 44.66 km | 476.0 | 100 |
| p = 2 | **COBYLA** | **1.97 %** | **6 / 6** | **5 / 6** | **44.18 km** | **193.7** | 100 |
| p = 2 | SPSA | 0.62 % | 4 / 6 | 2 / 6 | 46.18 km | 491.8 | 99 |
| p = 2 | Adam | 0.88 % | 6 / 6 | 3 / 6 | 45.96 km | 389.2 | 100 |

(Mean best route counts only the runs that found a valid route.)

Over all 12 runs per optimizer:

| | COBYLA | SPSA | Adam |
|---|---:|---:|---:|
| Runs with a valid route | **12 / 12** | 10 / 12 | 11 / 12 |
| Runs that found the optimal route | **11 / 12** | 4 / 12 | 4 / 12 |
| Mean valid-solution rate | **1.93 %** | 0.41 % | 0.55 % |

What this shows:
- **COBYLA is clearly the best here.** Its valid-solution rate is 3.5 to 4.7 times higher, it
  never failed to produce a valid route, and it found the optimum in 11 of 12 runs.
- **COBYLA stops early when it is done.** At p = 1 it used only about 42 of the 100
  executions. SPSA and Adam used the whole budget.
- **SPSA made little or no progress with its default settings.** At p = 1 it finished at about
  712, which is no better than where it started (657 to 720). SPSA returns its last step,
  not the best point it tried, and with untuned step sizes those steps jump to a flat,
  high-energy region.
- **Adam improved slowly.** With its default learning rate it only takes 11 to 20 small steps
  within 100 executions.

Charts:
- [Valid-solution rate per run](charts/01_valid_solution_rate.png)
- [Best valid route per run](charts/02_best_route_distance.png)
- [Final energy per run](charts/03_final_energy.png)
- [Optimization progress](charts/04_convergence.png)

![Valid-solution rate per run](charts/01_valid_solution_rate.png)

![Best valid route per run](charts/02_best_route_distance.png)

## 4. Simulator comparison

Both simulators calculate the energy **exactly**: there is no random noise in the objective.
So, from the same starting angles, the optimizer should follow the same path on both.

| Depth | Simulator | Valid-solution rate (mean of 9 runs) | Final energy (mean) | Time per run (mean) |
|---|---|---:|---:|---:|
| p = 1 | **Aer** | 0.77 % | 472.09 | **6.2 s** |
| p = 1 | Reference | 0.78 % | 472.09 | 47.4 s |
| p = 2 | **Aer** | 1.17 % | 358.20 | **9.2 s** |
| p = 2 | Reference | 1.14 % | 358.22 | 104.9 s |

- **Same results.**
  - In 17 of the 18 matching pairs (same optimizer, depth and seed), the final energies agree
    to within 0.000003.
  - In the remaining pair (COBYLA, p = 2, seed 1), a tiny rounding difference made COBYLA take
    a slightly different path, ending 0.16 apart (177.84 vs 178.00) with the same route quality.
- **Small differences in valid rate are sampling luck.** The two simulators use different
  random number generators to draw the 4096 measurement samples.
- **Speed is the real difference.** Reference was 9.5 times slower than Aer on the median
  run (between 1.8 and 18.6 times). A COBYLA run at p = 2 takes 12.6 s on Aer and 102.8 s on
  Reference.

Charts:
- [Aer vs Reference final energy](charts/05_simulator_energy_agreement.png)
- [Execution time per run](charts/06_execution_time.png)

![Aer vs Reference final energy](charts/05_simulator_energy_agreement.png)

![Execution time per run](charts/06_execution_time.png)

## 5. Depth: p = 1 versus p = 2

| COBYLA | Valid-solution rate | Found the optimum | Final energy | Executions used | Time on Aer |
|---|---:|---:|---:|---:|---:|
| p = 1 | 1.90 % (0.56 to 2.93) | 6 / 6 | 228.1 | 41.5 (all converged) | 6.4 s |
| p = 2 | 1.97 % (1.32 to 2.49) | 5 / 6 | 193.7 | 100 (budget used up) | 12.6 s |

- **p = 2 gives a lower energy and more consistent results across seeds, but not more valid
  routes.** The valid rate is almost the same.
- **The budget limits p = 2.** Every p = 2 run, for every optimizer, used the full 100
  executions. With more executions, p = 2 might improve further.
- **SPSA and Adam gained more from p = 2 than COBYLA**, but they still stayed well below it.

The web app keeps depth p as a user setting (default p = 1).

## 6. Final selected configuration

| Setting | Selected |
|---|---|
| Classical optimizer | **COBYLA** (SciPy default settings) |
| Simulator | **Aer** (statevector method, exact) |
| Initialization | **Random** starting angles |

**Why this configuration.** We ranked the candidates by these priorities, in order:

1. **Produces valid routes.** COBYLA had valid routes in 12 / 12 runs and the highest
   valid-solution rate at both depths.
2. **Route quality.** COBYLA found the optimal 44.085 km route in 11 / 12 runs.
3. **Consistency.** COBYLA had the narrowest spread of results at p = 2.
4. **Cost.** COBYLA needs no gradients and finished early at p = 1.
5. **Speed.** Aer produces the same results as Reference, much faster. That matters in an
   interactive web app.

We did **not** pick a configuration because of one lucky run, and we did **not** use the
lowest energy as the deciding measure.

In the web app this configuration is fixed: users cannot change the optimizer or the
simulator. It is defined in `src/atsp/api/qaoa_profile.py`, and a test checks it against
[`selected_configuration.json`](supporting_data/experiment_details/selected_configuration.json).

## 7. Limitations

- **Small sample.** 3 seeds and 1 problem instance make this an *initial* benchmark, not
  statistical proof. No significance test was done.
- **No tuning.** All optimizers used default settings. A tuned SPSA or Adam (for example a
  different learning rate) could perform better.
- **Fixed budget of 100 executions.** In an earlier test with 1000 executions
  (`results/qaoa_optimizer_comparison/`), SPSA and Adam got closer to COBYLA at p = 2.
- **Noise-free simulation.** On a real, noisy quantum computer the ranking might change.
  SPSA is designed to cope with noise.
- **Timing depends on the computer.** All times come from one Windows laptop
  (`supporting_data/experiment_details/environment.json`).
- **QAOA is not better than Brute Force here.** Brute Force solves 24 tours instantly and
  exactly. Even in QAOA's best run, under 3 % of the samples were valid routes. This project
  demonstrates the method; it does not claim a quantum advantage.

## 8. Where to find the details

| You want to… | Open |
|---|---|
| See all numbers per group | [`supporting_data/summary.csv`](supporting_data/summary.csv) (or `summary.json`) |
| See detailed tables of every run | [`supporting_data/optimizer_comparison.md`](supporting_data/optimizer_comparison.md), [`supporting_data/simulator_comparison.md`](supporting_data/simulator_comparison.md) |
| Inspect one run (angles, energies, counters, timing) | `supporting_data/runs/run_001.json` … `run_036.json` |
| See the raw quantum measurements of a run | `supporting_data/raw_counts/run_001.json` … `run_036.json` |
| Check the frozen settings, starting angles, environment and validations | [`supporting_data/experiment_details/`](supporting_data/experiment_details/) |
| Read the original technical selection notes | [`supporting_data/experiment_details/final_configuration_selection.md`](supporting_data/experiment_details/final_configuration_selection.md) |

The runs were numbered in this order: COBYLA (`run_001`–`012`), SPSA (`013`–`024`), Adam
(`025`–`036`). Within each optimizer the order is Aer then Reference; within each simulator,
p = 1 then p = 2; within each depth, seeds 0, 1 and 2.

**Reproduce or check it:**

```bash
python -m atsp.experiments.optimizer_simulator_benchmark --resume results/QAOA_Benchmark
python -m atsp.experiments.optimizer_simulator_benchmark --analyze results/QAOA_Benchmark
```

- `--resume` checks that the current code and data still reproduce the frozen configuration
  and confirms that all 36 runs are complete. It re-runs nothing.
- `--analyze` rebuilds the summaries and the charts in `charts/` from the run records.

**Notes on these files:**
- *Original location.* The benchmark was run in
  `results/qaoa_optimizer_simulator_benchmark/benchmark_20261202_134734/` and then moved here
  unchanged: every data file kept its SHA-256 checksum. That is why
  `selected_configuration.json` and `environment.json` still mention the old folder.
- *Rounding correction.* The original selection notes round COBYLA's mean valid-solution rate
  to 1.94 %. The exact value from the run records is 1.935 %, shown here as 1.93 %.
