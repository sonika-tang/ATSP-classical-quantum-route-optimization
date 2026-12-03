# QAOA benchmark v2: protocol and manual execution

Benchmark v2 compares the three classical optimizers (COBYLA, SPSA, Adam) and the two
simulators (Aer, Reference) for QAOA on the 5-location ATSP (16 qubits). It replaces the v1
benchmark, which is archived unchanged in `results/archive/old_benchmark_v1/`. Nothing runs
automatically: every stage below is started by hand, can be stopped with Ctrl+C at any time,
and resumes where it stopped.

All commands are run from the repository root, in the project's virtual environment.

## 1. What is measured

| Item | Value |
|---|---|
| Optimizers | COBYLA (scipy defaults), SPSA (calibrated, seeded), Adam with **finite-difference** gradients (step 1e-4) |
| Simulators | Aer (`qiskit_aer` EstimatorV2 / SamplerV2, statevector, exact) and Reference (`StatevectorEstimator` / `StatevectorSampler`) |
| Instances | I1 Phnom Penh (primary), I2 and I3 real OSRM matrices, I4 synthetic road-like, I5 synthetic near-tie (`atsp.experiments.benchmark_instances`) |
| Depth | p = 2 (decides) and p = 1 (supporting) |
| Budget | 1,000 circuit executions per run (objective evaluations plus gradient circuits), enforced by `ObjectiveEvaluator` |
| Checkpoints | 100, 250, 500 and 1,000 executions: the best point found within the first b evaluations of the same run |
| Shots | 8,192 (one final sampling per run) |
| Seeds | I1: 10 seeds (0–9); I2–I5: 5 seeds (0–4). One shared start per (seed, p), used by every optimizer, simulator and instance |
| Primary evidence | the **exact** measurement distribution of the final state (statevector): P(optimal), P(valid), E[distance \| valid], enrichment over random guessing, and the exact S-shot numbers for S = 1,024 / 4,096 / 8,192 |

The four stages:

| Stage | Runs | What |
|---|---|---|
| A | (no optimization) | Simulator equivalence: estimator values of Aer, Reference and an independent statevector agree within 1e-8 relative at 20 points × 5 instances × 2 depths; sampled counts are consistent with the exact distribution (chi-square on Hamming weight and binomial test on valid shots, α = 1e-3); per-call timings; peak memory of a fresh process |
| B | 120 | I1, 3 optimizers × 2 simulators × p = 1, 2 × 10 seeds |
| C | 120 | I2–I5, 3 optimizers × Aer × p = 1, 2 × 5 seeds |
| D | 8 | Adam gradient check: parameter-shift vs finite-difference Adam, 20 steps, I1, Aer, seeds 0–1, p = 1, 2 |
| P (pilot) | 8 | I1, Aer, seed 1000: timing and the COBYLA path-independence check. Separate directory, **never used for selection** |

### Selection rule (frozen in the configuration before any run)

Optimizer, at p = 2 on the pooled set: Aer runs of I1 with seeds 0–4 plus I2–I5 with seeds 0–4.
That gives 25 paired blocks (instance, seed) per optimizer.

0. **Eligibility.** No failed run, and P_1024(at least one valid tour) ≥ 0.99 in at least 90 % of runs.
1. **log10 enrichment of exact P(optimal).**
   - Friedman test across the three optimizers.
   - The leader (highest median) against each other optimizer: two-sided Wilcoxon signed-rank test, Holm-corrected.
   - An optimizer stays in if it is not significantly worse (adjusted p ≥ 0.05) or is within a ratio of 1.10 of the leader.
2. **log10 enrichment of exact P(valid).** Same rule.
3. **E[distance | valid] / optimum.** Lower is better; margin 0.01.
4. **Worst run's P(optimal).** Within a ratio of 1.10.
5. **Median circuit executions used.** Within 10 %.
6. **Median Aer run time.** Within 10 %.
7. **Tie-break order:** COBYLA, SPSA, ADAM.

The procedure stops as soon as one optimizer is left. p = 1, I1 alone and each instance
separately are reported as supporting evidence. Disagreements are flagged but do not change
the decision.

If any planned run of the pooled set is missing, **no optimizer is selected**.

Simulator:

1. Stage A must pass.
2. Then the faster simulator wins, judged by the median Reference/Aer run-time ratio over the 60 paired Stage B runs, provided its bootstrap 95 % interval excludes 1.
3. Otherwise the one with lower peak memory (by more than 10 %) wins.
4. Otherwise Reference wins (fewer dependencies).

All times are wall-clock **simulation** times on the benchmark computer, not quantum hardware
times. Exact probabilities exist only in simulation.

## 2. Before the first run: archive v1 (once)

The v1 history must not mix with v2. The code already points at the archive location
(`qaoa_profile.BENCHMARK`, `optimizer_simulator_benchmark.CURRENT_BENCHMARK`, the API test
and the frontend fixture). Move the folder once, keeping its git history:

```bash
mkdir -p results/archive
git mv results/QAOA_Benchmark results/archive/old_benchmark_v1
```

**Result.** `results/archive/old_benchmark_v1/` contains `REPORT.md`, `charts/` and `supporting_data/`, byte for byte. Nothing is deleted.

Check:

```bash
pytest tests/test_api.py tests/test_optimizer_simulator_benchmark.py
```

The published-benchmark tests in `test_optimizer_simulator_benchmark.py` run only when the folder exists. Before the move they are skipped, not failed.

## 3. Instances

```bash
python -m atsp.experiments.optimizer_simulator_benchmark_v2 instances status
```

Prints one line per instance: `I1: ready - …` or `I2: missing/invalid - <what to do>`.
Before any setup, only I1 is ready.

### Synthetic instances (I4, I5)

```bash
python -m atsp.experiments.optimizer_simulator_benchmark_v2 instances generate
```

**Result.**
- Writes `data/benchmark_instances/I4_synthetic_road_like.csv` and `I5_synthetic_near_tie.csv`, each with a `.meta.json`. Both come from fixed seeds (4001 and 5001).
- Prints `I4: wrote …` and `I5: wrote …`.
- Running the command again prints `already exists and matches`. It never overwrites.

### Real instances (I2, I3)

1. **Choose the locations yourself, before seeing any QAOA result.** Write each set to a file:
   - `data/benchmark_instances/I2_locations.csv`
   - `data/benchmark_instances/I3_locations.csv`
   - Each file has exactly 5 rows plus the header `name,lat,lon`. The first row is the fixed start. The format is the same as `data/locations.csv`.
   - Use places next to drivable roads, and use a set different from I1.

2. Fetch each matrix. Each command sends **one** request to the OSRM demo server:

   ```bash
   python -m atsp.experiments.optimizer_simulator_benchmark_v2 instances fetch I2
   python -m atsp.experiments.optimizer_simulator_benchmark_v2 instances fetch I3
   ```

   **Result.**
   - Writes `I2_real.csv` and `I2_real.meta.json` (and the same for I3), with the attribution "© OpenStreetMap contributors" and the ODbL licence in the metadata.
   - Prints the distance matrix and how many pairs are asymmetric.
   - If the matrix already exists, it is validated but not fetched again.

3. Run `instances status` again. All five lines must say `ready`.

The real distances are OpenStreetMap data, © OpenStreetMap contributors, available under the
Open Database License. Keep that attribution wherever the matrices or results are shown, and
respect the OSRM demo server's usage policy: one request per instance.

## 4. Pilot (optional but recommended)

```bash
python -m atsp.experiments.optimizer_simulator_benchmark_v2 pilot
```

**What it does.**
1. Creates `results/qaoa_benchmark_v2/pilot_YYYYMMDD_HHMMSS/` using I1 only.
2. Checks Adam's finite-difference gradient against an independent statevector gradient. If the check fails, nothing is created.
3. Runs the 8 pilot runs on Aer: COBYLA, SPSA and Adam at p = 1 and 2 with a budget of 1,000, plus COBYLA at a budget of 100.

**Expected output.**
- One line per run: `[  3/  8] P_I1_SPSA_aer_p2_s1000  P(opt)=…% max_evaluations exec=1000 (… s)`.
- A JSON tally.
- The contents of `pilot_check.json`:
  - `cobyla_path_independence`: `path_independent` must be `true` for p = 1 and p = 2. This means COBYLA's first 100 evaluations are identical whether the budget is 100 or 1,000, which justifies reading the checkpoints from one run.
  - `timing_aer`: seconds per circuit execution, used to estimate the full run time.

To resume an interrupted pilot:

```bash
python -m atsp.experiments.optimizer_simulator_benchmark_v2 pilot --resume latest
```

Pilot results are never part of the benchmark.

## 5. Create the benchmark

```bash
python -m atsp.experiments.optimizer_simulator_benchmark_v2 create
```

**What it does.**
1. Validates the five instances.
2. Freezes the full configuration: instances and their hashes, penalty weights, shared starts, budgets, Stage D budgets, the selection rule, library versions and the 248-run plan.
3. Runs the gradient check.
4. Creates `results/qaoa_benchmark_v2/benchmark_YYYYMMDD_HHMMSS/`.

No QAOA run is executed.

**Expected output.**
```
Created results/qaoa_benchmark_v2/benchmark_…
Fingerprint <64 hex characters>
{"B": 120, "C": 120, "D": 8, "P": 0}
```

Directory layout:

```
benchmark_YYYYMMDD_HHMMSS/
  config/experiment_config.json   frozen configuration (+ config_fingerprint, created_at)
  config/environment.json         computer, Python, library versions, git commit
  config/gradient_check.json      finite-difference gradient validation
  config/instances/I1..I5.csv     snapshots of the five matrices (+ .meta.json)
  run_manifest.csv                one row per planned run: status, P(optimal), executions, time
  runs/<run_id>.json              one sealed record per run (written when the run finishes)
  raw_counts/<run_id>.json        the 8,192-shot measurement counts of each run
  stage_a/simulator_equivalence.json
  analysis/                       written by `analyze`
```

Run ids look like `B_I1_SPSA_reference_p2_s07`, made of the stage, instance, optimizer, simulator, depth and seed.

## 6. Run the stages

Use `latest` for the newest `benchmark_*` directory, or give its path. Each command:

- verifies that the current code and data still reproduce the frozen configuration, and refuses to run if they do not;
- takes a lock, so only one runner works at a time;
- skips completed runs;
- writes each run atomically when it finishes.

```bash
python -m atsp.experiments.optimizer_simulator_benchmark_v2 run latest --stage A
python -m atsp.experiments.optimizer_simulator_benchmark_v2 run latest --stage B
python -m atsp.experiments.optimizer_simulator_benchmark_v2 run latest --stage C
python -m atsp.experiments.optimizer_simulator_benchmark_v2 run latest --stage D
```

`--stage all` runs A, B, C and D in order.

**Stage A**
- Prints progress lines such as `Stage A timing aer p=2 done`, then `{"estimator": true, "sampler": true, "sampler_tests": <n>, "sampler_tests_failed": 0}`.
- If `estimator` is false, stop and investigate: the simulators disagree.
- A few sampler tests below α are possible by chance; the report lists them.

**Stages B, C and D**
- Print one line per run, then a JSON tally such as `{"planned": 120, "completed_before": 0, "completed_now": 120, "failed_now": 0}`, then the status per stage.

**Interrupting and resuming**
- Ctrl+C stops the stage; run the same command again to continue.
- A failed run is stored as a failed record. The next run of the stage retries it and keeps the old record under `runs/failed/`.
- A damaged or unsealed record is moved to `runs/corrupt/` and re-run.

Progress at any time:

```bash
python -m atsp.experiments.optimizer_simulator_benchmark_v2 status latest
```

**Expected output.**

```json
{"directory": "…", "kind": "benchmark", "stage_A": "completed",
 "runs": {"B": {"completed": 37, "failed": 0, "pending": 83}, "C": {…}, "D": {…}}}
```

### How long it takes (estimate)

These estimates come from the v1 timings on the development computer: about 0.06–0.15 s per execution on Aer, and on Reference about 0.6 s at p = 1 and about 1.05 s at p = 2. Use the pilot's `timing_aer` for your own computer.

| Stage | Estimate |
|---|---|
| A | about 10–30 minutes |
| B, Aer half (60 runs × 1,000 executions) | about 1–3 h |
| B, Reference half | about 5 h at p = 1 + 9 h at p = 2, **about 14 h** |
| C (120 Aer runs) | about 2–5 h |
| D | ≈ 4,661 and 9,301 executions per parameter-shift run at p = 1 and 2, **about 1 h** on Aer |

Stage B can be split across several sessions; resuming loses only the run in progress.

## 7. Analysis

```bash
python -m atsp.experiments.optimizer_simulator_benchmark_v2 analyze latest
```

This reads only the sealed records and the Stage A file. It never runs QAOA, and it can be run
again at any time; it rewrites only `analysis/`.

**Expected output.**

```
Analysis written to results/qaoa_benchmark_v2/benchmark_…/analysis
{"optimizer": "<winner or null>", "optimizer_status": "decided" | "incomplete" | …,
 "simulator": "aer" | "reference" | null, "simulator_status": "…"}
```

While runs are missing, the analysis still writes the tables and graphs of the completed runs,
but the decision fields are `null` with the status `incomplete`. A winner is never chosen from
partial data.

Files in `analysis/`:

| File | Content |
|---|---|
| `REPORT.md` | The written report: decision, both tables, the three figures, p = 1 vs p = 2, consistency across instances and seeds, Stage D, limitations and unexpected results |
| `optimizer_summary.md` / `.csv` | **Table 1**, per optimizer and depth (pooled set): median, quartiles and worst exact P(optimal) %, runs with P(optimal) = 0, enrichment, exact P(valid) %, E[d\|valid]/optimum, executions, converged fraction, Aer time |
| `simulator_summary.md` / `.csv` | **Table 2**, per simulator and depth: median time per Stage B run, estimator and sampler time, Stage A per-call times, peak memory, Reference/Aer ratio |
| `selection.json` | Every step of the selection procedure with its test statistics, p-values, Holm-adjusted p-values and bootstrap intervals |
| `summary.json` | Everything above in one file |
| `runs.csv`, `checkpoints.csv` | One row per run, and per (run, checkpoint): the raw numbers behind the tables and graphs |
| `figures/*.png` + `figures/*.csv` | The three graphs and, next to each, the exact numbers plotted |

### The three graphs (`analysis/figures/`)

**`1_optimizer_performance.png`: COBYLA vs SPSA vs Adam.**
- Every pooled-set run's exact P(optimal) (%) on a log axis.
- Hollow circles are p = 1 and filled diamonds are p = 2.
- Each group has a black median tick.
- A dashed line marks random guessing.
- Runs with P(optimal) exactly 0 sit on a separate shaded row labelled "0", with "n at 0" printed above it, so zero-probability results stay visible.

**`2_optimization_convergence.png`: convergence at p = 2.**
- Median exact P(optimal) of the best point found within 100, 250, 500 and 1,000 executions.
- One line per optimizer, with the final value labelled.
- These are best-so-far points. Graph 1 uses the angles each optimizer returned, so at 1,000 executions the two graphs can differ, for example when an optimizer returns a point worse than one it had already evaluated.

**`3_simulator_runtime.png`: Aer vs Reference.**
- Median wall-clock time per Stage B run (I1, 1,000-execution budget) as grouped bars for p = 1 and p = 2, with value labels.

The graphs illustrate the result. **The decision comes from the selection procedure above,
never from how a graph looks.**

## 8. Tests and checks

```bash
pytest tests/test_exact_distribution.py tests/test_benchmark_instances.py tests/test_benchmark_v2.py
pytest                       # the whole suite
ruff format src/atsp/experiments/optimizer_simulator_benchmark_v2.py src/atsp/experiments/benchmark_v2_analysis.py src/atsp/experiments/benchmark_v2_charts.py src/atsp/experiments/benchmark_instances.py src/atsp/qaoa/exact_distribution.py tests/test_exact_distribution.py tests/test_benchmark_instances.py tests/test_benchmark_v2.py
ruff check .
```

`tests/test_benchmark_v2.py` builds a real pilot directory in a temporary folder and runs one
real 40-execution QAOA run, so it takes a little longer than the other tests. Its analysis
tests use synthetic records written only to the temporary folder. They are not benchmark
results.

## 9. After the benchmark

The web app keeps the v1 configuration (COBYLA + Aer) until a completed v2 analysis has been
reviewed. Adopting a different result is a separate, manual change to
`src/atsp/api/qaoa_profile.py` and its tests.
