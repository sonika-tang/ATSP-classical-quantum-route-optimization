# QAOA benchmark v2: protocol and manual execution (final single-instance design)

Benchmark v2 compares the three classical optimizers (COBYLA, SPSA, Adam) and the two
simulators (Aer, Reference) for QAOA on **one** problem instance. That instance is I1, the
5-location Phnom Penh ATSP (16 qubits), read from `data/phnom_penh_matrix.csv`.

**Scope.** The conclusions apply to this single five-location instance. They do not establish
generalization to other road networks, sizes or cost structures.

The v1 benchmark is archived unchanged in `results/archive/old_benchmark_v1/` (configuration
fingerprint `996fbd55…7064`). Nothing runs automatically. You start every stage by hand; you
can stop it with Ctrl+C at any time, and it resumes where it stopped.

All commands are PowerShell, run from the repository root with the project's virtual
environment activated (`.\.venv\Scripts\Activate.ps1`).

## 1. What is measured

| Item | Value |
|---|---|
| Instance | I1 only: `data/phnom_penh_matrix.csv` (OSRM directed road distances, © OpenStreetMap contributors, ODbL) |
| Optimizers | COBYLA (scipy defaults), SPSA (calibrated, seeded, every iterate measured once), Adam with **finite-difference** gradients (central, h = 1e-4). Default update rules and settings; no tuning |
| Simulators | Aer (`qiskit_aer` EstimatorV2 / SamplerV2, statevector, exact) and Reference (`StatevectorEstimator` / `StatevectorSampler`) |
| Depth | p = 2 (primary) and p = 1 (supporting) |
| Budget | 1,000 circuit executions per run (objective evaluations, including gradient probes, plus gradient circuits), enforced by `ObjectiveEvaluator` |
| Checkpoints | 100, 250, 500 and 1,000 executions, read from the same run (see §1.3) |
| Shots | 8,192 per final sampling, not charged to the budget: one sampling at the best candidate (primary) and one at the returned point (secondary) |
| Seeds | 0–9. One shared start per (seed, p), used by every optimizer and simulator. SPSA directions and the sampler use separate seeded streams, `SeedSequence([seed, 1])` and `SeedSequence([seed, 2])` |
| Restarts | 1 |
| Primary evidence | the **exact** measurement distribution (statevector) at the compared point: P(optimal), P(valid), E[distance \| valid] / optimum, enrichment over random guessing, and the exact S-shot numbers for S = 1,024 / 4,096 / 8,192 |

### 1.1 Stages

| Stage | Runs | What |
|---|---|---|
| A | (no optimization) | **Simulator equivalence on I1** at p = 1 and 2, at 20 parameter points per depth (the starts of seeds 0–9 plus 10 extra seeded points). Checks: <ul><li>Aer, Reference and an independent statevector agree within a relative tolerance of 1e-8;</li><li>sampled counts are consistent with the exact distribution (§1.4; α = 1e-3);</li><li>per-call timings (single estimator call, batched estimator call, sampler call);</li><li>peak memory, measured in a fresh process per simulator.</li></ul> |
| B | **120** | The main comparison. I1 × {COBYLA, SPSA, Adam} × {Aer, Reference} × p ∈ {1, 2} × seeds 0–9: 60 Aer runs and 60 Reference runs |
| D | 8 | **Adam gradient check.** Exact parameter-shift Adam vs finite-difference Adam, 20 steps each, on I1 with Aer, p = 1, 2, seeds 0 and 1. A check, not part of the 120 |

**Stages C and C′ no longer exist.** Instances I2–I5 are not part of the benchmark.
- I2 and I3 were never created, and nothing is fetched from the network.
- I4 and I5 (`data/benchmark_instances/`) are retired. They are kept only for provenance and are not read by `create`, `run` or `analyze`.

**Pilot (done).** `results/qaoa_benchmark_v2/pilot_20261203_210501/` holds the 8 pilot runs: Aer, seed 1000, and the COBYLA path-independence check.
- It is kept for reference only.
- It is not re-run, not counted, and never used for selection.
- The CLI can no longer start a pilot. `pilot-summary` prints its stored `pilot_check.json`.

### 1.2 Which point is compared, and what is charged

Each run records three points. All three have exact metrics in `runs/<id>.json` under `exact`.

| Point | Role | Definition |
|---|---|---|
| `best_candidate` | **primary: the agreed best-candidate comparison** | The actually evaluated candidate point with the lowest measured energy within the budget (the first on ties). **COBYLA:** every evaluated point. **Adam:** its start and every iterate, never its finite-difference probes. **SPSA:** its start and every iterate θ_k, each measured once at its own parameter vector (see below), never its probe pairs θ_k ± c_k·Δ or its calibration pairs. Its parameters (`final_params.best_candidate`), its measured energy (`energies.best_candidate_judged`), its exact distribution (`exact.best_candidate`), the final sampling (`sampled`) and the decoded route (`sampled.best_route`) all refer to this one point |
| `returned` | secondary: the native result | What the optimizer returns: COBYLA's x, or the last SPSA or Adam iterate. Exact distribution (`exact.returned`) and a second 8,192-shot sampling with the same sampler seed (`sampled_returned`) |
| `best_evaluated` | transparency only | The lowest energy among all evaluated points, probes included |

Which point is used for what (also stored in each record as `points_used`):

| Use | Point |
|---|---|
| Primary optimizer comparison | `best_candidate` |
| Exact probabilities | `best_candidate` (primary), `returned` (secondary), each at its own parameters |
| Final sampling | `best_candidate` (`sampled`, raw counts `counts`); `returned` (`sampled_returned`, raw counts `counts_returned`) |
| Route decoding | the best-candidate counts |

**SPSA candidate evaluation.** SPSA's update uses only the two probe energies E(θ_k ± c_k·Δ); it never measures θ_k itself. The mean of the two probe energies is not E(θ_k), so the benchmark does not use it.
- Instead, SPSA runs with `SpsaConfig(evaluate_iterates=True)`: after each update, the new iterate θ_{k+1} is measured once at its actual parameter vector (role `candidate`), and that measurement is charged to the budget.
- The measured value never enters the update and consumes no random numbers, so the update rule and the sequence of iterates are unchanged. A unit test checks that the probe points are identical with and without the measurement.
- A step starts only if its 3 executions (2 probes + the iterate) still fit in the budget, so no step is half-paid and the budget is never exceeded.
- The start point is measured first (the baseline) and is a candidate.

**Cost per run (charged to the 1,000-execution budget).**

| Optimizer | Executions | Steps within 1,000 |
|---|---|---|
| COBYLA | 1 per evaluation | up to 1,000 evaluations |
| SPSA | 1 start + 10 calibration + 3 per step (2 probes + 1 iterate) | 329 steps, 998 executions |
| Adam, finite differences | 1 start + (2P probes + 1 iterate) per step: 5 at p = 1, 9 at p = 2 | 199 measured iterates at p = 1, 111 at p = 2 |

Every evaluated point is tagged with a role, recorded in `evaluation_roles`:
- `candidate`: the start, COBYLA points, Adam and SPSA iterates;
- `probe`: a finite-difference or SPSA probe;
- `calibration`: SPSA's 10 calibration evaluations at the start.

The record's `counters` give these separately (`candidate_evaluations`, `gradient_probe_evaluations`, `calibration_evaluations`). All three are charged to the 1,000-execution budget.

Not charged, and recorded separately:
- the final-energy verification of an unevaluated returned point (Adam's last iterate when the budget stops it after the probes);
- the two final samplings (`counters.uncharged_final_sampling`);
- the exact statevector analysis.

### 1.3 Checkpoints

Checkpoint b is the best candidate, by the same rule, among the points evaluated within the first b circuit executions. Candidates, gradient probes and calibration points each occupy one execution (in Stage B there are no other charged circuits). Checkpoints are read from the single 1,000-execution run.

That is valid only if an optimizer's first b evaluations do not depend on the total budget. What the code shows:
- **SPSA:**
  - its random stream is seeded from the run seed only (`SeedSequence([seed, 1])`);
  - the calibration draws and one Rademacher draw per step happen in a fixed order;
  - the gains a_k and c_k depend only on k;
  - the iteration cap is fixed (100,000), so the budget only raises the stop.
- **Adam:** deterministic; its step depends only on k and the gradients, and its convergence test (step norm < 1e-6) does not involve the budget.
- **COBYLA:** scipy receives the budget as `maxiter`, so independence is not guaranteed by construction.

What is verified:
- **COBYLA:** verified empirically by the pilot (`pilot_check.json`, `cobyla_path_independence`), over the first 100 evaluations at p = 1 and 2.
- **SPSA and Adam:** unit tests on the 4-location toy problem (budgets 40 vs 120). These are **not** evidence for I1.
- **I1: still requires an experiment.** Run `checkpoint-check` (§4) once after `create`. For each optimizer at p = 1 and 2 (Aer, seed 0, Stage B settings), it runs budgets 100 and 250 and requires:
  - identical roles;
  - angles and energies equal within 1e-9 over the shorter run;
  - the same best candidate at b = 100.

  The result goes to `checkpoint_check.json`. The report states whether the check passed, and calls Figure 2 and the checkpoint medians **provisional** until it has passed.
  - The check covers one seed. It supports, but does not prove, path independence for the other seeds.
  - Aer runs multithreaded. If its floating-point reductions are not bitwise reproducible, tiny differences could grow along a trajectory; the check would expose that on I1.

### 1.4 Stage A sampling statistics

With 2^16 = 65,536 outcomes and 8,192 shots, almost every expected count is far below 1. An asymptotic chi-square or G-test over the outcomes therefore has no valid p-value.

The earlier version applied a chi-square test to Hamming-weight classes merged to expected ≥ 5. That was approximately valid but coarse. It has been replaced, for each case (point, depth, simulator), by:
1. **Total variation distance** between the empirical and exact distributions over all 65,536 outcomes, **Monte Carlo calibrated**:
   - M = 9,999 multinomial samples of 8,192 shots are drawn from the exact distribution (seeded);
   - p = (1 + #{T_sim ≥ T_obs}) / (M + 1). This is valid for any M; the smallest attainable p is 1e-4, below α = 1e-3.
2. **Pearson chi-square on the 17 Hamming-weight classes**, without bin merging, calibrated by the same Monte Carlo samples.
3. **Exact two-sided binomial test** on the number of valid shots.

A sampled outcome with exact probability 0 fails the case outright. A case passes if all three p ≥ α. With 8 cases × 3 tests there is no multiplicity correction, so roughly 0.024 false alarms are expected by chance.

Limitations:
- The total variation test has low power against small differences spread over many outcomes. It detects gross disagreement, such as wrong bit order, a wrong circuit or a biased sampler; it does not detect subtle bias.
- Simulator equivalence rests mainly on the estimator comparison (1e-8). The sampler tests check consistency with the exact distribution, not equality between simulators, whose random generators differ.

### 1.5 Selection procedure (frozen in the configuration before any run)

**Optimizer.**

*Primary set:* I1, p = 2, Aer, seeds 0–9. That gives **10 paired observations** (blocks = seeds) per optimizer.

0. **Eligibility.**
   - No failed run and no non-finite energy.
   - P_1024(at least one valid tour) ≥ 0.99 at the best candidate in ≥ 90 % of the 10 runs.
1. **Primary metric: log10 enrichment of exact P(optimal) at the best candidate over the uniform baseline** (1/2^16).
   - Zeros are kept: P = 0 is floored at 1e-300 for the logarithm, and the zero counts are reported.
   - Friedman test across the eligible optimizers.
   - Every pair is compared with a two-sided exact Wilcoxon signed-rank test, Holm-corrected over the pairs. The output gives the median paired difference and its 95 % bootstrap interval (10,000 seeded resamples).
   - **An optimizer is selected** if it beats every other one with Holm-adjusted p < 0.05 **and** a median advantage beyond the equivalence margin (a ratio of 1.10, i.e. log10 1.10).
   - Otherwise the **top group** is kept: the best-median optimizer, plus every optimizer it does not beat in that sense.
2. **Secondary, P(valid):** log10 enrichment of exact P(valid). The same test, applied within the top group.
3. **Secondary, distance ratio:** E[distance | valid] / optimum (lower is better; margin 0.01). The same test, applied within the top group.
4. **Otherwise: "no statistically supported winner".** The indistinguishable optimizers are listed. There is **no tie-break order**, and no winner is forced.

Reported but not used to decide:
- descriptive measures: wins per seed, IQR, worst seed, executions used, checkpoints, run time;
- supporting selections, with the same procedure run on:
  - p = 1;
  - the Reference simulator at p = 2;
  - the returned (native) point at p = 2.

If they disagree with the primary result, the report says so.

**Power.** With n = 10 the smallest possible two-sided exact Wilcoxon p-value is 2/1024 ≈ 0.002, or ≈ 0.006 after Holm correction over three pairs. A winner therefore needs to be better on (almost) every seed.

If any planned run of the primary set is missing or failed, **no optimizer is selected**.

**Simulator.**
1. Stage A must pass.
2. Then the faster simulator wins, judged by the median Reference/Aer run-time ratio over the 60 paired Stage B runs, provided its bootstrap 95 % interval excludes 1.
3. Otherwise, the one with lower peak memory (by more than 10 %) wins.
4. Otherwise, Reference wins (fewer dependencies).

All times are wall-clock **simulation** times on the benchmark computer, not quantum hardware
times. Exact probabilities exist only in simulation.

## 2. Check the instance

```powershell
python -m atsp.experiments.optimizer_simulator_benchmark_v2 instances status
```

Expected output:

```
I1: ready - Phnom Penh, 5 locations, OSRM directed road distances (data/phnom_penh_matrix.csv)
Data: © OpenStreetMap contributors, <licence>
```

The check only reads the files. It verifies that:
- the matrix is 5 × 5 and asymmetric;
- the diagonal is zero and the off-diagonal entries are positive;
- the metadata keeps the OpenStreetMap attribution.

It never fetches or rewrites anything.

## 3. Create the benchmark

```powershell
python -m atsp.experiments.optimizer_simulator_benchmark_v2 create
```

`create` does the following, and runs no QAOA:
1. Validates I1.
2. Freezes the full configuration: the instance and its hash, the penalty weight, the shared starts, the budgets, the Stage D budgets, the candidate and checkpoint rules, the selection protocol, library versions and the 128-run plan.
3. Runs Adam's finite-difference gradient check against an independent statevector gradient. If the check fails, nothing is created.
4. Creates `results/qaoa_benchmark_v2/benchmark_YYYYMMDD_HHMMSS/`.

Expected output:

```
Created results\qaoa_benchmark_v2\benchmark_…
Fingerprint <64 hex characters>
{"B": 120, "D": 8, "P": 0}
```

A `benchmark_*` directory created with earlier code has a different configuration fingerprint. The Phase 6.2.1 changes alter the SPSA settings, the candidate rule, the sampling point and the Stage A test, so any command on such a directory refuses to run. Create a new one; never mix runs from two configurations. The pilot's SPSA runs used the old SPSA, without iterate evaluation; this is one more reason the pilot stays reference-only.

Directory layout:

```
benchmark_YYYYMMDD_HHMMSS/
  config/experiment_config.json   frozen configuration (+ config_fingerprint, created_at)
  config/environment.json         computer, Python, library versions, git commit
  config/gradient_check.json      finite-difference gradient validation
  config/instances/I1.csv         snapshot of the matrix (+ I1.meta.json)
  run_manifest.csv                one row per planned run: status, P(optimal) at the best candidate and at the returned point, executions, time
  runs/<run_id>.json              one sealed record per run (written when the run finishes)
  raw_counts/<run_id>.json        the 8,192-shot counts: `counts` at the best candidate, `counts_returned` at the returned point
  stage_a/simulator_equivalence.json
  checkpoint_check.json           I1 checkpoint path-independence check (written by `checkpoint-check`)
  analysis/                       written by `analyze`
```

Run ids look like `B_I1_SPSA_reference_p2_s07`: stage, instance, optimizer, simulator, depth and seed.

## 4. Run the stages

`latest` means the newest `benchmark_*` directory; you can also give its path. Each command:
- verifies that the current code and data still reproduce the frozen configuration, and refuses to run if they do not;
- takes a lock, so only one runner works at a time;
- skips completed runs;
- writes each run atomically when it finishes.

```powershell
python -m atsp.experiments.optimizer_simulator_benchmark_v2 run latest --stage A
python -m atsp.experiments.optimizer_simulator_benchmark_v2 checkpoint-check latest
python -m atsp.experiments.optimizer_simulator_benchmark_v2 run latest --stage B
python -m atsp.experiments.optimizer_simulator_benchmark_v2 run latest --stage D
```

`--stage all` runs A, B and D in order; it does not run `checkpoint-check`.

**Checkpoint check** (§1.3). It runs 6 optimizer runs per budget (3 optimizers × p = 1, 2), at budgets 100 and 250 on Aer with seed 0: 2,100 executions in total, a few minutes. It does not touch the 128 planned runs and is never used for selection.
- It prints one line per optimizer and depth, then `{"passed": true}` or `{"passed": false}`.
- If it fails, the checkpoint medians and Figure 2 must not be interpreted: report the failure. The final-budget results (1,000 executions) are unaffected.

**Stage A**
- Prints progress lines, then `{"estimator": true, "sampler": true, "sampler_tests": <n>, "sampler_tests_failed": 0}`.
- If `estimator` is false, stop and investigate: the simulators disagree.
- A few sampler tests falling below α are possible by chance; the report lists them.

**Stages B and D**
- Print one line per run: `[ 37/120] B_I1_SPSA_aer_p2_s04  P(opt) best candidate=…% returned=…% max_evaluations exec=1000 (… s)`.
- Then print a JSON tally, e.g. `{"planned": 120, "completed_before": 0, "completed_now": 120, "failed_now": 0}`, and the status per stage.

**Interrupting and resuming**
- Ctrl+C stops the stage. Run the same command again to continue.
- A failed run is retried on the next run of the stage; the old record is kept under `runs/failed/`.
- A damaged or unsealed record is moved to `runs/corrupt/` and the run is repeated.

Progress at any time:

```powershell
python -m atsp.experiments.optimizer_simulator_benchmark_v2 status latest
```

Expected output:

```json
{"directory": "…", "kind": "benchmark", "stage_A": "completed", "checkpoint_check": "passed",
 "runs": {"B": {"completed": 37, "failed": 0, "pending": 83}, "D": {"completed": 0, "failed": 0, "pending": 8}}}
```

The pilot's stored check (read-only):

```powershell
python -m atsp.experiments.optimizer_simulator_benchmark_v2 pilot-summary
```

### How long it takes (estimate)

The estimates use the v1 timings on the development computer: about 0.06–0.15 s per execution on Aer; on Reference, about 0.6 s at p = 1 and about 1.05 s at p = 2. The pilot's `timing_aer` gives the Aer figure for your own computer.

| Stage | Estimate |
|---|---|
| A | about 10–20 minutes, plus about 1–3 minutes for the Monte Carlo sampler tests (8 cases × 9,999 replicates) |
| Checkpoint check | a few minutes (2,100 Aer executions) |
| B, Aer half (60 runs × 1,000 executions) | about 1–3 h |
| B, Reference half | about 5 h at p = 1 + 9 h at p = 2, **about 14 h** |
| D | ≈ 4,661 and 9,301 executions per parameter-shift run at p = 1 and 2, **about 1 h** on Aer |

Stage B can be split across several sessions; resuming loses only the run in progress.

## 5. Analysis

```powershell
python -m atsp.experiments.optimizer_simulator_benchmark_v2 analyze latest
```

The analysis reads only the sealed records and the Stage A file. It never runs QAOA, and it rewrites only `analysis/`, so you can run it again at any time.

Expected output:

```
Analysis written to results\qaoa_benchmark_v2\benchmark_…\analysis
{"optimizer": "<winner or null>",
 "optimizer_status": "selected" | "no statistically supported winner" | "no eligible optimizer" | "incomplete",
 "optimizer_decided_at": "…", "simulator": "aer" | "reference" | null, "simulator_status": "…", "scope": "…"}
```

While runs are missing, the tables and graphs of the completed runs are still written, but no optimizer is selected (status `incomplete`). A winner is never chosen from partial data.

Files in `analysis/`:

| File | Content |
|---|---|
| `REPORT.md` | The decision and its scope; the comparison point; the Friedman test and pairwise tests; supporting selections; both tables; the three figures; Stage A; p = 1 vs p = 2; consistency across seeds; Stage D; limitations and unexpected results; the OpenStreetMap attribution |
| `optimizer_summary.md` / `.csv` | **Optimizer table**, per optimizer × depth × simulator. Columns: median, quartiles and worst exact P(optimal) % at the best candidate; P(optimal) at the returned point; runs at 0; enrichment; exact P(valid) %; E[d\|valid]/optimum; sampled valid rate; executions; time |
| `simulator_summary.md` / `.csv` | **Simulator table**, per simulator × depth. Columns: median time per Stage B run; estimator and sampler time; Stage A per-call times; peak memory; Reference/Aer ratio |
| `selection.json` | Every step of the primary selection (Friedman test, pairwise Wilcoxon, Holm-adjusted p, bootstrap intervals), the supporting selections and the simulator decision |
| `summary.json` | Everything above in one file |
| `runs.csv`, `checkpoints.csv` | One row per run, and one per (run, checkpoint): the raw numbers behind the tables and graphs |
| `figures/*.png` + `figures/*.csv` | The three graphs and, next to each, the exact numbers plotted |

### The three graphs (`analysis/figures/`, Matplotlib, one per figure)

**`1_optimizer_performance.png`.** Optimizer performance as exact P(optimal) at the best candidate.
- Aer, seeds 0–9; p = 1 and p = 2 drawn separately.
- Every run is shown, on a log axis, with a median tick per group and a dashed line for the uniform baseline.
- Runs with P(optimal) exactly 0 sit on a separate row labelled "0", with "n at 0" printed above it.
- The CSV also lists P(optimal) at the returned point.

**`2_optimization_convergence.png`.** Convergence at p = 2.
- Median exact P(optimal) of the best candidate within 100, 250, 500 and 1,000 executions, on Aer.
- One line per optimizer.

**`3_simulator_runtime.png`.** Simulator runtime.
- Median wall-clock time per Stage B run, in seconds, for Aer and Reference.
- p = 1 and p = 2 are shown as separate groups; 30 runs per bar.

The graphs illustrate the result. **The decision comes from the selection procedure, never
from how a graph looks.**

## 6. Tests and checks (run manually)

```powershell
pytest tests\test_exact_distribution.py tests\test_benchmark_instances.py tests\test_benchmark_v2.py
pytest
ruff format src\atsp\qaoa\optimizers.py src\atsp\qaoa\optimizer.py src\atsp\experiments\benchmark_instances.py src\atsp\experiments\optimizer_simulator_benchmark_v2.py src\atsp\experiments\benchmark_v2_analysis.py src\atsp\experiments\benchmark_v2_charts.py tests\test_benchmark_instances.py tests\test_benchmark_v2.py
ruff check .
```

`tests/test_benchmark_v2.py` takes longer than the other tests:
- It creates a pilot-kind directory in a temporary folder, to exercise execute and resume with faked runs.
- It runs one real 40-execution QAOA run per optimizer.
- It runs the SPSA and Adam path-independence checks on the toy problem.

Its analysis tests use synthetic records written only to the temporary folder. They are not benchmark results.

## 7. After the benchmark

The web app keeps the v1 configuration (COBYLA + Aer) until a completed v2 analysis has been reviewed. Adopting a different result is a separate, manual change to `src/atsp/api/qaoa_profile.py` and its tests.
