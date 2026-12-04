# Results

| Folder / file | What it contains |
|---|---|
| [`qaoa_benchmark_v2/`](qaoa_benchmark_v2/) | **Benchmark v2** (Phase 6): COBYLA, SPSA and Adam × Aer and Reference on one instance (I1, Phnom Penh), p = 1 and 2, seeds 0–9 (120 main runs), 1,000 circuit executions, 8,192 shots, exact-distribution metrics at the best candidate. Created by the runner; one sub-folder per benchmark (`benchmark_YYYYMMDD_HHMMSS/`). The completed pilot (`pilot_…/`) is kept alongside for reference only and is never read by a benchmark's analysis. Open `analysis/REPORT.md` inside a completed benchmark. How to run it: [`docs/qaoa_benchmark_v2.md`](../docs/qaoa_benchmark_v2.md) |
| [`archive/`](archive/) | Earlier benchmarks, kept unchanged and never mixed with v2 |
| └─ [`old_benchmark_v1/`](archive/old_benchmark_v1/) | Benchmark v1 (`benchmark_20261202_134734`, 36 runs, formerly `results/QAOA_Benchmark/`). It chose the configuration the web app still uses: **COBYLA + Aer + random initialization**. Open `REPORT.md` |
| [`circuits/`](circuits/) | Diagrams of the 4-location toy QAOA circuit (p = 1, 2) |
| `brute_force_real.csv` | All 24 tours of the Phnom Penh problem, ranked; the optimum is 44.085 km |
| `brute_force_toy.csv` | All tours of the 4-location toy problem, ranked |

These files are experimental evidence: they are never overwritten. The commands that
produce them are listed in the main [`README.md`](../README.md#experiments-and-results).

Benchmark v2 does not read, extend or reuse any v1 run: it has its own schema
(`atsp.qaoa.optimizer_simulator_benchmark/2`), its own folder and its own configuration
fingerprint. The web app keeps the v1 configuration until a completed v2 analysis has been
reviewed and adopted by hand.

The earlier `qaoa_real/` (penalty-weight study) and `qaoa_optimizer_comparison/` (five-optimizer
comparison) folders were retired together with the scripts that produced them; they are no
longer part of the research scope.
