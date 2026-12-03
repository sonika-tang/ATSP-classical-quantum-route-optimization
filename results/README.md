# Results

**Start here:** [`QAOA_Benchmark/REPORT.md`](QAOA_Benchmark/REPORT.md). It is the current
benchmark (`benchmark_20261202_134734`, 36 runs) that chose the QAOA configuration used by
the web app: **COBYLA + Aer + random initialization**.

| Folder / file | What it contains |
|---|---|
| [`QAOA_Benchmark/`](QAOA_Benchmark/) | **Current benchmark**: COBYLA, SPSA and Adam on the Aer and Reference simulators, p = 1 and 2, 3 seeds |
| ├─ `REPORT.md` | the main report: setup, results, decision, limitations |
| ├─ `charts/` | six PNG charts drawn from the run records |
| └─ `supporting_data/` | `summary.csv` / `summary.json`, detailed tables, every run record (`runs/`), the raw measurement counts (`raw_counts/`) and the frozen settings, environment and validations (`experiment_details/`) |
| [`circuits/`](circuits/) | Diagrams of the 4-location toy QAOA circuit (p = 1, 2) |
| `brute_force_real.csv` | All 24 tours of the Phnom Penh problem, ranked; the optimum is 44.085 km |
| `brute_force_toy.csv` | All tours of the 4-location toy problem, ranked |

These files are experimental evidence: they are never overwritten. The commands that
produce them are listed in the main [`README.md`](../README.md#experiments-and-results).

The earlier `qaoa_real/` (penalty-weight study) and `qaoa_optimizer_comparison/` (five-optimizer
comparison) folders were retired together with the scripts that produced them; they are no
longer part of the research scope. `QAOA_Benchmark/` supersedes both.
