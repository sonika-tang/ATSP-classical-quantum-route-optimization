# Archived benchmarks

Benchmarks that are finished and superseded. They are kept **unchanged** (no file is edited,
re-run or deleted) so that every earlier decision can still be checked. New benchmarks never
write here, and benchmark v2 never reads from here.

| Folder | Benchmark | Status |
|---|---|---|
| `old_benchmark_v1/` | `benchmark_20261202_134734`: COBYLA, SPSA, Adam × Aer, Reference × p = 1, 2 × 3 seeds on the Phnom Penh instance; budget 100 evaluations, 4,096 shots; 36 runs. Configuration fingerprint `996fbd55…7064` | Archived when benchmark v2 started (moved from `results/QAOA_Benchmark/`, byte for byte). It selected the web app's current configuration (COBYLA + Aer + random initialization) |

Why v1 was superseded (Phase 6.1 review): the budget of 100 evaluations was too small for
SPSA and Adam to finish, the decision used sampled valid rates rather than the exact
probability of the optimal tour, only one instance and three seeds were used, and Adam could
return a worse point than one it had already evaluated.

Its run records, raw counts, charts and `experiment_config.json` are the original files;
`experiment_details/selected_configuration.json` still records the folder the benchmark was
first run in. Do not run `--resume` or `--analyze` on this folder: both write into it. To
re-check the v1 analysis, copy the folder elsewhere first and analyze the copy.
