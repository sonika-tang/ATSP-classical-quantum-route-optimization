# QAOA backend: cleanup fixes and maintenance guide

This document records the fixes made on `feature/qaoa-cleanup-fixes-frontend` on top of the
teammate's `refactor/qaoa-cleanup` branch (reviewed at commit `c9e82a1`), and explains how to
maintain the Python QAOA backend. It covers the backend only; no frontend was built.
(The web app was added later; see [`web_app.md`](web_app.md). Its QAOA optimizer and simulator
are now fixed to COBYLA + Aer, see [`qaoa_optimizers.md`](qaoa_optimizers.md) section 6.)

> **Later change (scope narrowed).** The penalty experiment `real_experiment.py` and its
> `results/qaoa_real/`, the five-optimizer `optimizer_experiment.py` and its
> `results/qaoa_optimizer_comparison/`, the `hamiltonian.py` shim, and the Nelder–Mead and
> Powell optimizers have been retired. The supported scope is COBYLA, SPSA and Adam on the Aer
> and Reference simulators, compared by `atsp.experiments.optimizer_simulator_benchmark`
> (`results/QAOA_Benchmark/`). Sections below that describe the retired experiment are kept as
> a record of what was verified at the time; see
> [`qaoa_api_migration.md`](qaoa_api_migration.md#retired-no-longer-importable).

The mathematics did not change. Every operator, energy and validated number from the earlier
milestones is reproduced (section 9).

## 1. Module organization

```
matrix
  -> qubo_builder.build_qubo            classical QUBO: C(x) + λ (P_position + P_city)
  -> ising.qubo_to_ising                E0, h_i, J_ij
  -> qiskit_operator.ising_to_sparse_pauli_op
     (qiskit_operator.build_cost_hamiltonian chains the three)
  -> circuit.build_qaoa_circuit         ansatz of cost_op / scale, transpiled (docs/qaoa_circuit.md)
  -> optimizer.optimize / optimize_layerwise   COBYLA on <H_C>
  -> solver.sample_counts -> decode_counts -> compute_metrics
     (solver.run_qaoa does all of it)
primitives.py    which estimator / sampler simulate the circuits
penalty.py       λ analysis and its result schema
experiments/optimizer_simulator_benchmark.py   the optimizer × simulator benchmark
```

Dependencies point one way: `qubo_builder` → `ising` → `qiskit_operator` → `circuit` →
`optimizer` → `solver` → `experiments.optimizer_simulator_benchmark`, with `primitives` used by
`optimizer`, `solver` and the benchmark. There are no import cycles: the scale rule is
`qiskit_operator.hamiltonian_scale`, so `qiskit_operator` never imports `circuit`.

Moves made in this round, and why:

| What | From | To | Why |
|---|---|---|---|
| `build_cost_hamiltonian`, `identity_offset` | `circuit.py` | `qiskit_operator.py` | They build and inspect the operator, not the circuit |
| `circuit_resources_with_gate_counts` | `solver.py` | `circuit.py` | `draw_circuits` no longer imports the solver just for a metrics helper |
| `make_estimator`, Aer method constant | `optimizer.py` | `primitives.py` | One place decides the simulator for both estimator and sampler |

## 2. Public API changes and compatibility

The full table is in [`qaoa_api_migration.md`](qaoa_api_migration.md). In short:

- Names used on `feature/qaoa-real-hamiltonian` (the version teammates know) keep working:
  `solver.expected_energy`, `solver.sample`,
  `solver.circuit_resources`, the old `decode_counts(counts, n_cities, matrix)` call,
  `PenaltyAnalysis.lower_bound` / `.candidate`, `QAOAOptimizationResult.restart_energies` /
  `.restart_evaluations`. Each warns with `DeprecationWarning` and returns the same object or
  value as the new name, so there is still exactly one implementation.
- Intentional breaks, documented rather than shimmed: the `compute_metrics` dictionary keys,
  the `QAOAOptimizationResult` constructor, frozen result records, and names that only ever
  existed on the unmerged cleanup branch.
- The old `atsp.qaoa.hamiltonian` alias has since been retired (use `qubo_builder`).

## 3. Simulator selection

`primitives.py` defines two named simulators. Both are exact and noise-free.

| Name | Estimator | Sampler | Use |
|---|---|---|---|
| `"aer"` (default) | `qiskit_aer.primitives.EstimatorV2` | `qiskit_aer.primitives.SamplerV2` | Normal runs; about 13–16× faster on 16 qubits |
| `"reference"` | `qiskit.primitives.StatevectorEstimator` | `qiskit.primitives.StatevectorSampler` | The pre-Aer pipeline; the benchmark's second simulator |

Aer runs with `method="statevector"` and precision 0, so `<H_C>` is exact.

```python
run_qaoa(matrix, lam, reps, restarts, shots, seed, simulator="reference")
run_qaoa(matrix, lam, reps, restarts, shots, seed, estimator=est, sampler=smp)
```


Rules:

- A simulator name and an explicit primitive are mutually exclusive. Passing both raises
  `ValueError`, so a configuration can never name one simulator and run another.
- A primitive that is not passed is built from the simulator name (default `"aer"`).
- `seed` seeds the optimizer's random starts and any sampler built by the package. An injected
  sampler keeps its own seed; `sample_counts(seed=..., sampler=...)` is rejected rather than
  silently ignoring the seed.
- `optimize`, `optimize_layerwise`, `sample_counts` and `run_qaoa` all accept the same choice.

**Common interface.** `SimulatorConfig(simulator=..., shots=..., seed=...)` is the single
validated description of a named simulator. Shots are required, so there is no hidden default.
The mode (`"ideal_statevector"`), method and estimator precision (0) follow from the name.
`config.build()` returns a `SimulatorPrimitives` with `estimator`, `sampler`, `name`, `mode`,
`method`, `sampler_seed`, `shots` and `metadata()`. `run_qaoa` gets its primitives from
`resolve_primitives(simulator, estimator, sampler, seed=..., shots=...)`, which applies the
rules above. The optimizer receives only the estimator and `sample_counts` only the sampler, so
neither knows which simulator built them. Simulator settings stay separate from optimizer
configs and are fixed by `atsp.api.qaoa_profile` in the application.

**Metadata** (`QAOARunResult.simulator`) keeps its original keys and values: `simulator`,
`estimator`, `sampler`, `aer_method`, `sampler_seed` and `versions` (Python, Qiskit,
Qiskit Aer, NumPy, SciPy). It adds:
- `mode` and `method`: `None` once anything was injected;
- `estimator_precision`: read from the estimator object, `None` if it exposes none;
- `shots`;
- `injected`: which primitives the caller supplied.

A run with an injected primitive is always labelled `"custom"`, never `"aer"` or
`"reference"`.

**What agrees across simulators and what does not.** Expected energies agree to about 1e-11
(tested on toy and real, p = 1 and 2). Sampled counts and COBYLA paths do **not**: each
simulator has its own random generator, and COBYLA turns 1e-12 energy differences into
different angles. Tests therefore compare energies across simulators and compare counts only
between runs that use the same primitives.

## 4. Experiment reproducibility

Every `QAOARunResult` has a `simulator` dict, produced by `primitives.simulator_metadata`:

```json
{"simulator": "aer", "estimator": "qiskit_aer.primitives.EstimatorV2",
 "sampler": "qiskit_aer.primitives.SamplerV2", "aer_method": "statevector",
 "sampler_seed": 0,
 "versions": {"python": "...", "qiskit": "2.6.2", "qiskit_aer": "0.18.4",
              "numpy": "...", "scipy": "1.17.1"}}
```

`"simulator"` is `"custom"` when any primitive was injected. `run.report()` also includes
`seed` and `simulator`. The benchmark stores the same provenance in every run record, and
`--resume` refuses to continue unless the current code and data reproduce its frozen
configuration.

**Verified at the time on the (since retired) penalty-experiment results.**

- All 16 runs in `results/qaoa_real/qaoa_runs.csv`, re-sampled at their recorded angles with the
  reference primitives, give exactly the stored valid, optimal, best-distance and rank values, and
  exactly the stored final energy. The test suite checks three of them.
- Full re-runs from the record (optimizer included) of screening λ = 20, seed 0 and follow-up
  λ = 36.764375, seed 1 reproduced **every stored field** except the wall-clock `seconds`.

Bit-for-bit reproduction also needs the same library versions. Schema-1 files did not record
them; the historical runs reproduce with qiskit 2.6.2, qiskit-aer 0.18.4 and scipy 1.17.1
(`requirements.txt`).

Result files are never regenerated or overwritten: the benchmark refuses to overwrite a
completed run.

## 5. Penalty-analysis result schema

`penalty_analysis.json` now carries `"schema_version"`.

| Version | Where | Analysis field names | Simulator recorded |
|---|---|---|---|
| 1 (no key) | the retired `results/qaoa_real/` | `lower_bound`, `candidate` | No; inferred as `"reference"` (marked `"inferred": true`) |
| 2 | New runs | `penalty_weight_bound`, `suggested_penalty_weight`, plus `lower_bound` / `candidate` as aliases with the same values | Yes, with versions |

- `PenaltyAnalysis.to_dict()` writes the current names (and the aliases by default).
- `PenaltyAnalysis.from_dict()` reads either spelling and raises `ValueError` if both are
  present with different values, or if a field is missing.
- The experiment-record reader (`real_experiment.load_experiment_record`) and the schema-1
  files in `results/qaoa_real/` were retired with the penalty experiment.

The legacy aliases can be dropped in a future schema 3; readers should use the current names.

## 6. Layerwise random streams

`optimizer.depth_seed_sequences(seed, max_reps)` gives each depth its own stream:

- depth 1 uses `np.random.SeedSequence(seed)` itself, the stream `np.random.default_rng(seed)`
  uses, so a layerwise p = 1 equals a plain `optimize(seed=seed)`;
- depth k > 1 uses child k − 2 of that sequence (`SeedSequence.spawn`), which never overlaps the
  parent or another child.

The same master seed reproduces the whole run. Before this fix every depth reused the master
seed, so random restarts at depth 2 started with the same numbers as depth 1. The tests check
that each depth's random starts are exactly those of its own stream, that no random value repeats
anywhere in a 3-depth run, and that different master seeds give different starts.

## 7. Non-finite optimizer results

- A run's `energy` is the value the package itself evaluated at the returned angles, **not**
  scipy's `result.fun`. COBYLA silently replaces a NaN or +inf objective by `fun = 1e30` and −inf
  by `fun = −1.8e308`. Both are finite, so the old code would have recorded them, and −1.8e308
  would have been chosen as the best run.
- `QAOAOptimizationResult.best_run` picks the lowest **finite** energy (first on ties). NaN, +inf
  and −inf are never selected. If no restart is finite, `best_run`, `best_params`,
  `best_energy` and `best_index` raise `optimizer.NonFiniteEnergyError` (a `ValueError`).
- A run with a non-finite energy anywhere in its history is never reported as `converged`.

### Run result contract and early validation (Phase 5.3)

`run_qaoa` rejects bad input before any circuit is simulated:

- penalty weight, optimizer type (`TypeError` unless it is a `CobylaConfig`, `SpsaConfig` or
  `AdamConfig`) and initialization;
- simulator / injected primitives, shots and seed (`primitives.resolve_primitives`);
- the distance matrix (`DistanceMatrixError`) and reps.

After optimization:

- No finite restart → `NonFiniteEnergyError`, raised before any sampling.
- Budget exhaustion is reported as termination `max_evaluations`, not as an error.
- Simulator exceptions propagate unchanged.

`QAOARunResult.report()` keeps every original key unchanged and adds:

- angles and work: `initial_betas`, `initial_gammas`, `objective_evaluations`;
- circuit: `gate_count`, `cx_count`;
- sampled route: `route_found`, `best_route`, `best_route_distance_km`,
  `optimality_gap_percent`, `valid_rate_percent`, `optimal_route_hit_rate`, `shots`;
- time: `execution_time_s`, the wall clock of the whole `run_qaoa` call on the simulator, not
  hardware time.

If no valid route was sampled, `route_found` is False and the route, distance and gap are
None. An invalid route is never reported. `tests/test_qaoa_pipeline_integration.py` runs the
whole pipeline for every optimizer × simulator pair at p = 1 and p = 2.

## 8. Toy and real validation

Checked by the test suite, and independently by recomputing everything from the QUBO
(section 9):

| | Toy (4 locations) | Real (5 locations) |
|---|---|---|
| Variables = qubits | 9 | 16 |
| Assignments / valid / invalid | 512 / 6 / 506 | 65,536 / 24 / 65,512 |
| λ | 20 (toy default) | 36.764375 (explicit, provisional) |
| Optimum | A → B → C → D → A, cost 10 | 0 → 2 → 4 → 3 → 1 → 0, 44.085 km |
| Pauli terms | 40 | 101 |
| Circuit scale | 24.25 | 88.2045 |

- QUBO = Ising = Pauli diagonal on every assignment (512 and 65,536).
- All valid energies equal `tour_cost`. The ground state is the brute-force optimum.
- The cost and mixer layers match a NumPy reference state, global phase included, for p = 1 and
  2 on both problems.
- Measurement bit order, decoding of all 24 real routes, and rejection of invalid assignments
  are covered.
- The layerwise smoke test runs p = 1 → 2 on 16 qubits and checks the qubit count, parameter
  transfer, bound circuits, and energies against an exact statevector. It forbids
  `SparsePauliOp.to_matrix` / `to_operator`, so no 65,536 × 65,536 matrix is ever built.

## 9. Test and lint commands

```bash
python -m pytest -q                                  # whole suite
python -m pytest -q -W error::DeprecationWarning     # also fail on deprecated API use
python -m pytest -q tests/test_qaoa_simulators.py    # simulators and reproducibility
python -m pytest -q tests/test_qaoa_pipeline_integration.py  # 6 combinations x p = 1, 2
pip install -r requirements-dev.txt                  # ruff 0.17.6, as in CI
ruff check .
ruff format --check .
```

Results on this branch: 488 passed, 0 failed, 0 skipped. `ruff check .` and
`ruff format --check .` both pass. The baseline was 410 tests on `refactor/qaoa-cleanup` merged
with `main` (417 on the cleanup branch alone; `main`'s own brute-force and data-fetch test
changes account for the 7).

Independent check: the cost operators built on this branch are term-for-term identical to those
of `feature/qaoa-real-hamiltonian` for the toy at λ = 20 and the real matrix at λ = 20, 32 and
36.764375. The Ising coefficients match E0 = c + Σa/2 + Σb/4, h_i = −a_i/2 − Σ(incident b)/4 and
J_ij = b_ij/4 to within 2.3e-13.

## 10. Known limitations

- **Cross-simulator reproducibility is energy-level only.** An Aer run cannot reproduce a
  reference run's counts or angles, and vice versa.
- **Injected primitives are recorded by class name only.** Their options and seeds are not
  captured.
- **Layerwise is not part of the benchmark.** It has unit and smoke tests but no recorded
  results.
- **The `compute_metrics` key rename has no runtime alias** (section 2).
- **The deprecated aliases should be removed** once teammates have migrated. They are listed in
  `solver._MOVED` and the deprecated properties (`atsp/qaoa/hamiltonian.py` is already gone).
- **The exhaustive checks stop at 16 variables.** Six locations would need 2²⁵ assignments.
