# QAOA API migration guide

The QAOA cleanup (`refactor/qaoa-cleanup` and `feature/qaoa-cleanup-fixes-frontend`) split the
old `solver.py` into focused modules and renamed several names. This page lists every change
relative to `feature/qaoa-real-hamiltonian`, and what still works.

**Rule of thumb:** old imports keep working for now and emit a `DeprecationWarning` that names
the replacement. Every deprecated name resolves to the **same object** as the new one; no logic
is duplicated. Dictionary keys and CSV columns are the exception (see "Intentional breaking
changes").

## Module layout

| Module | Responsibility |
|---|---|
| `qubo_builder.py` (was `hamiltonian.py`) | Classical QUBO: route cost + λ × penalties, `calculate_qubo_energy` |
| `ising.py` | QUBO → Ising (`E0`, `h`, `J`) |
| `qiskit_operator.py` | Ising → `SparsePauliOp`; `build_cost_hamiltonian`, `identity_offset` |
| `circuit.py` | Scaled ansatz, transpilation, β/γ parameter helpers, circuit resources |
| `optimizer.py` | COBYLA, termination reporting, layerwise INTERP initialization |
| `primitives.py` (new) | Simulator selection: `make_estimator`, `make_sampler`, provenance |
| `solver.py` | Sampling, decoding, metrics, `run_qaoa` |
| `penalty.py` | Penalty-weight analysis and its result schema |
| `real_experiment.py` | Penalty experiment, result files, reading old result files |

## Renamed or moved, still working (deprecated)

| Old | New | Old form still works? |
|---|---|---|
| `atsp.qaoa.hamiltonian` | `atsp.qaoa.qubo_builder` | Yes, the module re-exports `build_qubo`, `calculate_qubo_energy`, `TOY_PENALTY_WEIGHT` and warns on import |
| `solver.build_cost_hamiltonian` | `qiskit_operator.build_cost_hamiltonian` | Yes (still imported by `solver`, no warning) |
| `solver.build_qaoa_circuit` | `circuit.build_qaoa_circuit` | Yes (still imported by `solver`, no warning) |
| `solver.optimize` | `optimizer.optimize` | Yes (still imported by `solver`, no warning) |
| `solver.split_params` | `circuit.split_params` | Yes (still imported by `solver`, no warning) |
| `solver.expected_energy` | `optimizer.expected_energy` | Yes, with warning |
| `solver.sample(circuit, params, shots, seed)` | `solver.sample_counts(...)` | Yes, with warning; same arguments |
| `solver.circuit_resources` | `circuit.circuit_resources_with_gate_counts` | Yes, with warning |
| `solver.build_qaoa_ansatz`, `solver.join_params`, `solver.BASIS_GATES` | `circuit.*` | Yes, with warning |
| `solver.classify_termination`, `solver.OptimizerRun`, `solver.CONVERGED`, `solver.MAX_EVALUATIONS`, `solver.OTHER_TERMINATION`, `solver.BETA_RANGE`, `solver.GAMMA_RANGE` | `optimizer.*` | Yes, with warning |
| `decode_counts(counts, n_cities, matrix)` | `decode_counts(counts, matrix)` | Yes, with warning; still raises `ValueError` if `n_cities != len(matrix)` |
| `PenaltyAnalysis.lower_bound` | `PenaltyAnalysis.penalty_weight_bound` | Yes, deprecated property |
| `PenaltyAnalysis.candidate` | `PenaltyAnalysis.suggested_penalty_weight` | Yes, deprecated property |
| `QAOAOptimizationResult.restart_energies` | `[run.energy for run in result.runs]` | Yes, deprecated property |
| `QAOAOptimizationResult.restart_evaluations` | `[len(h) for h in result.energy_history]` | Yes, deprecated property |
| `real_experiment.check_feasibility` | `real_experiment.verify_energy_spectrum` | No (script-internal) |
| `real_experiment.run_row`, `compare`, `best_runs`, `route_text` | `run_one_and_record`, `aggregate_by_lambda`, `best_runs_per_stage`, `format_route` | No (script-internal) |

To find remaining uses of deprecated names, run the tests with warnings as errors:

```bash
python -m pytest -W error::DeprecationWarning
```

## Intentional breaking changes

**`compute_metrics` keys** (a plain dict, so no alias mechanism is added). The new names state
their units and meaning; `valid_mean_cost_ratio` is deliberately not called an approximation
ratio, because only valid shots count.

| Old key | New key |
|---|---|
| `valid_rate` | `valid_rate_percent` |
| `gap` | `optimality_gap_percent` |
| `approximation_ratio` | `valid_mean_cost_ratio` |
| `p_optimum` | `optimal_frequency` |

The CSV columns written by `real_experiment` already used the new names before the cleanup, so
`results/qaoa_real/*.csv` is unaffected.

**`QAOAOptimizationResult` constructor.** It now takes only `runs` and `energy_history`;
`best_params`, `best_energy` and `num_evaluations` are derived properties. Code that only reads
results is unaffected. `best_run` now selects the lowest **finite** energy and raises
`optimizer.NonFiniteEnergyError` (a `ValueError`) if no restart has one.

**Frozen result records.** `DecodedSample`, `OptimizerRun` and `LayerwiseStep` are frozen
dataclasses; assigning to their fields raises `dataclasses.FrozenInstanceError`.

**Layerwise random starts for p ≥ 2.** Each depth now draws from its own random stream. Depth 1
is unchanged (it equals a plain `optimize(seed=seed)`); random restarts at depth 2 and deeper
differ from the first cleanup version for the same seed. Results from that version were not
committed.

**Cleanup-internal names moved again** (never on `main`, listed for the teammate's working
copies): `circuit.build_cost_hamiltonian` and `circuit.identity_offset` are now in
`qiskit_operator`; `solver.circuit_resources_with_gate_counts` is now in `circuit`;
`optimizer.SIMULATOR_METHOD` is now `primitives.AER_METHOD`; `optimizer.make_estimator` is
defined in `primitives` (and still importable from `optimizer`).

## Classical optimizers (later addition)

Five optimizers can now drive the same QAOA objective; see
[`qaoa_optimizers.md`](qaoa_optimizers.md). All changes are additive, and COBYLA stays the
default with identical results.

- **`optimize`, `optimize_layerwise`, `run_qaoa`** accept `optimizer=` (an
  `atsp.qaoa.optimizers.<Name>Config`; default `CobylaConfig()`). `maxiter` is now described
  as the per-restart budget of circuit executions. For COBYLA that is the same number as
  before.
- **`OptimizerRun`** gains defaulted fields: `optimizer`, `config`, `iterations`,
  `gradient_evaluations`, `gradient_circuit_executions`, `circuit_executions`,
  `primitive_calls`, `budget`, `energy_source`, `optimizer_seed`, `execution_time_s`.
  Existing constructors keep working.
- **Constants and `classify_termination`** are defined in `atsp.qaoa.optimizers` and still
  importable from `atsp.qaoa.optimizer`. There is a new termination `MAX_ITERATIONS` (the
  optimizer's own iteration limit, as opposed to `MAX_EVALUATIONS`, the budget).
- **`QAOARunResult.report()["optimizer"]`** is the optimizer actually used, no longer a
  constant. New report keys: `optimizer_config`, `iterations`, `gradient_evaluations`,
  `gradient_circuit_executions`, `circuit_executions`, `primitive_calls`,
  `evaluation_budget`, `energy_source`, `optimizer_seed`, `optimizer_time_s`.
- **API:** `config.qaoa.optimizer` accepts `{"name": ..., ...settings}`; the string `"COBYLA"`
  still works. `/api/capabilities` → `algorithms.qaoa.optimizers` lists five names (it was
  `["COBYLA"]`). `maxiter`'s upper bound rose from 1,000 to 5,000, because one exact Adam
  gradient costs 232 executions.
- **`optimizer._random_initial_point`** is now public as `random_initial_point`; the old name
  remains an alias.
- **Result files:** historical result files are unchanged and still read as before; they record
  `optimizer: COBYLA`. The comparison experiment writes its own schema,
  `atsp.qaoa.optimizer_comparison/1`, to a new folder.

## New API

```python
from atsp.qaoa.primitives import AER, REFERENCE
from atsp.qaoa.solver import run_qaoa

run = run_qaoa(
    matrix,
    penalty_weight=36.764375,
    reps=1,
    restarts=1,
    shots=4096,
    seed=0,
    maxiter=60,
    simulator=REFERENCE,
)  # or AER (default)
run.simulator  # primitives, Aer method, sampler seed, library versions
```

Instead of a simulator name, pass `estimator=` and/or `sampler=` (any Qiskit V2 primitive).
Passing both a name and a primitive raises `ValueError`. An injected sampler keeps its own seed.
