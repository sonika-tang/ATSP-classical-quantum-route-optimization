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
| `qubo_builder.py` (formerly `hamiltonian.py`, now retired) | Classical QUBO: route cost + λ × penalties, `calculate_qubo_energy` |
| `ising.py` | QUBO → Ising (`E0`, `h`, `J`) |
| `qiskit_operator.py` | Ising → `SparsePauliOp`; `build_cost_hamiltonian`, `identity_offset` |
| `circuit.py` | Scaled ansatz from a `CostHamiltonian` or `SparsePauliOp`, transpilation, β/γ parameter helpers, Sampler circuit (`measured_circuit`), labelled resource counts ([qaoa_circuit.md](qaoa_circuit.md)) |
| `optimizer.py` | COBYLA, termination reporting, layerwise INTERP initialization |
| `primitives.py` (new) | Simulator selection: `make_estimator`, `make_sampler`, provenance |
| `solver.py` | Sampling, decoding, metrics, `run_qaoa` |
| `penalty.py` | Penalty-weight analysis and its result schema |

## Renamed or moved, still working (deprecated)

| Old | New | Old form still works? |
|---|---|---|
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

## Retired (no longer importable)

These were removed when the research scope was narrowed to COBYLA, SPSA and Adam on the Aer and
Reference simulators. Importing a retired module raises `ModuleNotFoundError`, and a retired
optimizer name is rejected with `ValueError`.

| Retired | Use instead |
|---|---|
| `atsp.qaoa.hamiltonian` (compatibility shim) | `atsp.qaoa.qubo_builder` (`build_qubo`, `calculate_qubo_energy`, `TOY_PENALTY_WEIGHT`) |
| `atsp.qaoa.real_experiment` (penalty-weight experiment, `results/qaoa_real/`) | — the experiment is retired. `diagonal_energies` → `atsp.qaoa.qiskit_operator`; `format_route` → `atsp.core`; `exact_probabilities` → `atsp.experiments.optimizer_simulator_benchmark`; `basis_index(tour, n)` → `qiskit_operator.bits_to_basis_index(encoding.encode_tour(tour, n))` |
| `atsp.qaoa.optimizer_experiment` (five-optimizer comparison, `results/qaoa_optimizer_comparison/`) | `atsp.experiments.optimizer_simulator_benchmark` (`initial_point` moved there) |
| `NELDER_MEAD`, `POWELL`, `NelderMeadConfig`, `PowellConfig`, `run_nelder_mead`, `run_powell` | `COBYLA`, `SPSA` or `ADAM`; `make_optimizer_config("NELDER_MEAD")` now raises `Unknown optimizer` |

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

(The retired `real_experiment` already wrote the new names before the cleanup.)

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
- **API:** the optimizer is fixed to the benchmark-selected COBYLA configuration
  (`/api/capabilities` → `algorithms.qaoa.fixed_configuration`); any other optimizer or setting
  is rejected with a validation error. `maxiter`'s upper bound rose from 1,000 to 5,000.
- **`optimizer._random_initial_point`** is now public as `random_initial_point`; the old name
  remains an alias.
- **Result files:** the current benchmark (`results/QAOA_Benchmark/`) writes its own schema,
  `atsp.qaoa.optimizer_simulator_benchmark/1`. The earlier `qaoa_real/` and
  `qaoa_optimizer_comparison/` result folders were retired with their scripts.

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
