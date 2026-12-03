# Project cleanup report

> **Update (same day):** the benchmark referred to below as
> `results/qaoa_optimizer_simulator_benchmark/benchmark_20261202_134734/` has since been moved,
> byte for byte, to **`results/QAOA_Benchmark/`** (`REPORT.md`, `charts/`, `supporting_data/`);
> see `results/README.md`. Paths below describe the repository as it was during this cleanup.
>
> **Update (2026-12-03):** the scope was later narrowed to COBYLA, SPSA and Adam on the Aer and
> Reference simulators. `hamiltonian.py`, `real_experiment.py`, `optimizer_experiment.py`, the
> Nelder–Mead and Powell optimizers, and `results/qaoa_real/` and
> `results/qaoa_optimizer_comparison/` were retired. Where this report lists them as retained, that
> describes the repository on 2026-12-02. See
> [`qaoa_api_migration.md`](qaoa_api_migration.md#retired-no-longer-importable).

Date: 2026-12-02 · Branch: `feature/qaoa-cleanup-fixes-frontend` (HEAD `3606ef0`) · Nothing was
committed, pushed, reset, stashed or discarded.

This was a maintenance pass: audit the repository, remove only what can be regenerated, fix
documentation and ignore rules, and verify that the application, benchmark and history still
work. No feature was added and no package was moved.

> **Important finding: `presentations/` is missing.**
>
> At the start of the previous task (same day) the working tree contained an untracked
> `presentations/` folder with `generate_bruteforce_slides.py`, the Brute Force presentation
> generator. When this audit started, the folder no longer existed. The repository root was
> modified at 15:09, and the folder is not anywhere under `d:/Y4`.
>
> This cleanup did **not** remove it, and the previous task did not either (it only read the
> file's lint output). Because it was never committed, git cannot restore it. Check the
> Recycle Bin or wherever it may have been moved. Its lint findings were the only reason
> `ruff check .` failed before, so `ruff check .` now passes repo-wide only because the file
> is gone. If it is restored, either fix its 10 Ruff findings or add `presentations/` to Ruff's
> `extend-exclude`.

## 1. Repository structure before cleanup

```
.claude/                       untracked, personal Claude Code settings (settings.json, settings.local.json)
.github/workflows/ci.yml       Ruff + pytest
.gitignore
.pytest_cache/ .ruff_cache/    tool caches (ignored)
.venv/                         virtual environment (ignored)
README.md  pyproject.toml  requirements.txt  requirements-dev.txt
data/                          README.md, locations.csv, phnom_penh_matrix.csv (+ .meta.json), toy_matrix.csv
docs/                          9 documents (QAOA milestones, optimizers, maintenance, migration, web app)
frontend/                      React + Vite app (src/, index.html, vite.config.js, package*.json, .env.example)
  dist/  node_modules/         build output and dependencies (ignored)
notebooks/                     empty (.gitkeep)
results/                       brute_force_{toy,real}.csv, circuits/, qaoa_real/,
                               qaoa_optimizer_comparison/, qaoa_optimizer_simulator_benchmark/
src/atsp/                      core, data_fetch, bruteforce, qaoa/, grover/, eval/, experiments/, api/
  __pycache__/ (x6)            bytecode (ignored)
src/atsp_quantum.egg-info/     editable-install metadata (ignored)
tests/                         31 test modules (+ __pycache__/, ignored)
```

## 2. Proposed and final structure

**Proposal: keep the current layout.** It already separates source (`src/atsp/` in the
src-layout that `pyproject.toml` packages), frontend, tests, data, results, docs and CI.
Moving things would only add risk:

- **Results paths are code.** `src/atsp/api/qaoa_profile.py` (`BENCHMARK`), the benchmark
  runner (`OUTPUT_ROOT`), `atsp.core.RESULTS_DIR` and tests (`test_fixed_profile_matches_the_benchmark_selection`)
  name `results/...` paths.
- **Docs link to each other** by relative path.
- **`docs/` subfolders** (e.g. `docs/milestones/`) would break those links for little gain with
  nine files. The README now has a documentation index instead.

The final structure is therefore the same as section 1, minus the caches (section 3), plus this
report. The README's "Project structure" section now matches the real tree: it adds
`experiments/`, `api/qaoa_profile.py`, `.github/`, `requirements-dev.txt` and `docs/`, and
lists every results folder.

## 3. Files removed

All removed items are **git-ignored, regenerable caches or build output** (Category B). The
git status entry count was unchanged by the removal (28 entries before and after).

| Removed | Why it was safe |
|---|---|
| `src/atsp/__pycache__/`, `src/atsp/{api,eval,experiments,grover,qaoa}/__pycache__/`, `tests/__pycache__/` | Python bytecode, recreated on import |
| `.pytest_cache/` | pytest cache |
| `.ruff_cache/` | Ruff cache |
| `frontend/dist/` | Vite build output (re-created by `npm run build` during verification) |

No API server was holding these: a leftover test server from the previous task (port 8765)
was stopped first. **Kept on purpose:** `src/atsp_quantum.egg-info/` (ignored; metadata of the
`pip install -e .` installation, which `importlib.metadata` reads), `.venv/`,
`frontend/node_modules/`.

## 4. Files moved

None (see section 2).

## 5. Files modified in this cleanup

| File | Change |
|---|---|
| `.gitignore` | Rewritten with comments; additions in section 10 |
| `README.md` | Restructured as the main entry point (section 9) |
| `docs/qaoa_optimizers.md` | §5 "REST API" paragraph described selectable optimizers; now says the web app's optimizer and simulator are fixed. New §7 describes the optimizer × simulator benchmark; "Known limitations" became §8. The uncommitted SPSA notes already in this file were kept unchanged. |
| `docs/web_app.md` | Frontend tree updated to the real files (`App.jsx`, `PlannerPage`, `download.js`, `optimizerOptions.js`, `styles/`, `test/`). Broken reference to `docs/reference/ATSP Route Optimization.html` (never in the repo or its history) replaced by a note. |
| `docs/qaoa_cleanup_and_backend_maintenance.md` | One note: "no frontend was built" is historical; points to `web_app.md` and the fixed configuration |
| `frontend/src/styles/app.css` | Comment only: the same broken design-file path |
| `tests/test_grover.py`, `tests/test_metrics.py` | `from src.atsp...` → `from atsp...`. The old form imported the package a second time under the name `src.atsp` and only worked when run from the repository root. Test logic unchanged. |
| `docs/project_cleanup_report.md` | New (this file) |

The other modified or untracked files in `git status` come from the earlier optimizer ×
simulator benchmark task, or were already uncommitted before it (section 12).

## 6. Files intentionally retained

| File / folder | Category | Reason |
|---|---|---|
| `data/*` | D | source datasets and their data contract |
| `results/qaoa_real/`, `results/qaoa_optimizer_comparison/`, `results/brute_force_*.csv`, `results/circuits/` | D | historical results, referenced by docs |
| `results/qaoa_optimizer_simulator_benchmark/benchmark_20261202_134734/` (85 files, 2.9 MB) | D | 36 run records, 36 raw-count files and the frozen configuration; `qaoa_profile.py` and a test depend on it |
| `src/atsp/qaoa/hamiltonian.py` | C → keep | deprecated re-export of `qubo_builder`; used by `tests/test_qaoa_api_compat.py` and documented in `qaoa_api_migration.md` |
| deprecated aliases in `src/atsp/qaoa/solver.py` (`_MOVED`) | C → keep | same migration contract |
| `src/atsp/grover/oracle.py`, `grover/solver.py` (docstring-only) | C → keep | placeholders that `api/algorithms.py` probes to report Grover as unavailable; they will be filled by `feature/grover-oracle` |
| `src/atsp/qaoa/draw_circuits.py` | C → keep | imported by nothing, but a documented entry point (`python -m atsp.qaoa.draw_circuits`) that produced the tracked `results/circuits/*.png` |
| `src/atsp/qaoa/optimizer_experiment.py`, `real_experiment.py` | A | produced the historical results; the benchmark imports helpers from them |
| `notebooks/` (empty) | C → keep | the README describes it; see section 12 |
| benchmark `matrix_snapshot.csv` | A | byte-identical to `data/phnom_penh_matrix.csv` on purpose: the frozen input of the benchmark |
| all 9 docs | A | each covers a distinct milestone or topic (section 7) |
| `.claude/` | personal | now ignored (section 10); not deleted |

## 7. Duplicate files identified

Content hashes of every file outside `.venv/`, `node_modules/`, `.git/` and caches:

- **One identical pair:** `data/phnom_penh_matrix.csv` and the benchmark's
  `matrix_snapshot.csv`. This is intentional (reproducibility snapshot) and kept.
- **Documentation:** no duplicated documents. The nine docs overlap in topic (QAOA) but not
  in content: toy QUBO → toy Ising → toy Qiskit Hamiltonian → real Hamiltonian milestones,
  then implementation/experiments, maintenance, migration, optimizers and web app. They were
  not merged.

## 8. Dependencies

Checked against every import in `src/` and `tests/` and against `package.json` usage. No
versions were changed and no dependency was removed.

| Dependency | Status |
|---|---|
| numpy, scipy, pandas, qiskit, qiskit-aer, requests, fastapi, uvicorn, httpx, pytest | used |
| matplotlib | used only by `qaoa/draw_circuits.py`; keep |
| **jupyter** | **no code uses it**, and `notebooks/` is empty. Kept because the README's notebook workflow relies on it. Candidate for removal if the team drops notebooks (it is the heaviest dependency). |
| pylatexenc | **missing**: `draw_circuits.py` needs it for PNG export (documented in its docstring) but it is not in `requirements.txt` |
| psutil | optional in the benchmark runner (lock-file liveness, memory info); not pinned, falls back safely |
| pyproject `[project.optional-dependencies] dev` (pytest, jupyter, httpx) | duplicates names that are also pinned in `requirements.txt`; this is intentional per the comment in `pyproject.toml` (names there, pins in requirements) |
| frontend: react, react-dom, leaflet, react-leaflet, vite, @vitejs/plugin-react, vitest, jsdom, @testing-library/react | used |
| @testing-library/dom | not imported directly, but a required peer dependency of `@testing-library/react` 16; keep |

## 9. Documentation improvements

- **README** is now the entry point with every requested section:
  - overview, key features and technology stack;
  - an accurate project structure;
  - installation (Python and frontend), backend and frontend startup, test commands;
  - a results table (which command produced each folder) and the benchmark location;
  - the **current fixed QAOA configuration** (COBYLA + Aer + random);
  - a documentation index and known limitations.

  It no longer says the web app has an optimizer menu. The conventions, example and setup
  instructions were kept.
- **No document still says users can select an optimizer or simulator.** The research-code
  descriptions (`run_qaoa(..., optimizer=..., simulator=...)`) remain accurate and are kept.
- **Links:** no broken relative links remain in `README.md`, `docs/` or `data/README.md`
  (checked), and every backticked repository path exists.

## 10. Updated `.gitignore`

Added:
- `.ruff_cache/` (previously ignored only by Ruff's own inner `.gitignore`);
- `.mypy_cache/`, `.coverage.*`, `coverage.xml`;
- `*.pem`, `*.key`, `credentials*.json`;
- `frontend/.vite/`, `npm-debug.log*`;
- the benchmark runner's scratch files `results/**/benchmark.lock` and `results/**/.*.tmp`
  (only present during or after an interrupted run);
- `.claude/` (personal permissions with machine paths);
- `Thumbs.db`;
- a header explaining what must not be ignored.

Verified with `git check-ignore`:
- **Not ignored:** `data/phnom_penh_matrix.csv`, `frontend/package-lock.json`,
  `frontend/.env.example`, all historical result files, and all 85 benchmark files, including
  `runs/` and `raw_counts/`.
- **Ignored:** `.claude/settings.json`, `frontend/.env.local`, a benchmark lock file and an
  atomic-write temp file.

## 11. Regression test results

| Check | Result |
|---|---|
| `python -m pytest -q` | **634 passed** (1 third-party DeprecationWarning from Starlette) |
| `ruff check .` | All checks passed |
| `ruff format --check .` | 85 files already formatted |
| `cd frontend && npm test` | **50 passed** (8 files) |
| `cd frontend && npm run build` | built in 1.2 s |
| `python -m atsp.api` | starts (Uvicorn on 127.0.0.1:8000) |
| React ↔ FastAPI (Vite dev server, port 5199, `/api` proxy) | `/api/health` ok; capabilities report COBYLA / aer / random with no `optimizers` / `simulators` lists; Grover `available: false` (unchanged); an SPSA override → 422; a valid Brute Force + QAOA request passes validation and reaches the matrix lookup (404 for a fake id). External OSRM was not called. |
| Benchmark config | `verify_configuration` reproduces fingerprint `996fbd55a45b…` from current code and data |
| Benchmark records | 36/36 records pass checksum and raw-count hash validation |
| `--resume` | `completed_before: 36, completed_now: 0`: nothing re-run |
| Result files unchanged | SHA-256 of all 107 files in `results/` and `data/` identical before and after the tests and resume |
| UI behaviour | `QaoaSettings.test.jsx`: no optimizer, simulator or initialization control; read-only values come from the backend. Exports: `exports.test.js` (9 tests). Brute Force / QAOA workflow: `AppState.test.jsx` (fake API) and `tests/test_api.py` (faked OSRM). |

No test was removed, skipped or weakened in this cleanup.

## 12. Remaining recommendations

1. **Restore `presentations/`** (see the top of this report), then decide whether its 10 Ruff
   findings should be fixed or the folder excluded from Ruff.
2. **Commit the uncommitted work in coherent groups**, after your review:
   - the benchmark runner, profile and tests: `src/atsp/experiments/`,
     `src/atsp/api/qaoa_profile.py`, `tests/test_optimizer_simulator_benchmark.py`, the API and
     frontend changes;
   - the benchmark evidence: `results/qaoa_optimizer_simulator_benchmark/`;
   - the optimizer-comparison set, all three files together:
     `results/qaoa_optimizer_comparison/{runs.csv,results.json,summary.md}`. The working
     `runs.csv` has the 36 rows that match `results.json`; the committed version is an older
     14-row run;
   - the earlier untracked tests: `tests/test_api.py`, `test_qaoa_gradients.py`,
     `test_qaoa_optimizer_experiment.py`, `test_qaoa_optimizers.py`;
   - the docs and `.gitignore`.
3. **Add a frontend job to CI** (`npm ci && npm test && npm run build`). Today CI checks only
   Python, so a broken frontend would pass CI.
4. **Declare `pylatexenc`** (e.g. in a `docs`/`plots` extra) or document it in the README, so
   `draw_circuits` works from a fresh install.
5. **Decide on notebooks.** Either add the analysis notebooks or drop `notebooks/` and the
   `jupyter` pin together.
6. **Schedule removal of the deprecation layer** (`qaoa/hamiltonian.py`, `solver._MOVED`,
   `PenaltyAnalysis` legacy names) for a later release, following `qaoa_api_migration.md`.
   Not removed now because tests and docs still use them.
7. **Add a project-level `[tool.ruff]` section** (target version, excludes) so local and CI runs
   do not depend on Ruff's defaults.

## Git state after cleanup

`git status --short`:

```
 M .gitignore
 M README.md
 M docs/qaoa_cleanup_and_backend_maintenance.md
 M docs/qaoa_optimizers.md
 M docs/web_app.md
 M frontend/src/components/planner/QaoaSettings.jsx
 M frontend/src/components/planner/QaoaSettings.test.jsx
 M frontend/src/components/planner/RunPanel.jsx
 M frontend/src/lib/optimizerOptions.js
 M frontend/src/lib/optimizerOptions.test.js
 M frontend/src/state/AppState.jsx
 M frontend/src/state/AppState.test.jsx
 M frontend/src/state/appReducer.js
 M frontend/src/state/selectors.js
 M frontend/src/styles/app.css
 M frontend/src/test/qaoaCapabilities.json
 M results/qaoa_optimizer_comparison/runs.csv
 M src/atsp/api/algorithms.py
 M src/atsp/api/app.py
 M src/atsp/api/schemas.py
 M tests/test_core.py
 M tests/test_grover.py
 M tests/test_metrics.py
?? docs/project_cleanup_report.md
?? results/qaoa_optimizer_comparison/results.json
?? results/qaoa_optimizer_comparison/summary.md
?? results/qaoa_optimizer_simulator_benchmark/
?? src/atsp/api/qaoa_profile.py
?? src/atsp/experiments/
?? tests/test_api.py
?? tests/test_optimizer_simulator_benchmark.py
?? tests/test_qaoa_gradients.py
?? tests/test_qaoa_optimizer_experiment.py
?? tests/test_qaoa_optimizers.py
```

`git diff --stat` (tracked files; includes the earlier benchmark task's changes):

```
 .gitignore                                         |  22 ++
 README.md                                          | 202 ++++++++++-----
 docs/qaoa_cleanup_and_backend_maintenance.md       |   2 +
 docs/qaoa_optimizers.md                            |  70 ++++-
 docs/web_app.md                                    |  48 ++--
 frontend/src/components/planner/QaoaSettings.jsx   | 143 +++--------
 .../src/components/planner/QaoaSettings.test.jsx   |  65 +++--
 frontend/src/components/planner/RunPanel.jsx       |  12 +-
 frontend/src/lib/optimizerOptions.js               |  64 +----
 frontend/src/lib/optimizerOptions.test.js          |  58 +----
 frontend/src/state/AppState.jsx                    |   2 +-
 frontend/src/state/AppState.test.jsx               |  37 ++-
 frontend/src/state/appReducer.js                   |  20 +-
 frontend/src/state/selectors.js                    |  18 +-
 frontend/src/styles/app.css                        |   2 +-
 frontend/src/test/qaoaCapabilities.json            | 282 ++-------------------
 results/qaoa_optimizer_comparison/runs.csv         |  50 +++-
 src/atsp/api/algorithms.py                         |  16 +-
 src/atsp/api/app.py                                |  62 +----
 src/atsp/api/schemas.py                            | 150 ++++-------
 tests/test_core.py                                 |   2 +
 tests/test_grover.py                               |   4 +-
 tests/test_metrics.py                              |   2 +-
 23 files changed, 474 insertions(+), 859 deletions(-)
```

**Untracked files** (all project work that should be reviewed and committed):

```
docs/project_cleanup_report.md
results/qaoa_optimizer_comparison/results.json
results/qaoa_optimizer_comparison/summary.md
results/qaoa_optimizer_simulator_benchmark/benchmark_20261202_134734/  (13 top-level files,
    runs/ 36 files, raw_counts/ 36 files)
src/atsp/api/qaoa_profile.py
src/atsp/experiments/__init__.py
src/atsp/experiments/optimizer_simulator_benchmark.py
tests/test_api.py
tests/test_optimizer_simulator_benchmark.py
tests/test_qaoa_gradients.py
tests/test_qaoa_optimizer_experiment.py
tests/test_qaoa_optimizers.py
```

**Untracked files that should stay uncommitted:** only `.claude/settings.json` and
`.claude/settings.local.json` (personal permissions). Both are now git-ignored, so they no longer
appear in `git status`.
