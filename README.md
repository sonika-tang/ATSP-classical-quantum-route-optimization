# ATSP: classical vs. quantum route optimization

Group project for the Quantum Computing course. We solve small instances of the
**Asymmetric Traveling Salesperson Problem (ATSP)**. Start at a fixed location, visit every
other location exactly once, and return to the start with the shortest total road distance, where
the distance A→B may differ from B→A (one-way streets).

We compare three approaches, all on a **simulator** (Qiskit Aer, no real quantum hardware):

| Approach        | Question it answers           | Output                        |
|-----------------|-------------------------------|-------------------------------|
| Brute force     | What is the shortest tour?    | Exact optimum (the reference) |
| QAOA            | What is the shortest tour?    | Best valid sampled tour       |
| Grover search   | Is there a tour with cost ≤ K? | Tour(s) meeting K             |

Instances: a 4-location toy matrix (`data/toy_matrix.csv`) and 5 real locations in Phnom Penh
(`data/phnom_penh_matrix.csv`). The 5-location problem has 24 valid tours and needs 16 qubits
(65,536 binary assignments). Brute Force gives the optimum 0 → 2 → 4 → 3 → 1 → 0 = 44.085 km.

## Key features

- **Brute Force** exact solver: the reference optimum for every comparison.
- **QAOA** on Qiskit:
  - QUBO with one-hot constraints → Ising → `SparsePauliOp` cost Hamiltonian;
  - a penalty weight derived from the matrix (`penalty.analyze_penalty`);
  - transpiled QAOA circuits, five classical optimizers (research code), and Aer or Reference
    simulators;
  - sampling, route decoding and metrics.
- **Grover** threshold search: encoding and diffuser on this branch; the oracle and solver are
  waiting for the merge of `feature/grover-oracle`. The API and web app report Grover as
  unavailable until then.
- **Web application:** pick five places on an OpenStreetMap map, build a directed road-distance
  matrix with OSRM, run Brute Force and QAOA on the same matrix snapshot, then compare them on
  an evaluation page with exports.
- **Reproducible experiments:** penalty study, optimizer comparison and a 36-run
  optimizer × simulator benchmark, each with frozen configurations and saved raw results.

## Technology stack

| Layer | Tools |
|---|---|
| Quantum / numerics | Python 3.11, Qiskit 2.6, Qiskit Aer 0.18, NumPy, SciPy, pandas |
| Backend API | FastAPI + Uvicorn (`python -m atsp.api`), pydantic validation |
| Frontend | React 18 + Vite 5, Leaflet / react-leaflet (OpenStreetMap tiles) |
| External data | OSRM (road distances), Nominatim (place search) |
| Quality | pytest, Vitest + Testing Library, Ruff, GitHub Actions (`.github/workflows/ci.yml`) |

Exact versions: `requirements.txt` (Python) and `frontend/package-lock.json` (frontend).

## Conventions (everyone follows these)

- Locations are indexed `0 .. n-1`. **City 0 is the fixed start** (and end).
- `d[i][j]` = distance **from** `i` **to** `j` (row = from, column = to). The diagonal is 0.
  `d[i][j]` may differ from `d[j][i]`, which is why the problem is *asymmetric*.
- A **tour** is a tuple of the `n-1` intermediate cities in visiting order.
  `(1, 2, 3)` means `0 → 1 → 2 → 3 → 0`. City 0 is never written in the tuple.
- The **cost** of a tour includes the edge out of city 0 and the return edge back to 0.
- **Data:** location `i` is row `i` of `data/locations.csv` and row/column `i` of every matrix.
  Distances are in km. File formats are in [`data/README.md`](data/README.md).

Example on the toy matrix:

```python
from atsp.core import TOY_MATRIX_PATH, load_matrix, tour_cost, all_tours, is_valid_tour

d = load_matrix(TOY_MATRIX_PATH)
tour_cost((1, 2, 3), d)  # 10.0 = d[0][1] + d[1][2] + d[2][3] + d[3][0] = 2 + 3 + 2 + 3
tour_cost((3, 2, 1), d)  # 13.0, the same cities backwards cost more (asymmetry)
len(all_tours(5))  # 24 = 4!
is_valid_tour((1, 1, 3), 4)  # False, city 1 twice and city 2 missing
```

The full cost table for the toy is in [`data/README.md`](data/README.md).

## Project structure

```
ATSP-classical-quantum-route-optimization/
├── README.md               this file (main entry point)
├── pyproject.toml          makes `atsp` installable (`pip install -e .`), pytest settings
├── requirements.txt        exact Python versions (Python 3.11)
├── requirements-dev.txt    Ruff (lint / format), pinned
├── .github/workflows/      ci.yml: Ruff + pytest on every push / pull request to main
├── data/
│   ├── README.md           file formats (the data contract)
│   ├── toy_matrix.csv      4-location toy problem (optimum (1,2,3), cost 10)
│   ├── locations.csv       name,lat,lon of the 5 locations (first row = start)
│   ├── phnom_penh_matrix.csv        real matrix in km (created by data_fetch.py)
│   └── phnom_penh_matrix.meta.json  source, date, units, locations used
├── src/atsp/
│   ├── core.py             SHARED: load_matrix, tour_cost, all_tours, is_valid_tour, paths
│   ├── data_fetch.py       fetch the Phnom Penh distance matrix (python -m atsp.data_fetch)
│   ├── bruteforce.py       exact solver
│   ├── qaoa/               QUBO, Ising, Qiskit operator, circuit, optimizers, gradients,
│   │                       primitives (simulators), solver, penalty analysis, experiments
│   ├── grover/             encoding.py, diffuser.py (oracle.py / solver.py: placeholders)
│   ├── eval/               metrics.py
│   ├── experiments/        optimizer_simulator_benchmark.py (36-run benchmark runner)
│   └── api/                FastAPI web backend (python -m atsp.api); qaoa_profile.py holds
│                           the fixed, benchmark-selected QAOA configuration
├── frontend/               React + Vite web app (see docs/web_app.md)
├── tests/                  pytest suite, one file per module (no network: OSRM is faked)
├── docs/                   design notes, milestones and experiment write-ups (table below)
├── results/                saved experiment outputs (table below); never overwritten
└── notebooks/              place for exploratory notebooks (currently empty)
```

## Setup

You need Python **3.11** and, for the web app, Node.js 18+. Pick one of the two Python options
below.

**Option A: conda** (if you have Anaconda/Miniconda)

```bash
git clone <repo-url> atsp-quantum
cd atsp-quantum
conda create -n atsp-quantum python=3.11
conda activate atsp-quantum
pip install -r requirements.txt
pip install -e .
```

Use a separate environment rather than `base`. Qiskit needs specific numpy/scipy versions that can clash
with other courses' packages.

**Option B: venv**

```bash
git clone <repo-url> atsp-quantum
cd atsp-quantum
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

`pip install -e .` installs the `atsp` package in *editable* mode. After that, `from atsp.core import ...`
works from anywhere (notebooks, scripts, tests), and your code changes take effect without reinstalling.

**Frontend dependencies:** `cd frontend && npm install` (uses the exact versions in
`package-lock.json`).

Notebooks: activate the environment, then run `jupyter lab` (or open the notebook in VS Code and pick the
`atsp-quantum` interpreter).

**API key: none needed.** The real Phnom Penh matrix comes from the public
[OSRM](https://project-osrm.org/) demo server (`router.project-osrm.org`, profile `driving`), which routes
on [OpenStreetMap](https://www.openstreetmap.org/) data. Map data © OpenStreetMap contributors.
To (re)create `data/phnom_penh_matrix.csv` and its `.meta.json` after editing `data/locations.csv`:

```bash
python -m atsp.data_fetch
```

It makes a single request and never retries. The demo server is shared and rate-limited, so run it only
when the locations change, and commit the resulting files so nobody else has to fetch them.

## Running the web application

```bash
python -m atsp.api                         # terminal 1: FastAPI backend on http://127.0.0.1:8000
cd frontend && npm run dev                 # terminal 2: open http://localhost:5173
```

The Vite dev server forwards `/api` to the backend (`frontend/.env.example` lists the optional
settings). Pick five real locations, generate the directed OSRM distance matrix, run Brute Force
and QAOA on the same matrix, and compare them on the Evaluation page (CSV / JSON / Markdown
exports). Endpoints, environment variables, OpenStreetMap usage rules and limitations are in
[`docs/web_app.md`](docs/web_app.md). For a production bundle, run `cd frontend && npm run build`
(output in `frontend/dist/`).

### QAOA configuration used by the web app

The web app does **not** let users choose the QAOA optimizer or simulator. Every QAOA request
uses the configuration selected by the optimizer × simulator benchmark:

| Setting | Value |
|---|---|
| Classical optimizer | **COBYLA** (scipy default settings) |
| Simulator | **Aer** (`qiskit_aer` EstimatorV2 / SamplerV2, statevector method, exact) |
| Initialization | Random |
| User settings | depth p (default 1), shots, evaluation budget, restarts, seed, penalty λ |

The settings panel shows these values read-only, from `GET /api/capabilities`. Requests that try
to override them get HTTP 422. The constants are in `src/atsp/api/qaoa_profile.py`, and a test
checks that they match the benchmark's `selected_configuration.json`.

## Running the tests

From the project folder, with the environment activated:

```bash
python -m pytest -q          # all Python tests
pytest tests/test_core.py -k tour_cost   # only tests whose name contains "tour_cost"
ruff check .                 # lint (pip install -r requirements-dev.txt)
ruff format --check .        # formatting
cd frontend && npm test      # frontend tests (Vitest)
cd frontend && npm run build # frontend production build
```

`tests/test_core.py` also checks that every module imports. A module that does not import breaks the build
for everyone. `tests/test_data_files.py` checks the data files against `data/README.md`. CI runs Ruff
and pytest (`.github/workflows/ci.yml`).

## Experiments and results

All outputs are kept in `results/` and are never overwritten. Each command refuses to write
over an existing result.

| Folder / file | Produced by | Contents |
|---|---|---|
| `results/brute_force_toy.csv`, `brute_force_real.csv` | `bruteforce.save_results_csv` | every tour ranked by distance |
| `results/circuits/` | `python -m atsp.qaoa.draw_circuits` | toy QAOA circuit diagrams (needs `pylatexenc`) |
| **`results/qaoa_benchmark_v2/`** (open `analysis/REPORT.md` of a completed benchmark) | `python -m atsp.experiments.optimizer_simulator_benchmark_v2` | **Benchmark v2**: one instance (I1, Phnom Penh); 3 optimizers × 2 simulators × p = 1, 2 × 10 seeds = 120 runs; 1,000 circuit executions; exact-distribution metrics at the best candidate |
| `results/archive/old_benchmark_v1/` (open `REPORT.md`) | `python -m atsp.experiments.optimizer_simulator_benchmark` | archived 36-run v1 benchmark that selected the web app's current configuration |

`results/README.md` explains every folder. Benchmark v2 is run by hand, stage by stage; the
commands, the expected outputs and the analysis are described in
[`docs/qaoa_benchmark_v2.md`](docs/qaoa_benchmark_v2.md). In short:

```powershell
python -m atsp.experiments.optimizer_simulator_benchmark_v2 instances status
python -m atsp.experiments.optimizer_simulator_benchmark_v2 create
python -m atsp.experiments.optimizer_simulator_benchmark_v2 run latest --stage A
python -m atsp.experiments.optimizer_simulator_benchmark_v2 checkpoint-check latest
python -m atsp.experiments.optimizer_simulator_benchmark_v2 run latest --stage B   # then D
python -m atsp.experiments.optimizer_simulator_benchmark_v2 analyze latest
```

The pilot has already been run; its folder is kept for reference only and is never used for
selection. Results apply to the I1 instance only.

The v1 benchmark is archived unchanged (`REPORT.md`, `charts/`, `supporting_data/`); v2 never
reads or extends it. Do not run the v1 `--resume` or `--analyze` on the archive folder (both
write into it).

QAOA research code supports the three optimizers compared in the benchmark (COBYLA, SPSA, Adam)
on both simulators, e.g. `run_qaoa(..., optimizer=SpsaConfig(), simulator="aer" | "reference")`.

## Documentation

| Document | Topic |
|---|---|
| [`data/README.md`](data/README.md) | data file formats and the toy cost table |
| [`docs/web_app.md`](docs/web_app.md) | web app: endpoints, environment variables, OSM rules, frontend structure |
| [`docs/qaoa_optimizers.md`](docs/qaoa_optimizers.md) | the three classical optimizers, Adam's gradient, budgets, the optimizer × simulator benchmark |
| [`docs/qaoa_benchmark_v2.md`](docs/qaoa_benchmark_v2.md) | benchmark v2: protocol, selection rule, manual execution of every stage, analysis and graphs |
| [`docs/qaoa_real_implementation_and_experiments.md`](docs/qaoa_real_implementation_and_experiments.md) | real 5-location QAOA implementation (the original penalty experiment is retired) |
| [`docs/qaoa_cleanup_and_backend_maintenance.md`](docs/qaoa_cleanup_and_backend_maintenance.md) | simulators, reproducibility, result schema |
| [`docs/qaoa_api_migration.md`](docs/qaoa_api_migration.md) | renamed / moved QAOA functions (deprecation aliases) |
| [`docs/qaoa_qubo_to_ising.md`](docs/qaoa_qubo_to_ising.md) | QUBO → Ising → `SparsePauliOp` reference: coefficients, energy offset, qubit / bitstring order |
| [`docs/qaoa_circuit.md`](docs/qaoa_circuit.md) | QAOA circuit: initial state, cost and mixer layers, scaling, parameter order, Estimator vs Sampler circuits, resource counts |
| `docs/qaoa_toy_*_milestone.md`, [`docs/qaoa_real_hamiltonian_milestone.md`](docs/qaoa_real_hamiltonian_milestone.md) | step-by-step derivations: QUBO → Ising → Qiskit Hamiltonian |
| [`docs/project_cleanup_report.md`](docs/project_cleanup_report.md) | repository audit and cleanup (December 2026) |

## Known limitations

- **Simulator only.** Noise-free statevector simulation, no quantum hardware. No quantum
  advantage is claimed: Brute Force solves the 24-tour instance exactly and instantly.
- **Problem size.** The web app supports exactly five locations (16 qubits). Six locations
  would need 25 qubits.
- **QAOA quality.** Only about 1–3 % of QAOA's samples are valid tours at p ≤ 2. The
  web app reports the best valid sampled tour, which is not guaranteed to be optimal.
- **Benchmark evidence.** The COBYLA + Aer selection rests on 36 runs (3 seeds, one
  instance, untuned optimizer settings). That is an initial benchmark, not statistical proof.
- **Grover** is unavailable until `feature/grover-oracle` is merged.
- **Web app storage** is in memory: runs and matrices disappear when the API restarts.
- **Public services** (OSRM, Nominatim, OSM tiles) are rate-limited demo servers. Self-host
  them for heavier use.
