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

Instances: a 4-location toy matrix (`data/toy_matrix.csv`) and 5 real locations in Phnom Penh.

### Project status

| Part | Status |
|---|---|
| Brute force (`atsp.bruteforce`) | Implemented; the exact reference. Available in the web app |
| Grover search (`atsp.grover`) | Implemented with the real threshold oracle. Available in the web app (see [Grover in the web app](#grover-in-the-web-app)) |
| QAOA (`atsp.qaoa`) | Research implementation and controlled benchmarks complete (v1 archived in `results/archive/old_benchmark_v1/`, v2 in `results/qaoa_benchmark_v2/`, see [`docs/qaoa_benchmark_v2.md`](docs/qaoa_benchmark_v2.md)). Available in the web app with the benchmark-v2 **deployment** profile (Adam, see [QAOA in the web app](#qaoa-in-the-web-app)); the research selection found no eligible optimizer |
| Web app (`src/atsp/api` + `frontend/`) | FastAPI backend and React frontend: pick 5 places on a map, build an OSRM road-distance matrix, run and compare algorithms, export results ([`docs/web_app.md`](docs/web_app.md)) |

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

## Folder structure

```
atsp-quantum/
├── README.md
├── requirements.txt        exact package versions (Python 3.11)
├── pyproject.toml          makes `atsp` installable with `pip install -e .`
├── data/
│   ├── README.md           file formats (the data contract)
│   ├── toy_matrix.csv      4-location toy problem (optimum (1,2,3), cost 10)
│   ├── locations.csv       name,lat,lon of the 5 locations (first row = start)
│   ├── phnom_penh_matrix.csv        real matrix in km (created by data_fetch.py)
│   └── phnom_penh_matrix.meta.json  source, date, units, locations used (created by data_fetch.py)
├── src/atsp/
│   ├── core.py             SHARED: load_matrix, tour_cost, all_tours, is_valid_tour
│   ├── data_fetch.py       fetch the Phnom Penh distance matrix
│   ├── bruteforce.py       exact solver
│   ├── qaoa/               QUBO/Ising encoding, penalty, circuit, optimizers, simulators, solver.py
│   ├── grover/             encoding.py, oracle.py (the real oracle), start_state.py, diffuser.py,
│   │                       solver.py (run on the real data), draw.py (print the circuit)
│   ├── eval/               metrics.py, compare.py (brute force vs Grover),
│   │                       experiments.py (Grover design: simulators, shots, qubits, ...)
│   ├── experiments/        QAOA optimizer x simulator benchmarks (v1, v2) and their analysis
│   └── api/                FastAPI backend of the web app (adapters call the solvers above)
├── frontend/               React + Vite web app (see docs/web_app.md)
├── docs/                   web_app.md, QAOA milestones and benchmark protocol
├── notebooks/              experiments and plots
├── results/                outputs to present: tables (CSV), charts (PNG), circuits/, grover_experiments/,
│                           qaoa_benchmark_v2/, archive/ (QAOA benchmark v1)
└── tests/                  test files per module (selected ones below)
    ├── test_core.py
    ├── test_data_files.py  format checks for everything in data/
    ├── test_data_fetch.py
    ├── test_bruteforce.py
    ├── test_qaoa.py
    ├── test_grover.py
    ├── test_oracle.py      the real oracle must mark exactly the brute-force tours
    ├── test_metrics.py
    ├── test_compare.py
    └── test_experiments.py
```

## Setup

You need Python **3.11**. Pick one of the two options below.

**Option A: conda** (if you have Anaconda/Miniconda)

```bash
git clone <repo-url> atsp-quantum
cd atsp-quantum
conda create -n atsp-quantum python=3.11
conda activate atsp-quantum
pip install -r requirements.txt
pip install -r requirements-dev.txt   # tests, lint and benchmark extras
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
pip install -r requirements-dev.txt   # tests, lint and benchmark extras
pip install -e .
```

`pip install -e .` installs the `atsp` package in *editable* mode. After that, `from atsp.core import ...`
works from anywhere (notebooks, scripts, tests), and your code changes take effect without reinstalling.

Notebooks: activate the environment, `pip install jupyter` (it is not part of the runtime
requirements), then run `jupyter lab` (or open the notebook in VS Code and pick the `atsp-quantum`
interpreter).

**API key: none needed.** The real Phnom Penh matrix comes from the public
[OSRM](https://project-osrm.org/) demo server (`router.project-osrm.org`, profile `driving`), which routes
on [OpenStreetMap](https://www.openstreetmap.org/) data. Map data © OpenStreetMap contributors.
To (re)create `data/phnom_penh_matrix.csv` and its `.meta.json` after editing `data/locations.csv`:

```bash
python -m atsp.data_fetch
```

It makes a single request and never retries. The demo server is shared and rate-limited, so run it only
when the locations change, and commit the resulting files so nobody else has to fetch them.

## Running the experiments

```bash
python -m atsp.bruteforce        # all 24 real routes
python -m atsp.grover.solver     # Grover with the real oracle, K = shortest tour; prints the result (~15 s)
python -m atsp.grover.solver 4   # the same with K = 4th shortest tour: 4 good tours
python -m atsp.grover.draw       # print the real oracle and Grover circuit (images need pylatexenc)
python -m atsp.eval.compare      # brute force vs Grover: brute_force_vs_grover.csv and looks.png (~1.5 min)
python -m atsp.eval.experiments  # Grover design: 5 charts in results/grover_experiments/ (~10 min)
python -m atsp.eval.experiments shots   # only one of them
```

## Grover: the real oracle

`grover/oracle.py` gets only the distance matrix and K (taken from brute force) and marks every valid
tour with cost ≤ K. On the real data (1 m exact, 25 qubits) it marks exactly the brute-force tours out
of all 256 bitstrings; `tests/test_oracle.py` checks this.

One **look** = working out the cost of one tour. An oracle call works it out and undoes it (2 looks);
checking the measured tour is 1 more. Real data, K = 44.085 km (1 good tour of 24):

| Method                              | Oracle calls | Looks (average) | Chance of the shortest tour |
|-------------------------------------|--------------|-----------------|-----------------------------|
| Brute force, all tours              | -            | 24              | 100%                        |
| Brute force, stops at K             | -            | 12.5            | 100%                        |
| Grover, all 256 bitstrings          | 12           | 25              | 100%                        |
| **Grover, 24 valid tours**          | **3**        | **7.1**         | **98.3% per run** (exact; 98.1% of 4096 shots) |

The graph `results/looks.png` (right side) is computed for N = (n-1)! tours and one good tour:
brute force needs N looks; Grover needs (2r + 1) / p with r = floor(π / 4θ), p = sin²((2r + 1)θ) and
sin θ = 1/√N [1], [2]. The dots are simulated with the real circuit (n = 4 and 5, real distances) and
lie on the line. From n = 6 the circuit needs about 33 qubits, too many to simulate on a laptop, so
there the line is the formula only.

What Grover does **not** win at n = 5: time (a simulator is far slower than brute force) and gates
(10,294 CX against 120 additions). The gain is in looks, and it grows with n.

## QAOA: research and benchmarks

`atsp.qaoa` encodes the 5-location ATSP as a 16-qubit QUBO/Ising problem with a penalty for invalid
tours, builds the QAOA circuit and optimizes it with COBYLA, SPSA or Adam on Aer or the Qiskit
reference simulator. The optimizer × simulator choice was studied in two controlled benchmarks:
v1 (archived in `results/archive/old_benchmark_v1/`) and v2 (`results/qaoa_benchmark_v2/`,
protocol and commands in [`docs/qaoa_benchmark_v2.md`](docs/qaoa_benchmark_v2.md)). The milestones
are documented in `docs/qaoa_*.md`.

### QAOA in the web app

Benchmark v2 led to two separate decisions, and both stand:

- **Research selection** (`analysis/selection.json`, pre-registered 1,024-shot rule:
  P₁₀₂₄(any valid tour) ≥ 0.99 in 90 % of runs): **no eligible optimizer**.
- **Deployment selection** (`results/qaoa_benchmark_v2/benchmark_20261203_221222/analysis/deployment_selection.json`):
  uses 4,096 shots, like Grover, and decides at the optimizer's returned point, where the app
  samples. The rule is P₄₀₉₆(any valid) ≥ 0.99 in at least 9 of 10 seeds. Adam (10/10) and COBYLA
  (9/10) are eligible; SPSA (5/10) is not. **Adam is selected**: it leads on the mean (0.660 vs
  0.600) and worst-seed (0.250 vs 0.029) probability that 4,096 shots contain the optimal route.

The app therefore runs this fixed profile (`src/atsp/api/qaoa_profile.py`):

| Setting | Value |
|---|---|
| Optimizer | Adam (learning rate 0.05, β1 0.9, β2 0.999, ε 1e-8, tol 1e-6), internal step limit 100,000 |
| Gradient | central finite differences, h = 1e-4 |
| Simulator | Aer, statevector; optimization uses exact expectation values (precision 0) |
| Start | random, seeded; 1 restart |
| Defaults (editable) | p = 2, **4,096 shots** (final measurement only), **1,000 circuit executions per restart** (the API field `maxiter`; not Adam's step limit) |

**Limitations:**
- One problem instance (I1), ten seeds, noise-free simulation.
- The 4,096-shot probabilities are calculated from the benchmark's exact probabilities, not
  measured in a separate 4,096-shot experiment.
- The deployment rule was chosen after the benchmark data existed.
- **COBYLA is considerably faster** (median 21 s vs 59 s) **and has the better median** (0.692 vs
  0.622); the Adam profile prioritizes mean and worst-seed results.
- A QAOA request takes roughly a minute with the defaults (benchmark machine; not guaranteed).
- Adam is not shown to be better in general, and the app has not been validated on arbitrary
  instances.

## Web application

A FastAPI backend (`src/atsp/api`) wraps the solvers, and a React frontend (`frontend/`) provides the
map, the trip planner and the evaluation page. Full reference, including the REST API, request and
response examples and result fields: [`docs/web_app.md`](docs/web_app.md).

```
React 18 + Vite + Leaflet (frontend/)  --/api-->  FastAPI + uvicorn (src/atsp/api)  --> atsp.bruteforce, atsp.qaoa, atsp.grover
        |                                                 |
        +-- OpenStreetMap tiles                           +-- Nominatim (search), OSRM Table + Route APIs
```

Stack: Python 3.11, FastAPI, pydantic, uvicorn, Qiskit 2.6 and Qiskit Aer 0.18 (pinned in
`requirements.txt`); React 18, Vite 5, react-leaflet, Vitest (pinned in `frontend/package.json`).
Runs and matrices are kept in the API process's memory only.

**Run it** (after the [setup](#setup) above; Node.js is needed for the frontend):

```bash
python -m atsp.api                   # backend: http://127.0.0.1:8000 (interactive API docs at /docs)

cd frontend
npm install
npm run dev                          # frontend: http://localhost:5173, forwards /api to the backend
```

**Use it.**

1. Select five locations (search or click the map) and choose the start.
2. Click **Generate Distance Matrix**. OSRM returns a directed 5 × 5 road-distance matrix (km); all
   algorithms of a run use this same snapshot.
3. In **Algorithms**, pick **Brute Force** (no parameters), **QAOA** (the fixed Adam profile is
   shown read-only; depth, shots, circuit-execution budget, restarts, seed and penalty are
   editable, see [QAOA in the web app](#qaoa-in-the-web-app)) or **Grover** (settings below), then
   click **Run Brute Force** / **Run QAOA** / **Run Grover**. **Compare all** runs every available
   algorithm on the same matrix.
4. Read the route on the map and in the result card; open the **Evaluation** page for the comparison
   table, charts, details and CSV / JSON / Markdown exports.

### Grover in the web app

The app runs the same pieces as `grover.solver.threshold_search(valid_only=True)`:

- **Search space.** Five locations give (5 − 1)! = **24 valid tours**. The start state is the
  superposition of these 24 tours (8 route qubits) and the diffuser reflects about it, so Grover
  searches the valid-tour states only.
- **Oracle.** The real `threshold_oracle` receives only the **distance matrix and K**. It adds each
  tour's road distances inside the circuit and marks every valid tour with distance ≤ K.
- **Classical preprocessing (disclosed).** Before the circuit is built, brute force evaluates the
  24 tours once. It supplies the **default K = the shortest tour** and the **number of marked
  tours M**, which sets the automatic iteration count and the theoretical success probability. It
  is also used to check the measured tour. So with the default K the answer is known classically:
  the run demonstrates amplitude amplification, and **Grover does not independently find the global
  optimum**.
- **Automatic iterations.** r = ⌊π / (4θ)⌋ with sin θ = √(M / N) and N = 24, the size of the valid
  search space (not 2^qubits). One marked tour gives r = 3.
- **Simulator.** Qiskit Aer, `matrix_product_state` method, **4,096 shots** by default.

Settings (all optional; the backend validates them):

| Setting | Default | Allowed |
|---|---|---|
| Threshold K (km) | empty = shortest tour (brute force) | > 0 |
| Iterations | Automatic (optimal count) | Manual: 0–10 |
| Shots | 4,096 | 16–20,000 |
| Seed | empty = a random seed, recorded in the result | 0–2,147,483,647 |

If K is below the shortest tour, no tour can be marked and no circuit is run; the result says so.

**Reading a Grover result.**

- **Route / distance:** the *most frequently measured* valid tour and its matrix distance. It is
  not an exact classical result; *Meets K* says whether its distance is ≤ K, and the gap compares it
  with the brute-force optimum.
- **Threshold K** with its source (*auto: shortest tour* or *user*), and **marked tours** (M of 24).
- **Success probability:** the *measured* share of shots that gave a tour ≤ K. The **theoretical**
  success sin²((2r + 1)θ) is shown next to it and is a formula, not a measurement.
- **Valid measurements**, **iterations** (automatic or manual; one oracle call each per shot),
  **shots**, **seed**, **simulator**, and the transpiled **circuit** size (qubits, depth, gates, CX).
- **Execution time** is backend wall-clock time (preprocessing + circuit build + simulation) and is
  not evidence of quantum advantage: brute force solves five locations exactly and much faster.

## Running the tests

From the project folder, with the environment activated:

```bash
pytest           # all tests
pytest -v        # one line per test
pytest tests/test_core.py -k tour_cost   # only tests whose name contains "tour_cost"
```

`tests/test_core.py` also checks that every module imports. A module that does not import breaks the build
for everyone. `tests/test_data_files.py` checks the data files against `data/README.md`. Its checks show as
skipped (`s`) until the real data exists. `tests/test_api.py` covers the web app's backend; the
frontend tests run with `npm test` in `frontend/`.
