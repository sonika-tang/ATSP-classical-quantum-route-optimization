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
│   ├── qaoa/               qubo_builder.py, qiskit_operator.py, circuit.py, optimizer.py,
│   │                       primitives.py, solver.py, real_experiment.py, ...
│   ├── grover/             encoding.py, oracle.py, diffuser.py, solver.py
│   ├── eval/               metrics.py
│   └── api/                FastAPI layer for the web app (python -m atsp.api)
├── frontend/               React + Vite web app (Leaflet / OpenStreetMap)
├── notebooks/              experiments and plots
├── results/                saved outputs (CSV, figures)
└── tests/                  one test file per module
    ├── test_core.py
    ├── test_data_files.py  format checks for everything in data/
    ├── test_data_fetch.py
    ├── test_bruteforce.py
    ├── test_qaoa_*.py      QUBO, Ising, operator, circuit, optimizer, solver, experiment
    ├── test_api.py         REST API (no network: OSRM and Nominatim are faked)
    ├── test_grover.py
    └── test_metrics.py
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

## Running the tests

From the project folder, with the environment activated:

```bash
pytest           # all tests
pytest -v        # one line per test
pytest tests/test_core.py -k tour_cost   # only tests whose name contains "tour_cost"
```

`tests/test_core.py` also checks that every module imports. A module that does not import breaks the build
for everyone. `tests/test_data_files.py` checks the data files against `data/README.md`. Its checks show as
skipped (`s`) until the real data exists.

CI also runs Ruff (version pinned in `requirements-dev.txt`):

```bash
pip install -r requirements-dev.txt
ruff check .
ruff format --check .
```

## Web application

Pick five real locations on an OpenStreetMap map, build a directed road-distance matrix with
OSRM, and compare Brute Force and QAOA (run by the Python backend) on the same matrix:

```bash
python -m atsp.api                       # terminal 1: FastAPI backend on http://127.0.0.1:8000
cd frontend && npm install && npm run dev  # terminal 2: open http://localhost:5173
```

Endpoints, environment variables, OSM usage rules and limitations are in
[`docs/web_app.md`](docs/web_app.md). Frontend tests: `cd frontend && npm test`.

## QAOA experiments and simulators

```bash
python -m atsp.qaoa.real_experiment --output DIR                        # Aer simulator (default)
python -m atsp.qaoa.real_experiment --output DIR --simulator reference  # historical primitives
```

QAOA's classical optimizer can be COBYLA (default), SPSA, Adam, Nelder-Mead or Powell
(`run_qaoa(..., optimizer=...)`, or the optimizer menu in the web app). To compare them on
the 5-location problem with the same starts and the same evaluation budget:

```bash
python -m atsp.qaoa.optimizer_experiment    # writes results/qaoa_optimizer_comparison/
```

See `docs/qaoa_optimizers.md` for the methods, Adam's exact gradient and how to read the results.

`run_qaoa(..., simulator="aer" | "reference")` selects the simulator; explicit `estimator=` /
`sampler=` objects can be passed instead. Existing result files are never overwritten. See
`docs/qaoa_cleanup_and_backend_maintenance.md` for reproducibility and the result schema, and
`docs/qaoa_api_migration.md` for renamed functions.
