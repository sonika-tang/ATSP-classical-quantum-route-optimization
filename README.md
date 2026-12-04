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
tour_cost((1, 2, 3), d)   # 10.0 = d[0][1] + d[1][2] + d[2][3] + d[3][0] = 2 + 3 + 2 + 3
tour_cost((3, 2, 1), d)   # 13.0, the same cities backwards cost more (asymmetry)
len(all_tours(5))         # 24 = 4!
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
│   ├── qaoa/               hamiltonian.py, solver.py
│   ├── grover/             encoding.py, oracle.py (the real oracle), start_state.py, diffuser.py,
│   │                       solver.py (run on the real data), draw.py (print the circuit)
│   └── eval/               metrics.py, compare.py (brute force vs Grover),
│                           experiments.py (Grover design: simulators, shots, qubits, ...)
├── notebooks/              experiments and plots
├── results/                outputs to present: tables (CSV), charts (PNG), circuits/, grover_experiments/
└── tests/                  one test file per module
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
