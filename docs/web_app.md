# Web application: React frontend and FastAPI backend

The web app lets a user pick five real-world locations on an OpenStreetMap map, build a directed
road-distance matrix with OSRM, and run the project's Python solvers on it: **Brute Force**
(exact), **QAOA** (Adam, simulated on Aer, with the benchmark-v2 deployment profile) and
**Grover's algorithm** (threshold search with the real oracle, simulated on Aer). Nothing is
re-implemented in JavaScript: the browser only talks to a thin REST API (`src/atsp/api`), which
calls `atsp.bruteforce`, `atsp.qaoa` and `atsp.grover`.

**QAOA in the app.** The application runs the configuration chosen by the separate
**deployment selection** of QAOA benchmark v2 (Adam with central finite differences, Aer, p = 2,
4,096 shots, 1,000 circuit executions per restart; see [QAOA](#qaoa-deployment-profile)). The
benchmark's own **research selection** (pre-registered 1,024-shot rule) found no eligible
optimizer; that conclusion stands. The research code and both benchmarks (v1 archived, v2 in
`results/qaoa_benchmark_v2/`, see [`qaoa_benchmark_v2.md`](qaoa_benchmark_v2.md)) are unchanged.

```
React (frontend/, Vite)  --/api-->  FastAPI (src/atsp/api)  --> atsp.bruteforce, atsp.qaoa, atsp.grover
        |                                   |
        +-- OSM tiles (Leaflet)             +-- Nominatim (search), OSRM Table + Route APIs
```

**Request flow.** Select locations → `POST /api/distance-matrices` creates a matrix snapshot →
`POST /api/optimization-runs` starts a background job on that snapshot → the frontend polls
`GET /api/optimization-runs/{run_id}` every second until the job finishes → for each returned
route it requests road geometry (`POST /api/routes/geometry`) → the Evaluation page compares the
results of the current snapshot.

## Running it

Backend (from the project root, with the Python environment active):

```bash
pip install -r requirements.txt      # includes fastapi, uvicorn, httpx, qiskit, qiskit-aer
pip install -e .
python -m atsp.api                   # http://127.0.0.1:8000  (docs at /docs)
```

Frontend (Node.js is only build tooling):

```bash
cd frontend
npm install
npm run dev                          # http://localhost:5173, forwards /api to the backend
npm test                             # Vitest
npm run build                        # production bundle in frontend/dist
```

Open http://localhost:5173 with both processes running.

## Using it

1. **Select five locations.** Use a submitted search (Nominatim) or click the map. The counter
   shows "n / 5 locations selected". A sixth location is refused with a message, and the backend
   rejects anything other than five distinct locations. Each stop can be renamed, replaced
   (choose a search result or click the map) or removed, and any stop can be made the start.
   Returning to the start is not a sixth stop.
2. **Generate Distance Matrix.** This is an explicit action. OSRM's Table API returns a 5 × 5
   directed matrix (row = from, column = to). It is shown with its metadata before anything
   runs. Changing a location or the start invalidates it.
3. **Choose an algorithm** in the *Algorithms* card (Brute Force, QAOA, Grover). An algorithm
   the backend reports as unavailable is disabled, with the backend's reason as its tooltip.
   - **Brute Force** has no parameters.
   - **QAOA** shows the fixed configuration read-only (from `/api/capabilities`: Adam, central
     finite differences, Aer, seeded random start) and the user settings *QAOA depth p*
     (default 2), *Measurement shots* (4,096, the final measurement only), *Circuit-execution
     budget / restart* (1,000; the field's minimum follows p), *Restarts*, *Seed* and the penalty.
   - **Grover** shows its settings (see [Grover in the UI](#grover-in-the-ui)).
4. **Run** (the button is labelled *Run Brute Force*, *Run QAOA*, *Run Grover*) runs the selected
   algorithm. **Compare all** runs every available algorithm in one job on the same matrix
   snapshot. Settings are locked while a run is in progress.
5. Each returned route is drawn from **OSRM Route API road geometry**. If geometry is
   unavailable, nothing is drawn; there is never a straight line in its place. The result card
   shows the distance, the legs and, for Grover, the success line and where K came from.
6. The **Evaluation** page compares results of the current matrix snapshot only. It offers CSV,
   JSON and Markdown exports.

### Grover in the UI

When Grover is selected, the *Algorithms* card shows:

| Control | Default | Sent as |
|---|---|---|
| Fixed configuration (read-only) | Threshold oracle, valid tours only, Aer (matrix product state) | nothing: fixed by the backend |
| **Threshold K (km)** | empty, placeholder "Auto: shortest tour" | `threshold_km`: the number, or `null` when empty |
| **Shots** | 4096 | `shots` |
| **Iterations** | *Automatic (optimal count)*; or *Manual (0–10)* | in automatic mode `iterations: null` |
| **Manual iterations** | disabled in automatic mode; set to 1 when manual is chosen | `iterations`: the number (manual mode only; an empty field sends `null`, i.e. automatic) |
| **Seed** | empty, placeholder "Random (recorded)" | `seed`: the number, or `null` when empty |

Short explanations under the fields state the meaning of K, the effect of manual iterations (too
many rounds overshoot), that the same seed, settings and matrix give the same measurements, and
that brute force is used classically for the default K and the marked-tour count while the oracle
itself receives only the distance matrix and K.

## REST API

All errors have the form `{"error": {"code", "message", "details"}}`.

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Liveness |
| GET | `/api/capabilities` | Algorithms, availability, parameter bounds, the fixed QAOA configuration, providers, library versions |
| POST | `/api/locations/search` | `{query, limit}`, a geocoded, cached and throttled search |
| POST | `/api/distance-matrices` | `{locations[5], start_id}`, which creates an OSRM matrix snapshot (201) |
| GET | `/api/distance-matrices/{matrix_id}` | The stored snapshot |
| POST | `/api/optimization-runs` | `{matrix_id, algorithms[], config}`, which starts a background job (202) |
| GET | `/api/optimization-runs/{run_id}` | Job status and results; the frontend polls this every second |
| GET | `/api/optimization-runs` | History (summaries) held by this server process |
| POST | `/api/routes/geometry` | `{matrix_id, route}`, which returns OSRM road geometry for a solved route |

Job status goes `queued → running → succeeded | failed | completed_with_errors`. Each algorithm
in a job has its own status (`queued`, `running`, `succeeded`, `failed`) and, on failure, an
`error` message and `error_code`. Algorithms in one job run one after another, in request order.

### Matrix snapshots

- **Identity.** Each snapshot gets an id `mx_` + 12 hex characters. Runs always refer to a
  snapshot by this id, so every algorithm in a comparison uses the same matrix.
- **Order.** Index 0 is the chosen start: the solvers' fixed start city, `core.START`. The other
  locations follow in selection order. Each snapshot also stores `selection_order`, the location
  ids, names and coordinates, the OSRM-snapped road points, the provider, the profile, the units
  (km), `directed: true`, the number of asymmetric pairs and the timestamp.
- **Validation.** Complete tables are validated with `atsp.data_fetch.distances_to_km`, the same
  check used for `data/phnom_penh_matrix.csv` (a failure is a 422 `invalid_matrix`). That file is
  never read or written by the API.
- **Unreachable pairs.** When OSRM returns `null`, the snapshot keeps the cell as `null`, sets
  `complete: false` and lists the pair in `unreachable_pairs`. Runs on it are refused (409
  `matrix_incomplete`). A missing road distance is never replaced by a straight-line estimate.
- **Matrix vs. drawn path.** The Route API snaps waypoints separately from the Table API, so the
  drawn road path can differ slightly from the matrix distance. The UI shows both values; the
  algorithms always use the matrix.

### Algorithms

`GET /api/capabilities` → `algorithms` lists each algorithm with `available`, `label`, `kind` and
`parameters` (default, minimum and maximum of every field, read from the pydantic schemas).

| Algorithm | Backend function | Parameters exposed |
|---|---|---|
| Brute Force | `bruteforce.solve_brute_force` | None |
| Grover | `api.algorithms.run_grover_adapter` (uses `grover.oracle.threshold_oracle`, `grover.start_state`, `grover.solver`) | `threshold_km`, `iterations`, `shots`, `seed` (see below) |
| QAOA | `qaoa.solver.run_qaoa` | `p` (1–2, default 2), `restarts`, `maxiter` (circuit-execution budget, default 1,000), `shots` (default 4,096), `seed`, `penalty`; optimizer (Adam), gradient (finite differences), simulator (Aer) and initialization fixed by the deployment profile (see below) |

### Brute Force

Enumerates all (5 − 1)! = 24 tours of the snapshot and returns the shortest. It is exact and is
the reference for every other algorithm's gap. Result fields besides the shared ones (below):
`tours_evaluated` (24), `optimal_ties` (tours within float tolerance of the optimum) and
`all_tours` (every tour with its distance, shortest first).

### Grover

Grover answers a **threshold question**: *is there a tour with distance ≤ K?* It does not
optimize on its own, and with the default K the answer is already known classically.

**What a Grover run does** (`run_grover_adapter`):

1. **Classical preprocessing (brute force, one pass per request).** It finds the optimum, which is
   the default K (`threshold_km: null`) and the reference for the gap, and it counts the
   **marked tours** M (tours with distance ≤ K + 1e-9, the rule of `grover.oracle.good_tours`).
   M sets the automatic iteration count and the theoretical success probability, and the
   optimum is used to check the measured tours. This is reported under
   `classical_preprocessing`.
2. **Circuit.** `grover_circuit(threshold_oracle(matrix, K), 8, r, start=tour_state(5),
   reflect=tour_diffuser(5))`. The **real threshold oracle** receives only the distance matrix
   and K: it adds each tour's road distances inside the circuit (1 m resolution) and flips the
   sign of every valid tour with distance ≤ K. It never receives the list of tours.
   - **Search space:** the 24 valid tours only. The start state is the uniform superposition of
     the 24 valid tours (2 bits per position: 2(n − 1) = 8 route qubits, plus the oracle's cost
     and valid qubits), and the diffuser reflects about that state.
   - **Automatic iterations:** r = ⌊π / (4θ)⌋ with sin θ = √(M / N) and **N = 24**, the size of
     the valid search space (never 2^qubits). For M = 1 this gives r = 3.
3. **Simulation.** Qiskit Aer, method `matrix_product_state` (`grover.solver.fastest_method(True)`),
   `shots` shots, seeded with `seed`.
4. **Decoding.** Measured bitstrings are decoded to tours; the reported route is the **most
   frequently measured valid tour**. Its distance is recomputed from the matrix and compared with
   K and with the optimum. Circuit resources are counted on the transpiled circuit without
   measurements (basis `cx, rz, sx, x`, optimization level 3).

If K is below the shortest tour (M = 0), nothing can be marked: **no circuit is run**, and the
result says so (`route: null`, `iterations: null`, `shots: 0`).

**Grover configuration** (`config.grover`, `schemas.GroverConfig`; unknown fields, `NaN` and
infinities are rejected with a 422):

| Field | Type | Default | Range | `null` means |
|---|---|---|---|---|
| `threshold_km` | number or `null` | `null` | > 0 | K = the shortest tour (brute force) |
| `iterations` | integer or `null` | `null` | 0–10 | automatic: r = ⌊π / (4θ)⌋ for the M marked tours among the 24 |
| `shots` | integer | 4096 | 16–20000 | (not nullable) |
| `seed` | integer or `null` | `null` | 0–2147483647 (2³¹ − 1) | a random seed is generated and **recorded** (`seed_source: "generated"`) |

A user `threshold_km` is accepted as is (`threshold_source: "user"`). A K at or above the longest
tour marks all 24 tours. Manual `iterations` are used exactly (`iterations_source: "manual"`),
and too many iterations lower the success probability.

**Availability.** `/api/capabilities` → `algorithms.grover` reports `available`, `reason` (when
unavailable), `stage` (`"B"`: the real oracle), `oracle`, `search_space`,
`simulator: {name: "aer", method: "matrix_product_state"}`, `default_threshold` and `encoding`.
The adapter imports the Grover functions directly, so Grover is always `available: true`
(`reason` is `null`).
`grover.oracle.lookup_oracle` (the test oracle that is told the good tours) is never used by the API.

### QAOA (deployment profile)

**Profile (fixed by `src/atsp/api/qaoa_profile.py`).**

| Item | Value |
|---|---|
| Optimizer | Adam: learning rate 0.05, β1 0.9, β2 0.999, ε 1e-8, tol 1e-6 |
| Adam internal step limit | 100,000 steps (`optimizer_settings.maxiter`): set high so that the budget stops the run |
| Gradient | central finite differences of the energy, h = 1e-4 (2P evaluations, P = 2p angles) |
| Simulator | Aer (`qiskit_aer` EstimatorV2 / SamplerV2), statevector method |
| Optimization | exact expectation values (estimator precision 0, noise-free); no shots |
| Initialization | random start, seeded by the request's `seed`; 1 restart by default |
| Final measurement | one sampling of `shots` shots at the optimizer's **returned** point |
| Penalty | suggested by default (see below) |

**User settings (`config.qaoa`, `schemas.QaoaConfig`).**

| Field | Default | Range | Meaning |
|---|---|---|---|
| `p` | 2 | 1–2 | QAOA depth (2p angles); only the depths benchmark v2 selected from, larger is a 422 |
| `maxiter` | 1,000 | 6–5,000, and at least one complete Adam step for `p` | **circuit-execution budget per restart**: exact energy evaluations, finite-difference probes included |
| `shots` | 4,096 | 16–20,000 | measurement shots of the final sampling only (not charged to the budget) |
| `restarts` | 1 | 1–10 | each restart has its own budget |
| `seed` | `null` | 0–2³¹ − 1 | `null`: generated and recorded |
| `penalty` | `{"mode": "suggested"}` | | or `{"mode": "custom", "value": λ}` |

The API `maxiter` is **not** Adam's step limit and not the shots. One Adam step costs 2·2p probes
plus one energy at the new iterate, after one initial energy, so a budget must be at least
1 + (4p + 1): **6 (p = 1), 10 (p = 2)**. A smaller budget is a 422 that
names the minimum. With the defaults (p = 2, 1,000 executions) Adam takes 111 steps, as in the
benchmark runs. The field name `maxiter` is kept for compatibility.

**Why this profile (evidence and limits).**
- **Two decisions, both kept.** The benchmark-v2 *research* selection (`analysis/selection.json`,
  pre-registered rule: P₁₀₂₄(any valid tour) ≥ 0.99 in 90 % of runs) found **no eligible
  optimizer**. The separate *deployment* selection
  (`results/qaoa_benchmark_v2/benchmark_20261203_221222/analysis/deployment_selection.json`)
  uses 4,096 shots, like Grover, and decides at the returned point, where the application
  samples. Its eligibility rule is P₄₀₉₆(any valid) ≥ 0.99 in at least 9 of 10 seeds. Adam
  (10/10) and COBYLA (9/10) are eligible; SPSA (5/10) is not.
- **Selection.** Adam leads on the mean (0.660 vs 0.600) and worst-seed (0.250 vs 0.029)
  probability that 4,096 shots contain the optimal route. COBYLA has the better median (0.692 vs
  0.622) and is considerably faster: median optimizer time 21 s vs 59 s on the benchmark machine,
  and it often converges after about 180 executions.
- **Limitations.**
  - One problem instance (I1, five Phnom Penh locations) and ten seeds per optimizer.
  - Noise-free simulation.
  - The 4,096-shot probabilities are calculated from the benchmark's exact probabilities, not
    measured in an additional, independent 4,096-shot experiment.
  - The deployment eligibility rule and its "two of three" aggregation were chosen after the
    benchmark data existed.
  - The profile prioritizes mean and worst-seed performance over speed and the median.
  - Expect roughly one minute per QAOA request with the defaults (from the benchmark machine;
    not a guaranteed runtime).
  - Adam is not shown to be better in general, and the application has not been validated on
    arbitrary instances: the user's matrices differ from I1.
- **Contract.** `tests/test_api.py` checks the profile against `deployment_selection.json`
  (optimizer, settings, gradient and step, simulator and method, p, shots, budget, measurement
  point). The deployment record and the benchmark results are read only.

**QAOA optimizer and simulator (fixed).**
- **Request:** `config.qaoa` has no free optimizer, gradient, simulator or initialization
  setting. A request may still name the selected values: `"optimizer": "ADAM"` (or
  `{"name": "ADAM"}`), `"simulator": "aer"`, `"initialization": "random"`. Any other value,
  including the former profile's `"optimizer": "COBYLA"`, or any optimizer option, gets a 422
  that says the field is fixed. It is never silently replaced, and there is no fallback to COBYLA.
  Requests that omit these fields work unchanged and get the new defaults.
- **Capabilities:** `/api/capabilities` → `algorithms.qaoa.fixed_configuration` describes the
  fixed optimizer, its settings, the gradient and its step, the step limit, the simulator and
  its method, the estimator precision, the initialization, the measurement point, the
  per-depth minimum budget (`min_budget`), the defaults and the deployment record. The React
  settings panel shows it read-only.
- **Previous profile:** until this change the application ran COBYLA, selected by the archived
  benchmark v1 (`results/archive/old_benchmark_v1/`, unchanged).
- **Result:** `result.optimizer` reports the name, the settings, the termination, and the
  counters (objective evaluations, gradient evaluations, circuit executions vs. budget,
  primitive calls, iterations). It also says whether the final energy was recorded or
  independently re-evaluated. `result.simulator` records the primitives used, and
  `result.configuration` repeats the fixed profile.
- **Research code:** every optimizer (`atsp.qaoa.optimizers`) and both simulators
  (`atsp.qaoa.primitives`) remain available to Python experiments, e.g.
  `python -m atsp.experiments.optimizer_simulator_benchmark` and benchmark v2
  ([`qaoa_benchmark_v2.md`](qaoa_benchmark_v2.md)).
- **Contract test:** `frontend/src/test/qaoaCapabilities.json` is a snapshot of this contract
  used by the frontend tests. `tests/test_api.py` fails if the backend changes without
  regenerating it.

**QAOA penalty.**
- `mode: "suggested"` (the default) uses `penalty.analyze_penalty(matrix).suggested_penalty_weight`
  for this matrix. It is never a hard-coded λ = 20.
- A custom λ is accepted. If it is not above the sufficient bound C_max / P_min, the result
  reports `above_sufficient_bound: false`.
- The bound is classical assistance: C_max is the longest of the (n−1)! valid tours, found by
  brute force in `penalty.analyze_penalty`, and P_min = 2. The result states this in
  `penalty.bound_source`, as Grover states its own in `classical_preprocessing`.
- Before the penalty is computed, the QAOA step checks the matrix strictly
  (`qaoa.validation.validate_distance_matrix`: exactly 5 locations, finite, non-negative, zero
  diagonal, nothing missing). A matrix that fails is reported as a failed QAOA step naming the
  offending pairs. The penalty itself evaluates only the 24 tours (about 0.3 ms).

**QAOA result.** The route is the lowest-distance valid tour among the measured samples. Its
distance comes from the matrix. The penalized QUBO/Ising energy is reported separately under
`energy` and labelled as not a distance.

**QAOA provenance.** `simulator` holds the primitives, the Aer method, the sampler seed and the
Python, Qiskit, Qiskit Aer, NumPy and SciPy versions. If no seed is given, a random seed is
generated and recorded (`seed_source: "generated"`), so every run can be repeated. Keep the
same simulator for runs you compare: simulators agree on energies, not on sampled counts (see
`qaoa_cleanup_and_backend_maintenance.md`).

### Example: run Brute Force and Grover

Request (the `matrix_id` comes from a previous `POST /api/distance-matrices`; the value here is
an example):

```http
POST /api/optimization-runs
Content-Type: application/json

{
  "matrix_id": "mx_3f9a1c2b7d4e",
  "algorithms": ["brute_force", "grover"],
  "config": {
    "grover": { "threshold_km": null, "iterations": null, "shots": 4096, "seed": 7 }
  }
}
```

`config` and each of its blocks may be omitted; missing fields take their defaults. The
response (202) is the job with every step `queued`. Polling
`GET /api/optimization-runs/{run_id}` returns the same object with results as steps finish.

Representative finished Grover step. The structure and field names are those of
`run_grover_adapter`. The deterministic values follow from the configuration (K automatic,
M = 1 of 24 → r = 3, theory sin²(7θ) = 98.251%, 8 route qubits). **Every measured or timed value
(distance, route, measured success, valid shots, counts, circuit qubits/depth/gates/CX, timings)
is illustrative, not a measured result**, and so are K and the optimum (44.085 km); they depend on
the matrix, the seed and the machine.

```json
{
  "status": "succeeded",
  "result": {
    "algorithm": "grover",
    "is_exact": false,
    "threshold_km": 44.085,
    "threshold_source": "auto",
    "threshold_rule": "shortest tour: the brute-force optimum, so the optimal tour(s) are marked",
    "marked_tours": 1,
    "total_tours": 24,
    "search_space": "valid_tours",
    "oracle": "threshold_oracle",
    "reference_optimum_km": 44.085,
    "seed": 7,
    "seed_source": "user",
    "route_qubits": 8,
    "classical_preprocessing": {
      "method": "brute force (atsp.bruteforce.solve_brute_force), one pass per request",
      "tours_evaluated": 24,
      "optimum_km": 44.085,
      "used_for": [
        "the default threshold K (shortest tour)",
        "the number of marked tours M (for the automatic iteration count and the theory success)",
        "the optimality gap and the success check of the measured tours"
      ],
      "oracle_input": "the oracle circuit receives only the distance matrix and K, never the list of tours",
      "seconds": 0.0004
    },
    "stage": "B",
    "route": [0, 2, 4, 3, 1, 0],
    "distance_km": 44.085,
    "is_valid": true,
    "optimality_gap_percent": 0.0,
    "meets_threshold": true,
    "route_source": "Most frequently measured valid tour.",
    "execution_time_s": 12.0,
    "timing_note": "Wall-clock time of the brute-force preprocessing, circuit construction and Aer simulation in the Python backend; the transpiled-resource count is timed separately (timing.resources_s).",
    "timing": { "preprocessing_s": 0.0004, "circuit_build_s": 0.5, "simulation_s": 11.5, "resources_s": 6.0 },
    "iterations": 3,
    "iterations_source": "automatic",
    "oracle_calls_per_shot": 3,
    "success_probability_percent": 98.1,
    "theory_success_percent": 98.2510131379,
    "valid_rate_percent": 100.0,
    "valid_shots": 4096,
    "shots": 4096,
    "simulator": { "name": "aer", "method": "matrix_product_state", "backend": "qiskit_aer.AerSimulator" },
    "qubits": 25,
    "circuit_depth": 5000,
    "gate_count": 20000,
    "cx_count": 10000,
    "resources_note": "Transpiled Grover circuit without measurements (basis ['cx', 'rz', 'sx', 'x'], optimization level 3).",
    "oracle_note": "Real threshold oracle: it adds each tour's road distances inside the circuit and flips the sign of every valid tour with distance <= K. It is built from the distance matrix and K only; brute force is used classically for the default K, the iteration count and the checks (classical_preprocessing).",
    "top_tours": [
      { "route": [0, 2, 4, 3, 1, 0], "count": 4018, "distance_km": 44.085, "meets_threshold": true },
      { "route": [0, 1, 2, 4, 3, 0], "count": 6, "distance_km": 46.2, "meets_threshold": false }
    ]
  }
}
```

With `"threshold_km": 10` on the same matrix (below the optimum) the step still succeeds, with
`marked_tours: 0`, `route: null`, `distance_km: null`, `iterations: null`,
`iterations_source: null`, `oracle_calls_per_shot: 0`, `shots: 0` and
`timing_note: "No circuit was run: no tour has distance <= K."`; no measurement or circuit
fields are present.

### Result fields

**Shared** (every algorithm; `null` where a field does not apply): `algorithm`, `route` (matrix
indices, starting and ending at 0), `distance_km` (from the matrix), `is_valid`, `is_exact`,
`optimality_gap_percent` (vs. the brute-force optimum of the same matrix), `execution_time_s`
(backend wall-clock time) and `timing_note` (what was timed).

**Grover:**

| Field | Meaning |
|---|---|
| `is_exact` | Always `false`: the route is a measured sample, not a classical proof of optimality |
| `route`, `distance_km` | The most frequently measured valid tour and its matrix distance (`route_source`) |
| `meets_threshold` | Whether that tour has distance ≤ K |
| `optimality_gap_percent`, `reference_optimum_km` | Gap of that tour to the brute-force optimum |
| `threshold_km`, `threshold_source`, `threshold_rule` | K, and whether it was `"auto"` (shortest tour) or `"user"` |
| `marked_tours`, `total_tours` | M (tours with distance ≤ K, counted by the preprocessing) and N = 24 |
| `search_space`, `oracle`, `stage`, `oracle_note` | `"valid_tours"`, `"threshold_oracle"`, `"B"` (the real oracle) and what the oracle receives |
| `iterations`, `iterations_source`, `oracle_calls_per_shot` | Grover iterations r (`"automatic"` or `"manual"`); one oracle call per iteration in each shot |
| `success_probability_percent` | **Measured**: share of the shots that gave a tour with distance ≤ K |
| `theory_success_percent` | **Theoretical**: sin²((2r + 1)θ) for M of 24, not a measurement |
| `valid_rate_percent`, `valid_shots` | Share and number of shots that decoded to a valid tour |
| `shots`, `seed`, `seed_source` | Measurements taken and the seed used (`"user"` or `"generated"`) |
| `simulator` | `{name: "aer", method: "matrix_product_state", backend: "qiskit_aer.AerSimulator"}` |
| `route_qubits`, `qubits`, `circuit_depth`, `gate_count`, `cx_count`, `resources_note` | 8 route qubits; totals of the transpiled circuit without measurements |
| `classical_preprocessing` | Method, tours evaluated, optimum, what it was used for, what the oracle receives, time |
| `timing` | `preprocessing_s`, `circuit_build_s`, `simulation_s` (included in `execution_time_s`) and `resources_s` (not included) |
| `top_tours` | Up to 10 most frequently measured valid tours: route, count, distance, `meets_threshold` |

Grover's `optimality_gap_percent` is measured against the optimum its own classical
preprocessing found, so it is the same whether or not the job also runs Brute Force.

### Validation and errors

| Status | `code` | When |
|---|---|---|
| 422 | `validation_error` | Request body fails the schema, e.g. not five distinct locations, an unknown `config` field, `shots` outside 16–20000, `iterations` outside 0–10, `threshold_km` ≤ 0, a repeated algorithm. The message names the field |
| 422 | `invalid_matrix` | OSRM returned a table that fails `distances_to_km` |
| 422 | `invalid_route` | Geometry requested for a route that is not a tour of the snapshot |
| 404 | `matrix_not_found`, `run_not_found` | Unknown id (both are held in memory only) |
| 409 | `matrix_incomplete` | Run requested on a matrix with unreachable pairs |
| 502 | `provider_error` | Nominatim or OSRM failed |

A solver error during a job does not fail the request: that step becomes `failed` with its
`error` and `error_code` (`algorithm_failed`), the other steps still run, and the job ends
`completed_with_errors`. The frontend shows request errors under the run buttons and failed steps
in the run progress list; a failed step is never shown as a result. The step carries no
traceback: the server logs it (logger `atsp.api.runs`).

## Comparison and evaluation views

The **Evaluation** page uses only results computed on the current matrix snapshot.

- **KPI cards:** shortest route, fastest run (backend time), QAOA valid-tour rate and **Grover
  success probability** (measured, tours with distance ≤ K).
- **Charts:** route distance, gap to the exact optimum and execution time per algorithm.
- **Comparison table:** one column per algorithm. A metric that does not apply is `N/A`, an
  algorithm that was not run is `Not run` and an unavailable one is `Unavailable`; values are
  never invented. Grover rows include the success probability (measured), the theoretical
  success, the valid-tour rate, the threshold K with its source, the marked tours (`M of 24`,
  noted as coming from the brute-force preprocessing), the iterations with their source, shots,
  seed, simulator (`aer (matrix product state)`), qubits, depth and gates (CX). The guarantee row
  says Grover is not guaranteed: it returns the most frequently measured tour.
- **Details:** an expandable section per algorithm. Grover's lists every field above, a note on
  the classical preprocessing (brute force sets the default K and M; the oracle receives only the
  matrix and K; this demonstrates amplitude amplification and does not show Grover independently
  discovering the optimum) and the most frequently measured tours.
- **Run history:** runs of the current browser tab.

## Exports

The Evaluation page exports the current snapshot's results:

- **Comparison (CSV):** the comparison table, step statuses and run ids, the matrix metadata,
  the distance matrix and the locations.
- **Full results (JSON):** the complete report: notes, matrix (metadata, locations, distances),
  every algorithm's status, run id, configuration and full backend result, the comparison rows
  and the run history for this snapshot.
- **Report (Markdown):** routes, the comparison table, the distance matrix, a *QAOA
  configuration and provenance* section when QAOA ran and a *Grover configuration and provenance*
  section when Grover ran (K and its source, marked tours, search space and oracle, iterations,
  measured and theoretical success, shots, seed, simulator, circuit resources, classical
  preprocessing), then the run history.

The JSON and Markdown exports state that Grover uses classical preprocessing and that no quantum advantage is
claimed. Unavailable or unrun algorithms are exported as such, never as placeholders.

## Environment variables

**Backend** (all optional; also documented in `src/atsp/api/config.py`):

| Variable | Default | Meaning |
|---|---|---|
| `ATSP_API_HOST` / `ATSP_API_PORT` | `127.0.0.1` / `8000` | Bind address |
| `ATSP_CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Allowed browser origins |
| `ATSP_GEOCODER` | `nominatim` | `nominatim` or `disabled` |
| `ATSP_NOMINATIM_URL` | `https://nominatim.openstreetmap.org` | Geocoder base URL |
| `ATSP_NOMINATIM_EMAIL` | unset | Contact address sent to Nominatim (recommended by its policy) |
| `ATSP_GEOCODER_LANGUAGE` | `en` | Preferred language of place names |
| `ATSP_GEOCODER_MIN_INTERVAL_S` | `1.0` | Minimum seconds between geocoder requests |
| `ATSP_USER_AGENT` | `atsp-route-optimization/0.1 (...)` | Identifies the app to OSM services |
| `ATSP_OSRM_URL` / `ATSP_OSRM_PROFILE` | `https://router.project-osrm.org` / `driving` | Routing service |
| `ATSP_OSRM_MIN_INTERVAL_S` | `1.0` | Minimum seconds between OSRM requests |
| `ATSP_HTTP_TIMEOUT_S` | `20` | Outgoing request timeout |
| `ATSP_SNAP_WARNING_M` | `250` | Warn when a point is this far from the nearest road |
| `ATSP_RUN_WORKERS` | `1` | Parallel optimization jobs |

**Frontend** (`frontend/.env.example`):

| Variable | Meaning |
|---|---|
| `VITE_API_PROXY_TARGET` | Where the dev server forwards `/api` |
| `VITE_API_BASE_URL` | Absolute API URL for a production build on another origin |
| `VITE_TILE_URL` | Map tile server |
| `VITE_TILE_ATTRIBUTION` | Tile attribution text |

## OpenStreetMap services: usage rules

The defaults point at public, shared servers (Nominatim, the OSRM demo server and
tile.openstreetmap.org). The app follows their policies:

- Searches are sent only on submit; there is no live autocomplete.
- Repeated searches are served from a 24-hour cache.
- Geocoding and routing requests are throttled to about one per second, and every request
  carries an identifying User-Agent.
- Tiles load only as the user pans; nothing is bulk-downloaded or scraped.
- OpenStreetMap attribution is shown on the map and in search results.

For heavier use, point the variables above at your own Nominatim, OSRM and tile servers.

## Frontend structure

```
frontend/src/
  main.jsx, App.jsx  entry point and the two pages (#planner / #evaluation)
  api/          client.js (fetch + ApiError), atspApi.js (one function per endpoint)
  state/        appReducer.js (pure rules: max five, start, invalidation; QAOA and Grover defaults),
                selectors.js (incl. buildRunConfig: UI settings -> backend RunConfig),
                AppState.jsx (async actions, job polling, geometry requests)
  lib/          algorithms.js, format.js, evaluation.js (comparison metrics), exports.js,
                download.js (file downloads), optimizerOptions.js (describes a result's optimizer)
  hooks/        useHashRoute.js (#planner / #evaluation), useTheme.js (light / dark / system)
  components/   Header, Toast,
                planner/ (PlannerPage, MapView, TripPanel, LocationSearch, MatrixPanel,
                          RunPanel, QaoaSettings (fixed Adam deployment profile shown read-only;
                          depth, budget, shots, restarts, seed, penalty),
                          GroverSettings (threshold, iterations, shots, seed),
                          ResultCard, RouteViewTabs),
                evaluation/ (EvaluationPage, KpiCards, Charts, ComparisonTable,
                             AlgorithmDetails, RunHistory, ExportMenu)
  styles/       app.css
  test/         fixtures.js, qaoaCapabilities.json (snapshot of the capabilities contract)
```

The visual design has two pages, with the map on the left and the trip panel on the right. It
has light and dark themes, and one colour per algorithm (Brute Force navy, QAOA teal, Grover
purple). The original HTML design mock-up it was built from is not part of this repository.

## Limitations

- **Storage.** Runs and matrices live in the API process's memory and disappear when it
  restarts. The run history shows runs from the current browser tab.
- **Grover uses classical preprocessing.** With the default K the shortest tour is known before
  the circuit runs; brute force also supplies M for the automatic iterations. The oracle itself
  receives only the matrix and K, but the run demonstrates amplitude amplification over the 24
  valid tours. It does not show Grover independently discovering the optimum.
- **QAOA profile evidence** comes from one instance (I1), ten seeds and noise-free simulation.
  The 4,096-shot deployment rule was chosen after the benchmark data existed, and its
  probabilities are calculated, not measured in a separate experiment. COBYLA is faster and
  has the better median; the Adam profile prioritizes mean and worst-seed results. A QAOA
  request takes roughly a minute with the defaults (benchmark machine; not guaranteed). See
  [QAOA (deployment profile)](#qaoa-deployment-profile).
- **Execution times** are backend wall-clock times of different work: an enumeration of 24 tours
  versus circuit simulation on a laptop. They are not evidence of quantum advantage. Brute Force
  solves five locations exactly.
- **Public services** may be slow or rate-limited. Failures are shown as errors; distances are
  never estimated.
