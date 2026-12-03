# Web application: React frontend and FastAPI backend

The web app lets a user pick five real-world locations on an OpenStreetMap map, build a directed
road-distance matrix with OSRM, and run Brute Force and QAOA on it with the project's Python
solvers. Nothing is re-implemented in JavaScript: the browser only talks to a thin REST API
(`src/atsp/api`), which calls `atsp.bruteforce`, `atsp.qaoa` and (once available) `atsp.grover`.

```
React (frontend/, Vite)  --/api-->  FastAPI (src/atsp/api)  --> atsp.bruteforce, atsp.qaoa, atsp.grover
        |                                   |
        +-- OSM tiles (Leaflet)             +-- Nominatim (search), OSRM Table + Route APIs
```

## Running it

Backend (from the project root, with the Python environment active):

```bash
pip install -r requirements.txt      # adds fastapi, uvicorn, httpx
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

## Using it

1. **Select five locations.** Use a submitted search (Nominatim) or click the map. The counter
   shows "n / 5 locations selected". A sixth location is refused with a message, and the backend
   rejects anything other than five distinct locations. Each stop can be renamed, replaced
   (choose a search result or click the map) or removed, and any stop can be made the start.
   Returning to the start is not a sixth stop.
2. **Generate Distance Matrix.** This is an explicit action. OSRM's Table API returns a 5 × 5
   directed matrix (row = from, column = to). It is shown with its metadata before anything
   runs. Changing a location or the start invalidates it.
3. **Run Selected Algorithm** runs one algorithm. **Compare all** runs every available algorithm
   in one job on the same matrix snapshot.
4. Each returned route is drawn from **OSRM Route API road geometry**. If geometry is
   unavailable, nothing is drawn; there is never a straight line in its place.
5. The **Evaluation** page compares results of the current matrix snapshot only. It offers CSV,
   JSON and Markdown exports.

## REST API

All errors have the form `{"error": {"code", "message", "details"}}`.

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Liveness |
| GET | `/api/capabilities` | Algorithms, parameter bounds, the fixed QAOA configuration, providers, library versions |
| POST | `/api/locations/search` | `{query, limit}`, a geocoded, cached and throttled search |
| POST | `/api/distance-matrices` | `{locations[5], start_id}`, which creates an OSRM matrix snapshot (201) |
| GET | `/api/distance-matrices/{matrix_id}` | The stored snapshot |
| POST | `/api/optimization-runs` | `{matrix_id, algorithms[], config}`, which starts a background job (202) |
| GET | `/api/optimization-runs/{run_id}` | Job status and results; the frontend polls this every second |
| GET | `/api/optimization-runs` | History (summaries) held by this server process |
| POST | `/api/routes/geometry` | `{matrix_id, route}`, which returns OSRM road geometry for a solved route |

Job status goes `queued → running → succeeded | failed | completed_with_errors`. Each algorithm
in a job has its own status and error message.

### Matrix snapshots

- **Order.** Index 0 is the chosen start: the solvers' fixed start city, `core.START`. The other
  locations follow in selection order. Each snapshot also stores `selection_order`, the location
  ids, names and coordinates, the OSRM-snapped road points, the provider, the profile, the units
  (km) and the timestamp.
- **Validation.** Complete tables are validated with `atsp.data_fetch.distances_to_km`, the same
  check used for `data/phnom_penh_matrix.csv`. That file is never read or written by the API.
- **Unreachable pairs.** When OSRM returns `null`, the snapshot keeps the cell as `null`, sets
  `complete: false` and lists the pair in `unreachable_pairs`. Runs on it are refused (409).
  A missing road distance is never replaced by a straight-line estimate.
- **Matrix vs. drawn path.** The Route API snaps waypoints separately from the Table API, so the
  drawn road path can differ slightly from the matrix distance. The UI shows both values; the
  algorithms always use the matrix.

### Algorithms

| Algorithm | Backend function | Parameters exposed |
|---|---|---|
| Brute Force | `bruteforce.solve_brute_force` | None |
| QAOA | `qaoa.solver.run_qaoa` | `p` (1–4), `restarts`, `maxiter` (budget of circuit executions per restart), `shots`, `seed`, `penalty`. The optimizer (COBYLA), simulator (Aer) and initialization (random) are **fixed** (see below) |
| Grover | `grover.solver` + `grover.oracle` | `threshold_km`, `iterations`, `shots`, `seed`. **Currently unavailable** (see below) |

**QAOA optimizer and simulator (fixed).**
- **Selection:** the web app always runs COBYLA (scipy default settings) on the Aer simulator
  with random initial angles. That configuration was selected by the controlled benchmark
  `benchmark_20261202_134734`, archived in `results/archive/old_benchmark_v1/` (36 runs: COBYLA, SPSA, Adam × Aer,
  Reference × p = 1, 2 × 3 seeds); the reasons are in its `REPORT.md`. The constants live in `src/atsp/api/qaoa_profile.py`, and
  `tests/test_api.py` checks them against the benchmark's
  `supporting_data/experiment_details/selected_configuration.json`.
- **Request:** `config.qaoa` has no free optimizer, simulator or initialization setting. Older
  clients may still send `"optimizer": "COBYLA"` (or `{"name": "COBYLA"}`), `"simulator": "aer"`
  and `"initialization": "random"`. Any other value, or any optimizer option, gets a 422 that
  says the field is fixed; it is never silently replaced.
- **Capabilities:** `/api/capabilities` → `algorithms.qaoa.fixed_configuration` describes the
  fixed optimizer, its settings, the simulator, the initialization and the source benchmark.
  The React settings panel shows it read-only.
- **Result:** `result.optimizer` reports the name, the settings, the termination, and the
  counters (objective evaluations, gradient evaluations, circuit executions vs. budget,
  primitive calls, iterations). It also says whether the final energy was recorded or
  independently re-evaluated. `result.simulator` records the primitives used, and
  `result.configuration` repeats the fixed profile.
- **Research code:** every optimizer (`atsp.qaoa.optimizers`) and both simulators
  (`atsp.qaoa.primitives`) remain available to Python experiments, e.g.
  `python -m atsp.experiments.optimizer_simulator_benchmark`.
- **Contract test:** `frontend/src/test/qaoaCapabilities.json` is a snapshot of this contract
  used by the frontend tests. `tests/test_api.py` fails if the backend changes without
  regenerating it.

**QAOA penalty.**
- `mode: "suggested"` (the default) uses `penalty.analyze_penalty(matrix).suggested_penalty_weight`
  for this matrix. It is never a hard-coded λ = 20.
- A custom λ is accepted. If it is not above the sufficient bound C_max / P_min, the result
  reports `above_sufficient_bound: false`.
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

**Grover.** This branch has only the Grover encoding and diffuser. The solver and oracle exist
on the unmerged branch `feature/grover-oracle`.
- `/api/capabilities` reports Grover as unavailable with that reason, and runs that request it
  get a 409.
- The adapter in `atsp/api/algorithms.py` is written against that branch's functions
  (`grover_circuit`, `run_circuit`, `lookup_oracle`, …) and switches on automatically once they
  exist.
- That oracle is "Stage A": the tours with distance ≤ K are found classically, so results are
  labelled as a demonstration of amplitude amplification, not an independent search.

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
  state/        appReducer.js (pure rules: max five, start, invalidation), selectors.js,
                AppState.jsx (async actions, job polling, geometry requests)
  lib/          algorithms.js, format.js, evaluation.js (comparison metrics), exports.js,
                download.js (file downloads), optimizerOptions.js (describes a result's optimizer)
  hooks/        useHashRoute.js (#planner / #evaluation), useTheme.js (light / dark / system)
  components/   Header, Toast,
                planner/ (PlannerPage, MapView, TripPanel, LocationSearch, MatrixPanel,
                          RunPanel, QaoaSettings (fixed QAOA configuration shown read-only),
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
- **Grover** is unavailable until `feature/grover-oracle` is merged (see above).
- **Execution times** are backend wall-clock times of different work: an enumeration of 24 tours
  versus a 16-qubit simulation with optimization. They are not evidence of quantum advantage.
  Brute Force solves five locations exactly.
- **Public services** may be slow or rate-limited. Failures are shown as errors; distances are
  never estimated.
