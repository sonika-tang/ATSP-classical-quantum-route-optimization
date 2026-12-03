# Data files

One rule keeps everything consistent: **location `i` is the same place in every file.**

| Location `i` is...                       | in file                       |
|------------------------------------------|-------------------------------|
| row `i` (row 0 = fixed start)            | `locations.csv`               |
| row `i` **and** column `i`, same label   | every matrix CSV              |
| entry `i` of `"locations"`               | `phnom_penh_matrix.meta.json` |

| File                          | Status                                      | Path constant in `atsp.core` |
|-------------------------------|---------------------------------------------|------------------------------|
| `toy_matrix.csv`              | ready                                       | `TOY_MATRIX_PATH`            |
| `locations.csv`               | ready (5 locations)                         | `LOCATIONS_PATH`             |
| `phnom_penh_matrix.csv`       | ready (created by `python -m atsp.data_fetch`) | `PHNOM_PENH_MATRIX_PATH`  |
| `phnom_penh_matrix.meta.json` | ready (created by `python -m atsp.data_fetch`) | `PHNOM_PENH_META_PATH`    |

Always use the path constants, never typed file names. `tests/test_data_files.py` checks every rule
below. Its checks are skipped until a file exists and then run automatically.

`benchmark_instances/` holds the extra instances of QAOA benchmark v2, registered in
`atsp.experiments.benchmark_instances.INSTANCES` (I1 is `phnom_penh_matrix.csv` above):

| File | Instance | Created by |
|---|---|---|
| `I2_locations.csv`, `I3_locations.csv` | real, 5 locations each (same format as `locations.csv`; first row = start). **Written by hand** | you |
| `I2_real.csv` (+ `.meta.json`), `I3_real.csv` (+ `.meta.json`) | real OSRM road distances, © OpenStreetMap contributors (ODbL) | `python -m atsp.experiments.optimizer_simulator_benchmark_v2 instances fetch I2` (and `I3`) |
| `I4_synthetic_road_like.csv` (+ `.meta.json`) | synthetic, road-like asymmetric distances, seed 4001 | `… instances generate` |
| `I5_synthetic_near_tie.csv` (+ `.meta.json`) | synthetic, second-best tour within 1 % of the optimum, seed 5001 | `… instances generate` |

All use the matrix CSV format below. None is ever overwritten: generate/fetch refuse when the
file exists (generate only re-checks that the stored matrix equals the regenerated one).
`… instances status` validates all five.

## Formats

### `locations.csv`

```
name,lat,lon
```

- Exactly 5 rows. The first row is the fixed start.
- Names are unique and non-empty, and the file is UTF-8 (Khmer names are fine).
- `lat`, `lon` are WGS84 decimal degrees, **latitude first**. OSRM wants `lon,lat`,
  so swap them only when building the request URL.
- Each point must be close to a drivable road. If OSRM cannot route to it, `data_fetch.py` stops
  and asks you to move that point closer to a road.

### Matrix CSV (`toy_matrix.csv` and `phnom_penh_matrix.csv`)

```
from/to,A,B,C,D
A,0,2,5,4
...
```

- The top-left cell is `from/to`. Row labels equal column labels, in the same order.
- Row = from, column = to. Numbers only, diagonal 0, all other entries > 0.
- In the real matrix the labels are the `name`s from `locations.csv`, the distances are road distances
  in **km** rounded to 3 decimals (1 m), and at least one pair has `d[i][j] != d[j][i]`.
- `atsp.core.load_matrix` rejects a wrong shape, empty cells, a non-zero diagonal and mismatched labels.

### `phnom_penh_matrix.meta.json`

```json
{
  "source": "OSRM demo server, OpenStreetMap data",
  "attribution": "© OpenStreetMap contributors",
  "request_url": "https://router.project-osrm.org/table/v1/driving/{coordinates}?annotations=distance",
  "fetched_at": "2026-11-26T10:30:00+07:00",
  "profile": "driving",
  "metric": "distance",
  "units": "km",
  "locations": [{"name": "...", "lat": 11.56, "lon": 104.92}]
}
```

`"locations"` is a copy of `locations.csv` at fetch time, in the same order, so a stale matrix is
detected. If you edit `locations.csv`, re-run `python -m atsp.data_fetch`.

Licence: the distances are derived from OpenStreetMap data, © OpenStreetMap contributors, available
under the Open Database License (ODbL). They may be stored in this repo; keep the attribution above
and repeat it in the report.

## `toy_matrix.csv`: the 4-location toy problem

| from \ to | A (0) | B (1) | C (2) | D (3) |
|-----------|-------|-------|-------|-------|
| **A (0)** | 0     | 2     | 5     | 4     |
| **B (1)** | 3     | 0     | 3     | 6     |
| **C (2)** | 4     | 2     | 0     | 2     |
| **D (3)** | 3     | 5     | 4     | 0     |

Asymmetric: A→B = 2 but B→A = 3. The numbers have no unit; it is a hand-made example.

All 3! = 6 tours (the answer key for every solver):

| Tour      | Route     | Cost                    |
|-----------|-----------|-------------------------|
| (1, 2, 3) | A→B→C→D→A | **10** (unique optimum) |
| (3, 2, 1) | A→D→C→B→A | 13                      |
| (2, 3, 1) | A→C→D→B→A | 15                      |
| (1, 3, 2) | A→B→D→C→A | 16                      |
| (2, 1, 3) | A→C→B→D→A | 16                      |
| (3, 1, 2) | A→D→B→C→A | 16                      |

(1, 2, 3) and (3, 2, 1) are the same cities in opposite directions but cost 10 vs 13.
Grover thresholds: K = 10 marks 1 tour, K = 13 marks 2, K = 15 marks 3.
