"""Fetch a directed road-distance matrix for the locations in data/locations.csv from the
OpenRouteService Matrix API (profile driving-car, metric distance, units km) and save it as
data/phnom_penh_matrix.csv + .meta.json (formats in data/README.md, checked by tests/test_data_files.py).

The API key is read from the ORS_API_KEY environment variable (never put it in code).
Note: ORS expects coordinates as [lon, lat], while locations.csv stores lat, lon."""
