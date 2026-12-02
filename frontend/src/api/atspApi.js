// One function per backend endpoint (src/atsp/api/app.py). Components and state code use only
// these functions, never fetch() directly.
import { request } from './client.js';

const toLocation = ({ id, name, lat, lng }) => ({ id, name, lat, lng });

export const atspApi = {
  health: (options) => request('GET', '/api/health', undefined, options),
  capabilities: (options) => request('GET', '/api/capabilities', undefined, options),

  searchLocations: (query, limit = 5, options) =>
    request('POST', '/api/locations/search', { query, limit }, options),

  createMatrix: (locations, startId, options) =>
    request(
      'POST',
      '/api/distance-matrices',
      { locations: locations.map(toLocation), start_id: startId },
      options,
    ),
  getMatrix: (matrixId, options) =>
    request('GET', `/api/distance-matrices/${encodeURIComponent(matrixId)}`, undefined, options),

  createRun: (matrixId, algorithms, config, options) =>
    request('POST', '/api/optimization-runs', { matrix_id: matrixId, algorithms, config }, options),
  getRun: (runId, options) =>
    request('GET', `/api/optimization-runs/${encodeURIComponent(runId)}`, undefined, options),
  listRuns: (options) => request('GET', '/api/optimization-runs', undefined, options),

  routeGeometry: (matrixId, route, options) =>
    request('POST', '/api/routes/geometry', { matrix_id: matrixId, route }, options),
};
