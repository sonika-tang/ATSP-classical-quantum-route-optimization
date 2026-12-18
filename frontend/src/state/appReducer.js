// Application state as one pure reducer (easy to test, no React needed).
//
// Rules enforced here (the backend enforces them again):
// - at most MAX_LOCATIONS distinct locations (by id and by coordinates);
// - the start is always one of the selected locations;
// - any change to the locations or the start invalidates the distance matrix, and a matrix
//   response for an outdated selection is ignored;
// - results are tied to the matrix_id they were computed on (see selectors.js).
import { MAX_LOCATIONS } from '../lib/algorithms.js';

export const QAOA_DEFAULTS = {
  p: 2,
  restarts: 1,
  maxiter: 1000, // circuit-execution budget per restart (backend QaoaConfig.maxiter)
  shots: 4096, // final measurement only
  seed: '',
  penaltyMode: 'suggested',
  penaltyValue: '',
  // Defaults = the benchmark-v2 deployment profile. No optimizer / gradient / simulator /
  // initialization: the backend fixes them (deployment selection)
  // and reports them in GET /api/capabilities -> algorithms.qaoa.fixed_configuration.
};
// Grover (backend GroverConfig): empty threshold = the backend's shortest-tour K; automatic
// iterations = the backend's optimal count for the marked tours; 4,096 shots as in the backend.
export const GROVER_DEFAULTS = { thresholdKm: '', iterationsMode: 'auto', iterations: '', shots: 4096, seed: '' };
export const GROVER_MAX_ITERATIONS = 10; // backend schemas.GROVER_MAX_ITERATIONS (fallback if capabilities lack it)

// Polling a run: after this many failed polls in a row a run_not_found run is resubmitted
// (the API server restarted and lost it), and after LOST_AFTER_POLL_FAILURES any run is marked failed.
export const RESUBMIT_AFTER_POLL_FAILURES = 3;
export const LOST_AFTER_POLL_FAILURES = 5;

export const MAX_LOCATIONS_MESSAGE = `Maximum of ${MAX_LOCATIONS} locations. Remove or replace one first.`;
const MATRIX_INVALIDATED = 'Locations or start changed. Generate the distance matrix again.';

export const initialState = {
  capabilities: { status: 'loading', data: null, error: null },
  trip: { locations: [], startId: null, replacingId: null, notice: null },
  search: { status: 'idle', query: '', results: [], error: null, cached: false },
  matrix: { status: 'idle', data: null, error: null, signature: null, note: null },
  runs: { byId: {}, order: [], starting: false, startError: null },
  geometry: {},
  ui: { view: 'brute_force', selectedAlgorithm: 'brute_force' },
  config: { qaoa: QAOA_DEFAULTS, grover: GROVER_DEFAULTS },
};

/** Identifies a selection: the start plus every location id and position, in order. */
export function tripSignature(trip) {
  if (!trip.locations.length) return '';
  const places = trip.locations
    .map((l) => `${l.id}@${l.lat.toFixed(6)},${l.lng.toFixed(6)}`)
    .join(';');
  return `${trip.startId}|${places}`;
}

const sameSpot = (a, b) => Math.abs(a.lat - b.lat) < 1e-6 && Math.abs(a.lng - b.lng) < 1e-6;

function notice(kind, text) {
  return { kind, text, at: Date.now() };
}

/** Apply a new trip and invalidate a matrix built for a different selection. */
function withTrip(state, trip) {
  const signature = tripSignature(trip);
  const { matrix } = state;
  const stale = matrix.signature !== null && matrix.signature !== signature;
  return {
    ...state,
    trip,
    matrix: stale
      ? { status: 'idle', data: null, error: null, signature: null, note: MATRIX_INVALIDATED }
      : matrix,
  };
}

function addOrReplace(state, location) {
  const { trip } = state;
  const replacing = trip.replacingId;
  const others = trip.locations.filter((l) => l.id !== replacing);
  const duplicate = others.find((l) => l.id === location.id || sameSpot(l, location));
  if (duplicate) {
    return { ...state, trip: { ...trip, notice: notice('error', `${duplicate.name} is already selected.`) } };
  }
  if (replacing) {
    const locations = trip.locations.map((l) => (l.id === replacing ? location : l));
    const startId = trip.startId === replacing ? location.id : trip.startId;
    const old = trip.locations.find((l) => l.id === replacing);
    return withTrip(state, {
      ...trip,
      locations,
      startId,
      replacingId: null,
      notice: notice('ok', `Replaced ${old?.name ?? 'location'} with ${location.name}.`),
    });
  }
  if (trip.locations.length >= MAX_LOCATIONS) {
    return { ...state, trip: { ...trip, notice: notice('error', MAX_LOCATIONS_MESSAGE) } };
  }
  return withTrip(state, {
    ...trip,
    locations: [...trip.locations, location],
    startId: trip.startId ?? location.id,
    notice: null,
  });
}

export function appReducer(state, action) {
  switch (action.type) {
    case 'CAPABILITIES_LOADED':
      return { ...state, capabilities: { status: 'ready', data: action.data, error: null } };
    case 'CAPABILITIES_FAILED':
      return { ...state, capabilities: { status: 'error', data: null, error: action.error } };

    // ------------------------------------------------------------------ trip
    case 'ADD_LOCATION':
      return addOrReplace(state, action.location);
    case 'REMOVE_LOCATION': {
      const { trip } = state;
      const locations = trip.locations.filter((l) => l.id !== action.id);
      if (locations.length === trip.locations.length) return state;
      const startId = trip.startId === action.id ? (locations[0]?.id ?? null) : trip.startId;
      return withTrip(state, {
        ...trip,
        locations,
        startId,
        replacingId: trip.replacingId === action.id ? null : trip.replacingId,
        notice: null,
      });
    }
    case 'START_REPLACE':
      if (!state.trip.locations.some((l) => l.id === action.id)) return state;
      return { ...state, trip: { ...state.trip, replacingId: action.id, notice: null } };
    case 'CANCEL_REPLACE':
      return { ...state, trip: { ...state.trip, replacingId: null } };
    case 'SET_START':
      if (!state.trip.locations.some((l) => l.id === action.id)) return state;
      return withTrip(state, { ...state.trip, startId: action.id, notice: null });
    case 'RENAME_LOCATION': {
      const name = String(action.name ?? '').trim();
      if (!name) return state;
      // Names are labels only: distances do not change, so the matrix stays valid.
      const locations = state.trip.locations.map((l) => (l.id === action.id ? { ...l, name } : l));
      return { ...state, trip: { ...state.trip, locations } };
    }
    case 'SHOW_NOTICE':
      return { ...state, trip: { ...state.trip, notice: notice(action.kind, action.text) } };
    case 'DISMISS_NOTICE':
      return { ...state, trip: { ...state.trip, notice: null } };

    // ---------------------------------------------------------------- search
    case 'SEARCH_STARTED':
      return { ...state, search: { ...state.search, status: 'loading', query: action.query, error: null } };
    case 'SEARCH_SUCCEEDED':
      if (action.query !== state.search.query) return state;
      return {
        ...state,
        search: { status: 'ready', query: action.query, results: action.results, error: null, cached: action.cached },
      };
    case 'SEARCH_FAILED':
      if (action.query !== state.search.query) return state;
      return { ...state, search: { ...state.search, status: 'error', results: [], error: action.error } };
    case 'SEARCH_CLEARED':
      return { ...state, search: initialState.search };

    // ---------------------------------------------------------------- matrix
    case 'MATRIX_REQUESTED':
      return { ...state, matrix: { status: 'loading', data: null, error: null, signature: action.signature, note: null } };
    case 'MATRIX_SUCCEEDED':
      if (action.signature !== tripSignature(state.trip)) return state; // selection changed meanwhile
      return { ...state, matrix: { status: 'ready', data: action.data, error: null, signature: action.signature, note: null } };
    case 'MATRIX_FAILED':
      if (action.signature !== tripSignature(state.trip)) return state;
      return { ...state, matrix: { status: 'error', data: null, error: action.error, signature: null, note: null } };

    // ------------------------------------------------------------------ runs
    case 'RUN_STARTING':
      return { ...state, runs: { ...state.runs, starting: true, startError: null } };
    case 'RUN_START_FAILED':
      return { ...state, runs: { ...state.runs, starting: false, startError: action.error } };
    case 'RUN_UPDATED': {
      const run = action.run;
      const known = Boolean(state.runs.byId[run.run_id]);
      return {
        ...state,
        runs: {
          ...state.runs,
          starting: known ? state.runs.starting : false,
          byId: { ...state.runs.byId, [run.run_id]: { ...run, pollFailures: 0 } },
          order: known ? state.runs.order : [run.run_id, ...state.runs.order],
        },
        ui: known || !run.algorithms?.length ? state.ui : { ...state.ui, view: run.algorithms.length > 1 ? 'compare' : run.algorithms[0] },
      };
    }
    case 'RUN_POLL_FAILED': {
      const run = state.runs.byId[action.runId];
      if (!run) return state;
      const pollFailures = (run.pollFailures ?? 0) + 1;
      const lost = pollFailures >= LOST_AFTER_POLL_FAILURES;
      return {
        ...state,
        runs: {
          ...state.runs,
          byId: {
            ...state.runs.byId,
            [action.runId]: {
              ...run,
              pollFailures,
              ...(lost ? { status: 'failed', localError: `Lost contact with the backend: ${action.error.message}` } : {}),
            },
          },
        },
      };
    }

    // -------------------------------------------------------------- geometry
    case 'GEOMETRY_REQUESTED':
      return { ...state, geometry: { ...state.geometry, [action.key]: { status: 'loading' } } };
    case 'GEOMETRY_SUCCEEDED':
      return { ...state, geometry: { ...state.geometry, [action.key]: { status: 'ready', data: action.data } } };
    case 'GEOMETRY_FAILED':
      return { ...state, geometry: { ...state.geometry, [action.key]: { status: 'error', error: action.error } } };

    // -------------------------------------------------------------- settings
    case 'SET_VIEW':
      return { ...state, ui: { ...state.ui, view: action.view } };
    case 'SELECT_ALGORITHM':
      return { ...state, ui: { ...state.ui, selectedAlgorithm: action.algorithm } };
    case 'SET_CONFIG':
      return {
        ...state,
        config: { ...state.config, [action.algorithm]: { ...state.config[action.algorithm], ...action.patch } },
      };
    case 'RESET_CONFIG':
      return { ...state, config: initialState.config };
    default:
      return state;
  }
}
