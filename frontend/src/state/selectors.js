// Derived data. Results are only ever combined when they belong to the SAME matrix snapshot.
import { ALGORITHM_KEYS, MAX_LOCATIONS, isTerminalRun } from '../lib/algorithms.js';
import { tripSignature } from './appReducer.js';

export const currentMatrix = (state) =>
  state.matrix.status === 'ready' && state.matrix.signature === tripSignature(state.trip)
    ? state.matrix.data
    : null;

export const canGenerateMatrix = (state) =>
  state.trip.locations.length === MAX_LOCATIONS &&
  state.trip.locations.some((l) => l.id === state.trip.startId) &&
  state.matrix.status !== 'loading';

export const runsInOrder = (state) => state.runs.order.map((id) => state.runs.byId[id]).filter(Boolean);

export const activeRun = (state) => runsInOrder(state).find((run) => !isTerminalRun(run)) ?? null;

/**
 * Latest successful result per algorithm for one matrix snapshot:
 * { brute_force: {result, run, step} | undefined, qaoa: ..., grover: ... }.
 */
export function resultsForMatrix(state, matrixId) {
  const out = {};
  if (!matrixId) return out;
  for (const run of runsInOrder(state)) {
    if (run.matrix_id !== matrixId) continue;
    for (const key of ALGORITHM_KEYS) {
      const step = run.steps?.[key];
      if (!out[key] && step?.status === 'succeeded' && step.result) out[key] = { result: step.result, run, step };
    }
  }
  return out;
}

export const currentResults = (state) => resultsForMatrix(state, currentMatrix(state)?.matrix_id);

export const algorithmAvailable = (state, key) => Boolean(state.capabilities.data?.algorithms?.[key]?.available);

const blankToNull = (v) => (v === '' || v === null || v === undefined ? null : Number(v));

/** UI settings -> the backend's RunConfig (only fields the backend accepts). The QAOA
 * optimizer, simulator and initialization are fixed by the backend and never sent. */
export function buildRunConfig(config) {
  const q = config.qaoa;
  const g = config.grover;
  return {
    qaoa: {
      p: Number(q.p),
      restarts: Number(q.restarts),
      maxiter: Number(q.maxiter),
      shots: Number(q.shots),
      seed: blankToNull(q.seed),
      penalty: q.penaltyMode === 'custom' ? { mode: 'custom', value: blankToNull(q.penaltyValue) } : { mode: 'suggested' },
    },
    // Exactly the backend GroverConfig fields: null threshold = shortest tour (auto), null
    // iterations = automatic optimal count. Manual iterations are sent only in manual mode.
    grover: {
      threshold_km: blankToNull(g.thresholdKm),
      iterations: groverIterationsMode(g) === 'manual' ? blankToNull(g.iterations) : null,
      shots: Number(g.shots),
      seed: blankToNull(g.seed),
    },
  };
}

/** 'auto' or 'manual'. Older state without iterationsMode is manual only if it has a value. */
export function groverIterationsMode(g) {
  if (g.iterationsMode === 'auto' || g.iterationsMode === 'manual') return g.iterationsMode;
  return blankToNull(g.iterations) === null ? 'auto' : 'manual';
}

/** The benchmark-selected QAOA configuration the backend always uses (read-only), or null. */
export const qaoaFixedConfiguration = (state) => state.capabilities.data?.algorithms?.qaoa?.fixed_configuration ?? null;

export const geometryKey = (matrixId, route) => `${matrixId}:${route.join('-')}`;
