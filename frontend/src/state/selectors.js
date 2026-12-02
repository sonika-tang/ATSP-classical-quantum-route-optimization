// Derived data. Results are only ever combined when they belong to the SAME matrix snapshot.
import { ALGORITHM_KEYS, MAX_LOCATIONS, isTerminalRun } from '../lib/algorithms.js';
import { DEFAULT_OPTIMIZER, optimizerPayload, optionSchema, validateOptions } from '../lib/optimizerOptions.js';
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

/** UI settings -> the backend's RunConfig (only fields the backend accepts). The optimizer's
 * options are typed with the schema from GET /api/capabilities. */
export function buildRunConfig(config, capabilities = null) {
  const q = config.qaoa;
  const g = config.grover;
  const optimizer = q.optimizer || DEFAULT_OPTIMIZER;
  return {
    qaoa: {
      p: Number(q.p),
      restarts: Number(q.restarts),
      maxiter: Number(q.maxiter),
      shots: Number(q.shots),
      seed: blankToNull(q.seed),
      simulator: q.simulator,
      initialization: q.initialization,
      optimizer: optimizerPayload(optimizer, optionSchema(capabilities, optimizer), q.optimizerOptions?.[optimizer]),
      penalty: q.penaltyMode === 'custom' ? { mode: 'custom', value: blankToNull(q.penaltyValue) } : { mode: 'suggested' },
    },
    grover: {
      threshold_km: blankToNull(g.thresholdKm),
      iterations: blankToNull(g.iterations),
      shots: Number(g.shots),
      seed: blankToNull(g.seed),
    },
  };
}

/** {option: message} for invalid settings of the selected QAOA optimizer. */
export function qaoaOptimizerErrors(state) {
  const name = state.config.qaoa.optimizer || DEFAULT_OPTIMIZER;
  return validateOptions(name, optionSchema(state.capabilities.data, name), state.config.qaoa.optimizerOptions?.[name] ?? {});
}

export const geometryKey = (matrixId, route) => `${matrixId}:${route.join('-')}`;
