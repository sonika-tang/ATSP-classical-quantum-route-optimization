// React wiring around appReducer: async actions that call the API service layer, polling of
// running optimization jobs, and road-geometry requests for displayed routes.
import { createContext, useCallback, useContext, useEffect, useMemo, useReducer, useRef, useState } from 'react';
import { atspApi } from '../api/atspApi.js';
import { ALGORITHM_KEYS, ALGORITHMS, isTerminalRun } from '../lib/algorithms.js';
import { appReducer, initialState, RESUBMIT_AFTER_POLL_FAILURES, tripSignature } from './appReducer.js';
import { buildRunConfig, currentMatrix, currentResults, geometryKey } from './selectors.js';

const AppStateContext = createContext(null);
const POLL_MS = 1000;

export function AppStateProvider({ children, api = atspApi }) {
  const [state, dispatch] = useReducer(appReducer, initialState);
  const [toast, setToast] = useState(null);
  const stateRef = useRef(state);
  stateRef.current = state;

  const notify = useCallback((text) => setToast({ text, at: Date.now() }), []);

  // The backend keeps matrices in memory only, so a matrix id disappears when the API server
  // restarts. Build the matrix again for the current trip and return the backend's answer.
  const recreateMatrix = useCallback(async () => {
    const { trip } = stateRef.current;
    const signature = tripSignature(trip);
    const data = await api.createMatrix(trip.locations, trip.startId);
    dispatch({ type: 'MATRIX_SUCCEEDED', signature, data });
    return data;
  }, [api]);

  // Capabilities once at start: which algorithms and parameters the backend supports.
  useEffect(() => {
    let alive = true;
    api
      .capabilities()
      .then((data) => alive && dispatch({ type: 'CAPABILITIES_LOADED', data }))
      .catch((error) => alive && dispatch({ type: 'CAPABILITIES_FAILED', error }));
    return () => {
      alive = false;
    };
  }, [api]);

  const actions = useMemo(
    () => ({
      async search(query) {
        const q = query.trim();
        if (q.length < 2) return;
        dispatch({ type: 'SEARCH_STARTED', query: q });
        try {
          const data = await api.searchLocations(q);
          dispatch({ type: 'SEARCH_SUCCEEDED', query: q, results: data.results, cached: data.cached });
        } catch (error) {
          dispatch({ type: 'SEARCH_FAILED', query: q, error });
        }
      },

      async generateMatrix() {
        const { trip } = stateRef.current;
        const signature = tripSignature(trip);
        dispatch({ type: 'MATRIX_REQUESTED', signature });
        try {
          const data = await api.createMatrix(trip.locations, trip.startId);
          dispatch({ type: 'MATRIX_SUCCEEDED', signature, data });
          notify(data.complete ? 'Distance matrix ready.' : 'Some location pairs have no road route.');
        } catch (error) {
          dispatch({ type: 'MATRIX_FAILED', signature, error });
        }
      },

      async startRun(algorithms) {
        const current = stateRef.current;
        if (!currentMatrix(current)) return;
        dispatch({ type: 'RUN_STARTING' });
        const ordered = [...algorithms].sort((a, b) => ALGORITHM_KEYS.indexOf(a) - ALGORITHM_KEYS.indexOf(b));

        try {
          // Always re-create the matrix first: the backend may have restarted since "Generate".
          const matrix = await recreateMatrix();
          const run = await api.createRun(matrix.matrix_id, ordered, buildRunConfig(stateRef.current.config));
          dispatch({ type: 'RUN_UPDATED', run });
          if (!isTerminalRun(run)) {
            notify(`Running ${ordered.map((a) => ALGORITHMS[a]?.short ?? a).join(', ')}...`);
          }
        } catch (error) {
          dispatch({ type: 'RUN_START_FAILED', error });
        }
      },
    }),
    [api, notify, recreateMatrix],
  );

  // Poll every unfinished run until it reaches a terminal status.
  // If the run is lost (container restarted), re-create the matrix and re-submit.
  const pending = state.runs.order.filter((id) => !isTerminalRun(state.runs.byId[id]));
  const pendingKey = pending.join(',');
  useEffect(() => {
    if (!pendingKey) return undefined;
    let busy = false; // skip a tick while the previous poll is still waiting for the backend
    const timer = setInterval(async () => {
      if (busy) return;
      busy = true;
      try {
        await Promise.all(pendingKey.split(',').map(pollRun));
      } finally {
        busy = false;
      }
    }, POLL_MS);

    async function pollRun(runId) {
      try {
        const run = await api.getRun(runId);
        dispatch({ type: 'RUN_UPDATED', run });
        if (isTerminalRun(run)) {
          notify(run.status === 'succeeded' ? 'Run finished.' : `Run ${run.status.replaceAll('_', ' ')}.`);
        }
      } catch (error) {
        const current = stateRef.current;
        const oldRun = current.runs.byId[runId];
        const failures = (oldRun?.pollFailures ?? 0) + 1;
        if (error.code !== 'run_not_found' || failures < RESUBMIT_AFTER_POLL_FAILURES || !oldRun?.algorithms) {
          dispatch({ type: 'RUN_POLL_FAILED', runId, error });
          return;
        }
        try {
          const matrix = await recreateMatrix();
          const newRun = await api.createRun(matrix.matrix_id, oldRun.algorithms, buildRunConfig(current.config));
          dispatch({ type: 'RUN_UPDATED', run: newRun });
          notify('Server restarted — run resubmitted automatically.');
        } catch {
          // The resubmission failed too: count it as one more failed poll of the original run.
          dispatch({ type: 'RUN_POLL_FAILED', runId, error });
        }
      }
    }

    return () => clearInterval(timer);
  }, [pendingKey, api, notify, recreateMatrix]);

  // Road geometry for every route on the current matrix (cached per matrix and route).
  // If the matrix is gone (container restarted), re-create it and retry with the new id.
  const matrix = currentMatrix(state);
  const results = currentResults(state);
  const wanted = matrix
    ? ALGORITHM_KEYS.map((key) => results[key]?.result?.route)
        .filter(Boolean)
        .map((route) => geometryKey(matrix.matrix_id, route))
    : [];
  const wantedKey = [...new Set(wanted)].join('|');
  useEffect(() => {
    if (!wantedKey) return;
    for (const key of wantedKey.split('|')) {
      if (stateRef.current.geometry[key]) continue;
      const [matrixId, routeText] = key.split(':');
      const route = routeText.split('-').map(Number);
      dispatch({ type: 'GEOMETRY_REQUESTED', key });
      api
        .routeGeometry(matrixId, route)
        .then((data) => dispatch({ type: 'GEOMETRY_SUCCEEDED', key, data }))
        .catch(async (error) => {
          if (error.code === 'matrix_not_found') {
            try {
              const data = await recreateMatrix();
              const newKey = geometryKey(data.matrix_id, route);
              dispatch({ type: 'GEOMETRY_REQUESTED', key: newKey });
              const geo = await api.routeGeometry(data.matrix_id, route);
              dispatch({ type: 'GEOMETRY_SUCCEEDED', key: newKey, data: geo });
            } catch (retryError) {
              dispatch({ type: 'GEOMETRY_FAILED', key, error: retryError });
            }
          } else {
            dispatch({ type: 'GEOMETRY_FAILED', key, error });
          }
        });
    }
  }, [wantedKey, api, recreateMatrix]);

  const value = useMemo(
    () => ({ state, dispatch, actions, toast, notify }),
    [state, actions, toast, notify],
  );
  return <AppStateContext.Provider value={value}>{children}</AppStateContext.Provider>;
}

export function useAppState() {
  const value = useContext(AppStateContext);
  if (!value) throw new Error('useAppState must be used inside <AppStateProvider>.');
  return value;
}
