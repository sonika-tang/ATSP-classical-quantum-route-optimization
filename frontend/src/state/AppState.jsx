// React wiring around appReducer: async actions that call the API service layer, polling of
// running optimization jobs, and road-geometry requests for displayed routes.
import { createContext, useCallback, useContext, useEffect, useMemo, useReducer, useRef, useState } from 'react';
import { atspApi } from '../api/atspApi.js';
import { ALGORITHM_KEYS, isTerminalRun } from '../lib/algorithms.js';
import { appReducer, initialState, tripSignature } from './appReducer.js';
import { buildRunConfig, currentMatrix, currentResults, geometryKey } from './selectors.js';

const AppStateContext = createContext(null);
const POLL_MS = 1000;

export function AppStateProvider({ children, api = atspApi }) {
  const [state, dispatch] = useReducer(appReducer, initialState);
  const [toast, setToast] = useState(null);
  const stateRef = useRef(state);
  stateRef.current = state;

  const notify = useCallback((text) => setToast({ text, at: Date.now() }), []);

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
        const matrix = currentMatrix(current);
        if (!matrix) return;
        dispatch({ type: 'RUN_STARTING' });
        try {
          const run = await api.createRun(
            matrix.matrix_id,
            algorithms,
            buildRunConfig(current.config, current.capabilities.data),
          );
          dispatch({ type: 'RUN_UPDATED', run });
        } catch (error) {
          dispatch({ type: 'RUN_START_FAILED', error });
        }
      },
    }),
    [api, notify],
  );

  // Poll every unfinished run until it reaches a terminal status.
  const pending = state.runs.order.filter((id) => !isTerminalRun(state.runs.byId[id]));
  const pendingKey = pending.join(',');
  useEffect(() => {
    if (!pendingKey) return undefined;
    let busy = false;
    const timer = setInterval(async () => {
      if (busy) return;
      busy = true;
      await Promise.all(
        pendingKey.split(',').map(async (runId) => {
          try {
            const run = await api.getRun(runId);
            dispatch({ type: 'RUN_UPDATED', run });
            if (isTerminalRun(run)) {
              setToast({
                text: run.status === 'succeeded' ? 'Run finished.' : `Run ${run.status.replaceAll('_', ' ')}.`,
                at: Date.now(),
              });
            }
          } catch (error) {
            dispatch({ type: 'RUN_POLL_FAILED', runId, error });
          }
        }),
      );
      busy = false;
    }, POLL_MS);
    return () => clearInterval(timer);
  }, [pendingKey, api]);

  // Road geometry for every route on the current matrix (cached per matrix and route).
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
        .catch((error) => dispatch({ type: 'GEOMETRY_FAILED', key, error }));
    }
  }, [wantedKey, api]);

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
