// @vitest-environment jsdom
import { act, renderHook, waitFor } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import { ApiError } from '../api/client.js';
import { bruteResult, capabilities, matrix, places, qaoaResult, run } from '../test/fixtures.js';
import { AppStateProvider, useAppState } from './AppState.jsx';
import { GROVER_DEFAULTS } from './appReducer.js';
import { buildRunConfig, currentMatrix, currentResults, resultsForMatrix } from './selectors.js';

function fakeApi(overrides = {}) {
  return {
    capabilities: vi.fn(async () => capabilities),
    createMatrix: vi.fn(async () => matrix),
    createRun: vi.fn(async (matrixId, algorithms) =>
      run({ id: 'run_1', matrixId, status: 'queued', steps: Object.fromEntries(algorithms.map((k) => [k, { status: 'queued' }])) }),
    ),
    getRun: vi.fn(async () =>
      run({
        id: 'run_1',
        steps: { brute_force: { status: 'succeeded', result: bruteResult }, qaoa: { status: 'succeeded', result: qaoaResult } },
      }),
    ),
    routeGeometry: vi.fn(async (matrixId, route) => ({ matrix_id: matrixId, route, coordinates: [[11.6, 104.9], [11.5, 104.9]] })),
    searchLocations: vi.fn(async () => ({ results: places, cached: false })),
    ...overrides,
  };
}

function setup(api = fakeApi()) {
  const wrapper = ({ children }) => <AppStateProvider api={api}>{children}</AppStateProvider>;
  return { api, ...renderHook(() => useAppState(), { wrapper }) };
}

async function selectFiveAndGenerate(result) {
  act(() => {
    for (const p of places.slice(0, 5)) result.current.dispatch({ type: 'ADD_LOCATION', location: p });
  });
  await act(() => result.current.actions.generateMatrix());
}

describe('end-to-end state flow (fake API)', () => {
  it('compare-all runs every algorithm on ONE matrix id and polls until done', async () => {
    const { api, result } = setup();
    await selectFiveAndGenerate(result);
    expect(api.createMatrix).toHaveBeenCalledWith(places.slice(0, 5), places[0].id);
    expect(currentMatrix(result.current.state).matrix_id).toBe('mx_abc');

    await act(() => result.current.actions.startRun(['brute_force', 'qaoa']));
    const [matrixId, algorithms, config] = api.createRun.mock.calls[0];
    expect(matrixId).toBe('mx_abc');
    expect(algorithms).toEqual(['brute_force', 'qaoa']);
    expect(config.qaoa).toMatchObject({ p: 2, restarts: 1, maxiter: 1000, shots: 4096, penalty: { mode: 'suggested' } });
    // optimizer / simulator / initialization are fixed by the backend and never sent
    expect(config.qaoa).not.toHaveProperty('optimizer');
    expect(config.qaoa).not.toHaveProperty('simulator');
    expect(config.qaoa).not.toHaveProperty('initialization');

    await waitFor(() => expect(result.current.state.runs.byId.run_1.status).toBe('succeeded'), { timeout: 4000 });
    const results = currentResults(result.current.state);
    expect(results.brute_force.result.distance_km).toBe(32.6);
    expect(results.qaoa.result.simulator.simulator).toBe('reference');
    expect(result.current.state.ui.view).toBe('compare');
    // road geometry is requested for each route returned
    await waitFor(() => expect(api.routeGeometry).toHaveBeenCalledTimes(2));
  });

  it('reports a failed run start (e.g. incomplete matrix) without crashing', async () => {
    const api = fakeApi({
      createRun: vi.fn(async () => {
        throw new ApiError(409, 'matrix_incomplete', 'This matrix has unreachable location pairs');
      }),
    });
    const { result } = setup(api);
    await selectFiveAndGenerate(result);
    await act(() => result.current.actions.startRun(['brute_force']));
    expect(result.current.state.runs.startError.code).toBe('matrix_incomplete');
    expect(result.current.state.runs.starting).toBe(false);
  });

  it('shows per-algorithm failures reported by the job', async () => {
    const api = fakeApi({
      getRun: vi.fn(async () =>
        run({
          id: 'run_1',
          status: 'completed_with_errors',
          steps: {
            brute_force: { status: 'succeeded', result: bruteResult },
            qaoa: { status: 'failed', error: 'RuntimeError: simulator crashed' },
          },
        }),
      ),
    });
    const { result } = setup(api);
    await selectFiveAndGenerate(result);
    await act(() => result.current.actions.startRun(['brute_force', 'qaoa']));
    await waitFor(() => expect(result.current.state.runs.byId.run_1.status).toBe('completed_with_errors'), { timeout: 4000 });
    const results = currentResults(result.current.state);
    expect(results.brute_force).toBeDefined();
    expect(results.qaoa).toBeUndefined(); // a failed step is never shown as a result
  });

  it('reports a matrix error from the backend', async () => {
    const api = fakeApi({
      createMatrix: vi.fn(async () => {
        throw new ApiError(502, 'provider_error', 'OSRM returned HTTP 500');
      }),
    });
    const { result } = setup(api);
    await selectFiveAndGenerate(result);
    expect(result.current.state.matrix.status).toBe('error');
    expect(result.current.state.matrix.error.message).toMatch(/OSRM/);
  });
});

describe('selectors', () => {
  it('only combines results from the same matrix snapshot', () => {
    const state = {
      runs: {
        order: ['new', 'old'],
        byId: {
          new: run({ id: 'new', matrixId: 'mx_b', steps: { qaoa: { status: 'succeeded', result: qaoaResult } } }),
          old: run({ id: 'old', matrixId: 'mx_a', steps: { brute_force: { status: 'succeeded', result: bruteResult } } }),
        },
      },
    };
    expect(Object.keys(resultsForMatrix(state, 'mx_a'))).toEqual(['brute_force']);
    expect(Object.keys(resultsForMatrix(state, 'mx_b'))).toEqual(['qaoa']);
    expect(resultsForMatrix(state, undefined)).toEqual({});
  });

  it('builds a backend RunConfig with only supported fields', () => {
    const config = buildRunConfig({
      qaoa: { p: '2', restarts: '1', maxiter: '80', shots: '2048', seed: '', penaltyMode: 'custom', penaltyValue: '40' },
      grover: { thresholdKm: '', iterations: '', shots: '1024', seed: '5' },
    });
    expect(config.qaoa).toEqual({
      p: 2,
      restarts: 1,
      maxiter: 80,
      shots: 2048,
      seed: null,
      penalty: { mode: 'custom', value: 40 },
    });
    expect(config.grover).toEqual({ threshold_km: null, iterations: null, shots: 1024, seed: 5 });
  });

  it('never sends an optimizer, simulator or initialization, even from stale state', () => {
    const config = buildRunConfig({
      qaoa: {
        p: 1, restarts: 1, maxiter: 500, shots: 1024, seed: '', penaltyMode: 'suggested', penaltyValue: '',
        // settings an older version of the app may have kept in memory
        simulator: 'reference', initialization: 'layerwise', optimizer: 'ADAM', optimizerOptions: { ADAM: { learning_rate: '0.1' } },
      },
      grover: { thresholdKm: '', iterations: '', shots: 1024, seed: '' },
    });
    expect(Object.keys(config.qaoa).sort()).toEqual(['maxiter', 'p', 'penalty', 'restarts', 'seed', 'shots']);
  });
});

describe('Grover run configuration', () => {
  const qaoa = { p: 1, restarts: 1, maxiter: 500, shots: 1024, seed: '', penaltyMode: 'suggested', penaltyValue: '' };
  const grover = (patch) => buildRunConfig({ qaoa, grover: { ...GROVER_DEFAULTS, ...patch } }).grover;

  it('defaults to 4,096 shots, automatic K and automatic iterations', () => {
    expect(GROVER_DEFAULTS.shots).toBe(4096);
    expect(GROVER_DEFAULTS.iterationsMode).toBe('auto');
    expect(grover({})).toEqual({ threshold_km: null, iterations: null, shots: 4096, seed: null });
  });

  it('sends exactly the backend GroverConfig fields', () => {
    expect(Object.keys(grover({ thresholdKm: '35', iterationsMode: 'manual', iterations: '2', seed: '3' })).sort()).toEqual([
      'iterations',
      'seed',
      'shots',
      'threshold_km',
    ]);
  });

  it('sends manual iterations only in manual mode', () => {
    expect(grover({ iterationsMode: 'manual', iterations: '2' }).iterations).toBe(2);
    expect(grover({ iterationsMode: 'manual', iterations: '0' }).iterations).toBe(0);
    expect(grover({ iterationsMode: 'auto', iterations: '5' }).iterations).toBeNull();
    expect(grover({ iterationsMode: 'manual', iterations: '' }).iterations).toBeNull();
  });

  it('treats a blank threshold and seed as null and numbers as numbers', () => {
    expect(grover({ thresholdKm: '' }).threshold_km).toBeNull();
    expect(grover({ thresholdKm: '34.25' }).threshold_km).toBe(34.25);
    expect(grover({ seed: '' }).seed).toBeNull();
    expect(grover({ seed: '0' }).seed).toBe(0);
    expect(grover({ seed: '42' }).seed).toBe(42);
    expect(grover({ shots: '2048' }).shots).toBe(2048);
  });

  it('starts from the Grover defaults and sends them with a Grover run', async () => {
    const { api, result } = setup();
    expect(result.current.state.config.grover).toEqual(GROVER_DEFAULTS);
    await selectFiveAndGenerate(result);
    await act(() => result.current.actions.startRun(['grover']));
    const [, algorithms, config] = api.createRun.mock.calls[0];
    expect(algorithms).toEqual(['grover']);
    expect(config.grover).toEqual({ threshold_km: null, iterations: null, shots: 4096, seed: null });
  });
});
