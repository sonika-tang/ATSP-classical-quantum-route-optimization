import { describe, expect, it } from 'vitest';
import { bruteResult, groverResult, qaoaResult, run } from '../test/fixtures.js';
import { comparisonRows, gapPercent, kpis } from './evaluation.js';

const results = {
  brute_force: { result: bruteResult, run: run({ steps: {} }) },
  qaoa: { result: qaoaResult, run: run({ steps: {} }) },
};
const row = (rows, key) => rows.find((r) => r.key === key);

describe('comparison metrics', () => {
  const rows = comparisonRows(results, { brute_force: true, qaoa: true, grover: false });

  it('shows N/A where a metric does not apply, never 0', () => {
    expect(row(rows, 'valid_rate').cells.brute_force).toMatchObject({ text: 'N/A', na: true });
    expect(row(rows, 'success_probability').cells.qaoa.text).toBe('N/A');
    expect(row(rows, 'optimal_frequency').cells.brute_force.text).toBe('N/A');
  });

  it('marks an unavailable algorithm instead of inventing values', () => {
    for (const r of rows) expect(r.cells.grover).toMatchObject({ text: 'Unavailable', unavailable: true });
  });

  it('uses each algorithm’s own measurements', () => {
    expect(row(rows, 'distance').cells.qaoa.value).toBe(33.3);
    expect(row(rows, 'valid_rate').cells.qaoa.text).toBe('3.0%');
    expect(row(rows, 'gap').cells.brute_force.text).toBe('0% (reference)');
  });

  it('computes the gap against Brute Force on the same matrix', () => {
    expect(gapPercent('qaoa', results)).toBeCloseTo(((33.3 - 32.6) / 32.6) * 100, 9);
    const noRoute = { ...results, qaoa: { ...results.qaoa, result: { ...qaoaResult, route: null, distance_km: null } } };
    expect(gapPercent('qaoa', noRoute)).toBeNull();
    expect(row(comparisonRows(noRoute), 'distance').cells.qaoa.text).toBe('No valid tour sampled');
  });

  it('labels the penalized energy as an energy, separate from distance', () => {
    const energy = row(comparisonRows(results), 'energy');
    expect(energy.cells.qaoa.value).toBe(120.5);
    expect(energy.note).toMatch(/Not a distance/);
    expect(energy.cells.brute_force.text).toBe('N/A');
  });

  it('says "Not run" for an available algorithm without a result', () => {
    const only = comparisonRows({ brute_force: results.brute_force }, { qaoa: true });
    expect(row(only, 'distance').cells.qaoa).toMatchObject({ text: 'Not run', missing: true });
  });
});

describe('comparison metrics with Grover available', () => {
  const withGrover = { ...results, grover: { result: groverResult, run: run({ steps: {} }) } };
  const rows = comparisonRows(withGrover, { brute_force: true, qaoa: true, grover: true });

  it('shows Grover’s own measurements, formatted', () => {
    expect(row(rows, 'distance').cells.grover).toEqual({ text: '32.60 km', value: 32.6 });
    expect(row(rows, 'success_probability').cells.grover.text).toBe('98.1%');
    expect(row(rows, 'theory_success').cells.grover.text).toBe('98.3%');
    expect(row(rows, 'valid_rate').cells.grover.text).toBe('100.0%');
    expect(row(rows, 'gap').cells.grover.text).toBe('0.00%');
    expect(row(rows, 'shots').cells.grover.text).toBe((4096).toLocaleString());
  });

  it('reports threshold, marked tours, iterations and simulator from the result', () => {
    expect(row(rows, 'threshold').cells.grover.text).toBe('32.600 km (auto: shortest tour)');
    expect(row(rows, 'marked').cells.grover.text).toBe('1 of 24');
    expect(row(rows, 'marked').note).toMatch(/brute-force preprocessing/);
    expect(row(rows, 'oracle_calls').cells.grover.text).toBe('3 (automatic)');
    expect(row(rows, 'simulator').cells.grover.text).toBe('aer (matrix product state)');
    expect(row(rows, 'qubits').cells.grover.text).toBe('26');
    expect(row(rows, 'gates').cells.grover.text).toBe('4210 (1830)');
  });

  it('keeps Grover-only rows N/A for the other algorithms and is never exact', () => {
    for (const key of ['marked', 'oracle_calls', 'theory_success', 'threshold']) {
      expect(row(rows, key).cells.brute_force.text).toBe('N/A');
      expect(row(rows, key).cells.qaoa.text).toBe('N/A');
    }
    expect(row(rows, 'guarantee').cells.grover.text).toMatch(/^Not guaranteed/);
  });

  it('handles a threshold below the optimum (no circuit run) without inventing values', () => {
    const none = {
      ...withGrover,
      grover: {
        ...withGrover.grover,
        result: { ...groverResult, route: null, distance_km: null, marked_tours: 0, iterations: null, shots: 0, threshold_km: 10, threshold_source: 'user' },
      },
    };
    const r = comparisonRows(none, { grover: true });
    expect(row(r, 'distance').cells.grover.text).toBe('No tour found');
    expect(row(r, 'oracle_calls').cells.grover.text).toBe('No circuit run');
    expect(row(r, 'threshold').cells.grover.text).toBe('10.000 km (user)');
    expect(gapPercent('grover', none)).toBeNull();
  });

  it('KPIs pick up the Grover success probability', () => {
    expect(kpis(withGrover).groverSuccess).toBeCloseTo(98.0957, 4);
  });
});

describe('KPIs', () => {
  it('picks the shortest and fastest among real results', () => {
    const k = kpis(results);
    expect(k.shortest).toEqual({ k: 'brute_force', v: 32.6 });
    expect(k.fastest.k).toBe('brute_force');
    expect(k.qaoaValidRate).toBeCloseTo(3.027, 3);
    expect(k.groverSuccess).toBeNull();
  });
});
