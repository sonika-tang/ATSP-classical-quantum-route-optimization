import { describe, expect, it } from 'vitest';
import { bruteResult, qaoaResult, run } from '../test/fixtures.js';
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

describe('KPIs', () => {
  it('picks the shortest and fastest among real results', () => {
    const k = kpis(results);
    expect(k.shortest).toEqual({ k: 'brute_force', v: 32.6 });
    expect(k.fastest.k).toBe('brute_force');
    expect(k.qaoaValidRate).toBeCloseTo(3.027, 3);
    expect(k.groverSuccess).toBeNull();
  });
});
