import { describe, expect, it } from 'vitest';
import { bruteResult, matrix, qaoaResult, run } from '../test/fixtures.js';
import { buildReport, toCsv, toJson, toMarkdown } from './exports.js';

const compare = run({
  id: 'run_cmp',
  steps: { brute_force: { status: 'succeeded', result: bruteResult }, qaoa: { status: 'succeeded', result: qaoaResult } },
});
const other = run({ id: 'run_old', matrixId: 'mx_old', steps: { brute_force: { status: 'succeeded', result: bruteResult } } });
const results = {
  brute_force: { result: bruteResult, run: compare },
  qaoa: { result: qaoaResult, run: compare },
};
const report = buildReport({
  matrix,
  results,
  runs: [compare, other],
  availability: { grover: false },
  generatedAt: '2026-12-02T04:00:00Z',
});

describe('report', () => {
  it('includes matrix metadata, locations and configurations', () => {
    expect(report.matrix).toMatchObject({ matrix_id: 'mx_abc', units: 'km', directed: true, start_id: matrix.start_id });
    expect(report.matrix.locations[0]).toMatchObject({ name: 'CADT', lat: 11.6545, lng: 104.9116 });
    expect(report.matrix.provider.profile).toBe('driving');
    expect(report.algorithms.qaoa.config).toEqual({ p: 1, shots: 1024, simulator: 'reference' });
    expect(report.algorithms.qaoa.run_id).toBe('run_cmp');
  });

  it('keeps simulator provenance', () => {
    const sim = report.algorithms.qaoa.result.simulator;
    expect(sim).toMatchObject({ simulator: 'reference', versions: { qiskit: '2.6.2', qiskit_aer: '0.18.4' } });
  });

  it('never exports placeholders for missing or unavailable algorithms', () => {
    expect(report.algorithms.grover).toEqual({ status: 'unavailable' });
    expect(JSON.stringify(report)).not.toMatch(/placeholder/i);
    expect(report.comparison.find((r) => r.metric === 'Route distance').grover).toBe('Unavailable');
  });

  it('only includes history for this matrix snapshot', () => {
    expect(report.run_history.map((r) => r.run_id)).toEqual(['run_cmp']);
  });

  it('refuses to export without a matrix', () => {
    expect(() => buildReport({ matrix: null, results: {}, runs: [] })).toThrow(/matrix/);
  });
});

describe('formats', () => {
  it('JSON round-trips', () => {
    expect(JSON.parse(toJson(report))).toEqual(report);
  });

  it('CSV has the comparison, the matrix and the locations', () => {
    const csv = toCsv(report);
    const lines = csv.trim().split('\n');
    expect(lines[0]).toBe('Metric,Brute Force,QAOA,Grover');
    expect(csv).toContain('Route distance,32.60 km,33.30 km,Unavailable');
    expect(csv).toContain('Matrix ID,mx_abc');
    expect(csv).toContain('CADT,0,10.1,12.2,11.3,13.4');
    expect(csv).toContain('0,CADT,11.6545,104.9116,start and end');
  });

  it('CSV quotes cells with commas', () => {
    const csv = toCsv({ ...report, comparison: [{ metric: 'A, B', brute_force: 'x', qaoa: 'y', grover: 'z' }] });
    expect(csv).toContain('"A, B",x,y,z');
  });

  it('Markdown names routes, energies and the simulator', () => {
    const md = toMarkdown(report);
    expect(md).toContain('# ATSP Route Optimization evaluation');
    expect(md).toContain('**Brute Force**: CADT → AEON Mall Sen Sok → Central Market → Royal Palace → Independence Monument → CADT');
    expect(md).toContain('**Grover\'s Algorithm**: unavailable');
    expect(md).toContain('Final penalized energy 120.5 (not a distance)');
    expect(md).toContain('Simulator: reference');
    expect(md).toContain('No quantum advantage is claimed');
  });
});
