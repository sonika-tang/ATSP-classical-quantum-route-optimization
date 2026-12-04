// @vitest-environment jsdom
import { cleanup, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it } from 'vitest';
import { bruteResult, capabilities, groverResult, matrix, run } from '../../test/fixtures.js';
import AlgorithmDetails from './AlgorithmDetails.jsx';

afterEach(cleanup);

function renderDetails(grover, caps = capabilities) {
  const results = { brute_force: { result: bruteResult, run: run({ steps: {} }) } };
  if (grover) results.grover = { result: grover, run: run({ steps: {} }) };
  render(<AlgorithmDetails results={results} matrix={matrix} capabilities={caps} />);
  return screen.getByText("Grover's Algorithm").closest('details');
}

describe('Grover details', () => {
  it('shows the measured route as a non-exact result with its threshold', () => {
    const text = renderDetails(groverResult).textContent;
    expect(text).toContain('Most frequently measured valid tour. Not an exact classical result.');
    expect(text).toContain('32.60 km');
    expect(text).toContain('Meets K (≤ K)');
    expect(text).toContain('32.600 km (auto: shortest tour)');
    expect(text).toContain('1 of 24 valid tours have distance ≤ K');
    expect(text).toContain('Valid tours only · oracle threshold_oracle');
  });

  it('formats probabilities, iterations and the simulator', () => {
    const text = renderDetails(groverResult).textContent;
    expect(text).toContain('3 (automatic) · 3 oracle calls per shot');
    expect(text).toContain('measured 98.1% · theory 98.3%');
    expect(text).toContain(`100.0% (${(4096).toLocaleString()} of ${(4096).toLocaleString()} shots)`);
    expect(text).toContain('aer (matrix product state)');
    expect(text).toContain('seed 7 (user)');
  });

  it('formats the circuit resources and timing', () => {
    const text = renderDetails(groverResult).textContent;
    expect(text).toContain('8 route qubits, 26 qubits in total · depth 1520 · 4210 gates (1830 CX)');
    expect(text).toContain('optimization level 3');
    expect(text).toContain('simulation 3.40 s');
    expect(text).toContain('resource count 6.20 s (not included)');
  });

  it('explains the classical preprocessing without claiming independent discovery', () => {
    const details = renderDetails(groverResult);
    const note = screen.getByLabelText('Grover classical preprocessing').textContent;
    expect(note).toContain('Brute force evaluates all 24 tours');
    expect(note).toContain('receives only the distance matrix and K');
    expect(note).toContain('Grover searches the valid-tour states only');
    expect(note).toContain('it does not show Grover independently discovering the optimum');
    expect(details.textContent).toContain('Used for: the default threshold K (shortest tour)');
  });

  it('lists the most frequently measured tours', () => {
    const details = renderDetails(groverResult);
    expect(details.textContent).toContain('Most frequent measured tours');
    const rows = details.querySelectorAll('table.stack tbody tr');
    expect(rows).toHaveLength(2);
    expect(rows[0].textContent).toContain('4018');
    expect(rows[0].textContent).toContain('32.600');
    expect(rows[1].textContent).toContain('no');
  });

  it('says no circuit was run when no tour is ≤ K, without inventing metrics', () => {
    const none = {
      ...groverResult,
      route: null,
      distance_km: null,
      is_valid: false,
      optimality_gap_percent: null,
      meets_threshold: null,
      threshold_km: 10,
      threshold_source: 'user',
      marked_tours: 0,
      iterations: null,
      iterations_source: null,
      oracle_calls_per_shot: 0,
      success_probability_percent: null,
      theory_success_percent: null,
      shots: 0,
      timing_note: 'No circuit was run: no tour has distance <= K.',
      top_tours: [],
    };
    const text = renderDetails(none).textContent;
    expect(text).toContain('No circuit was run: no tour has distance <= K.');
    expect(text).toContain('10.000 km (user)');
    expect(text).toContain('0 of 24 valid tours');
    expect(text).not.toContain('Success probability');
    expect(text).not.toContain('Most frequent measured tours');
  });

  it('shows the backend reason when Grover is unavailable', () => {
    const off = { ...capabilities, algorithms: { ...capabilities.algorithms, grover: { available: false, reason: 'Disabled here.' } } };
    expect(renderDetails(null, off).textContent).toContain('Disabled here.');
  });
});
