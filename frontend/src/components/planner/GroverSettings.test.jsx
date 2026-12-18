// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { AppStateProvider, useAppState } from '../../state/AppState.jsx';
import { buildRunConfig } from '../../state/selectors.js';
import { capabilities } from '../../test/fixtures.js';
import RunPanel from './RunPanel.jsx';

afterEach(cleanup);

/** Shows the request the app would send for Grover, as JSON. */
function GroverRequest() {
  const { state } = useAppState();
  return <output data-testid="grover-request">{JSON.stringify(buildRunConfig(state.config).grover)}</output>;
}

function renderPanel(caps = capabilities) {
  render(
    <AppStateProvider api={{ capabilities: vi.fn(async () => caps) }}>
      <RunPanel />
      <GroverRequest />
    </AppStateProvider>,
  );
}

const request = () => JSON.parse(screen.getByTestId('grover-request').textContent);

async function selectGrover() {
  const button = await screen.findByRole('button', { name: 'Grover' });
  await waitFor(() => expect(button.disabled).toBe(false));
  fireEvent.click(button);
  return screen.findByLabelText('Threshold K (km)');
}

describe('Grover settings visibility', () => {
  it('appears only when Grover is selected', async () => {
    renderPanel();
    await screen.findByRole('button', { name: 'Grover' });
    expect(screen.queryByLabelText('Threshold K (km)')).toBeNull(); // Brute Force is selected first
    await selectGrover();
    expect(screen.getByLabelText('Fixed Grover configuration').textContent).toContain('Aer, matrix product state');
    fireEvent.click(screen.getByRole('button', { name: 'QAOA' }));
    expect(screen.queryByLabelText('Threshold K (km)')).toBeNull();
    expect(screen.getByLabelText('QAOA depth p')).toBeTruthy(); // QAOA settings are unchanged
  });

  it('keeps the button disabled when the backend reports Grover unavailable', async () => {
    const off = { ...capabilities, algorithms: { ...capabilities.algorithms, grover: { ...capabilities.algorithms.grover, available: false, reason: 'off' } } };
    renderPanel(off);
    expect(await screen.findByText(/not available in this backend version/)).toBeTruthy();
    expect(screen.getByRole('button', { name: 'Grover' }).disabled).toBe(true);
  });
});

describe('Grover settings defaults and request', () => {
  it('defaults to automatic K, automatic iterations and 4,096 shots', async () => {
    renderPanel();
    const threshold = await selectGrover();
    expect(threshold.value).toBe('');
    expect(threshold.placeholder).toBe('Auto: shortest tour');
    expect(screen.getByLabelText('Shots').value).toBe('4096');
    expect(screen.getByLabelText('Iterations').value).toBe('auto');
    expect(screen.getByLabelText('Manual iterations').disabled).toBe(true);
    expect(screen.getByLabelText('Seed').value).toBe('');
    expect(request()).toEqual({ threshold_km: null, iterations: null, shots: 4096, seed: null });
  });

  it('switches to manual iterations and back', async () => {
    renderPanel();
    await selectGrover();
    fireEvent.change(screen.getByLabelText('Iterations'), { target: { value: 'manual' } });
    const manual = screen.getByLabelText('Manual iterations');
    expect(manual.disabled).toBe(false);
    expect(manual.value).toBe('1');
    expect(manual.max).toBe('10');
    expect(request().iterations).toBe(1);
    fireEvent.change(manual, { target: { value: '4' } });
    expect(request().iterations).toBe(4);
    expect(screen.getByText(/Manual: exactly this many oracle \+ diffuser rounds/)).toBeTruthy();
    fireEvent.change(screen.getByLabelText('Iterations'), { target: { value: 'auto' } });
    expect(screen.getByLabelText('Manual iterations').disabled).toBe(true);
    expect(request().iterations).toBeNull();
  });

  it('sends an optional threshold, shots and seed as numbers', async () => {
    renderPanel();
    const threshold = await selectGrover();
    fireEvent.change(threshold, { target: { value: '35.5' } });
    fireEvent.change(screen.getByLabelText('Shots'), { target: { value: '2048' } });
    fireEvent.change(screen.getByLabelText('Seed'), { target: { value: '11' } });
    expect(request()).toEqual({ threshold_km: 35.5, iterations: null, shots: 2048, seed: 11 });
    fireEvent.change(threshold, { target: { value: '' } });
    fireEvent.change(screen.getByLabelText('Seed'), { target: { value: '' } });
    expect(request()).toEqual({ threshold_km: null, iterations: null, shots: 2048, seed: null });
  });

  it('explains reproducibility and the classical preprocessing', async () => {
    renderPanel();
    await selectGrover();
    expect(screen.getByText('Same seed, same settings and matrix: the same measurements.')).toBeTruthy();
    expect(screen.getByText(/brute force evaluates the tours to set the default K/)).toBeTruthy();
    expect(screen.getByText(/receives only the distance matrix and K/)).toBeTruthy();
  });
});
