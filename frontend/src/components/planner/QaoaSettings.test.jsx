// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { AppStateProvider, useAppState } from '../../state/AppState.jsx';
import { QAOA_DEFAULTS } from '../../state/appReducer.js';
import { buildRunConfig } from '../../state/selectors.js';
import { capabilities } from '../../test/fixtures.js';
import QaoaSettings from './QaoaSettings.jsx';

afterEach(cleanup);

/** Shows the QAOA request the app would send, as JSON. */
function QaoaRequest() {
  const { state } = useAppState();
  return <output data-testid="qaoa-request">{JSON.stringify(buildRunConfig(state.config).qaoa)}</output>;
}

function renderSettings(api = { capabilities: vi.fn(async () => capabilities) }) {
  render(
    <AppStateProvider api={api}>
      <QaoaSettings disabled={false} />
      <QaoaRequest />
    </AppStateProvider>,
  );
}

/** The read-only list appears once capabilities arrive. */
const fixedList = () => screen.findByLabelText('Fixed QAOA configuration');
const request = () => JSON.parse(screen.getByTestId('qaoa-request').textContent);
const USER_SETTINGS = ['QAOA depth p', 'Measurement shots', 'Circuit-execution budget / restart', 'Restarts', 'Seed'];

describe('QaoaSettings fixed (deployment-selected) configuration', () => {
  it('shows the optimizer, gradient, simulator and initialization read-only, from the backend', async () => {
    renderSettings();
    const list = await fixedList();
    const fixed = capabilities.algorithms.qaoa.fixed_configuration;
    const text = list.textContent;
    expect(text).toContain(`Classical optimizer${fixed.optimizer_label}`);
    expect(text).toContain(`Gradient${fixed.gradient_label}, h = ${fixed.finite_difference_step}`);
    expect(text).toContain(`Simulator${fixed.simulator_label}`);
    expect(text).toContain(`Initialization${fixed.initialization_label}`);
    expect(text).toContain('QAOA depthp = 2');
    expect(fixed.optimizer_label).toBe('Adam');
    expect(fixed.gradient_label).toBe('Central finite differences');
    expect(text).toContain('h = 0.0001');
    expect(fixed.simulator_label).toBe('Aer');
    expect(within(list).queryByRole('combobox')).toBeNull();
    expect(screen.getByText(/Selected by the benchmark benchmark_\d{8}_\d{6} deployment selection/)).toBeTruthy();
    expect(screen.getByText(/optimization uses exact expectation values/)).toBeTruthy();
  });

  it('offers no optimizer, gradient, simulator or initialization control', async () => {
    renderSettings();
    await fixedList();
    for (const label of ['Optimizer', 'Simulator', 'Gradient', 'Initial angles', 'Learning rate', 'Beta1', 'Rhobeg']) {
      expect(screen.queryByLabelText(label)).toBeNull();
    }
    // the only select left is the penalty mode
    expect(screen.getAllByRole('combobox').map((el) => el.id)).toEqual(['q-pen']);
    // approved user settings are still editable
    for (const label of USER_SETTINGS) expect(screen.getByLabelText(label)).toBeTruthy();
  });

  it('says so while capabilities are loading or unavailable (no placeholder values)', async () => {
    renderSettings({ capabilities: vi.fn(() => new Promise(() => {})) });
    expect(screen.getByText('Loading QAOA configuration…')).toBeTruthy();
    expect(screen.queryByText('Adam')).toBeNull();
    expect(screen.queryByText('COBYLA')).toBeNull();
    cleanup();
    renderSettings({ capabilities: vi.fn(async () => Promise.reject(new Error('down'))) });
    expect(await screen.findByText('Backend unavailable: QAOA configuration unknown.')).toBeTruthy();
  });
});

describe('QaoaSettings defaults and budget', () => {
  it('defaults to the deployment profile: p = 2, 4,096 shots, a 1,000-execution budget, 1 restart', async () => {
    expect(QAOA_DEFAULTS).toMatchObject({ p: 2, shots: 4096, maxiter: 1000, restarts: 1, penaltyMode: 'suggested' });
    renderSettings();
    await fixedList();
    expect(screen.getByLabelText('QAOA depth p').value).toBe('2');
    expect(screen.getByLabelText('Measurement shots').value).toBe('4096');
    expect(screen.getByLabelText('Circuit-execution budget / restart').value).toBe('1000');
    expect(screen.getByLabelText('Restarts').value).toBe('1');
    // the request keeps its structure and never names the fixed optimizer
    expect(request()).toEqual({ p: 2, restarts: 1, maxiter: 1000, shots: 4096, seed: null, penalty: { mode: 'suggested' } });
  });

  it('shows the backend minimum budget for the chosen depth', async () => {
    renderSettings();
    await fixedList();
    const budget = screen.getByLabelText('Circuit-execution budget / restart');
    expect(budget.min).toBe('10');
    expect(screen.getByText(/At least 10 at p = 2 \(one complete step\)/)).toBeTruthy();
    // the backend offers only the benchmarked depths p = 1 and 2
    const depth = screen.getByLabelText('QAOA depth p');
    expect(depth.min).toBe('1');
    expect(depth.max).toBe('2');
    fireEvent.change(screen.getByLabelText('QAOA depth p'), { target: { value: '1' } });
    expect(budget.min).toBe('6');
    expect(screen.getByText(/At least 6 at p = 1/)).toBeTruthy();
  });

  it('explains that shots are the final measurement, not the budget', async () => {
    renderSettings();
    await fixedList();
    expect(screen.getByText(/One final measurement at the optimized angles; optimization itself is exact/)).toBeTruthy();
    expect(screen.getByText(/not optimizer steps, not shots/)).toBeTruthy();
  });
});
