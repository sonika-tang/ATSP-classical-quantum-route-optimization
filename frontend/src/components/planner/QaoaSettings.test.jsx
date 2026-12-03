// @vitest-environment jsdom
import { cleanup, render, screen, within } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { AppStateProvider } from '../../state/AppState.jsx';
import { capabilities } from '../../test/fixtures.js';
import QaoaSettings from './QaoaSettings.jsx';

afterEach(cleanup);

function renderSettings(api = { capabilities: vi.fn(async () => capabilities) }) {
  render(
    <AppStateProvider api={api}>
      <QaoaSettings disabled={false} />
    </AppStateProvider>,
  );
}

/** The read-only list appears once capabilities arrive. */
const fixedList = () => screen.findByLabelText('Fixed QAOA configuration');

describe('QaoaSettings fixed (benchmark-selected) configuration', () => {
  it('shows the optimizer, simulator and initialization read-only, from the backend', async () => {
    renderSettings();
    const list = await fixedList();
    const fixed = capabilities.algorithms.qaoa.fixed_configuration;
    const text = list.textContent;
    expect(text).toContain(`Classical optimizer${fixed.optimizer_label}`);
    expect(text).toContain(`Simulator${fixed.simulator_label}`);
    expect(text).toContain(`Initialization${fixed.initialization_label}`);
    expect(text).toContain('QAOA depthp = 1');
    expect(fixed.optimizer_label).toBe('COBYLA');
    expect(fixed.simulator_label).toBe('Aer');
    expect(within(list).queryByRole('combobox')).toBeNull();
    expect(screen.getByText(/Selected by benchmark benchmark_\d{8}_\d{6}/)).toBeTruthy();
  });

  it('offers no optimizer, simulator or initialization control', async () => {
    renderSettings();
    await fixedList();
    expect(screen.queryByLabelText('Optimizer')).toBeNull();
    expect(screen.queryByLabelText('Simulator')).toBeNull();
    expect(screen.queryByLabelText('Initial angles')).toBeNull();
    expect(screen.queryByLabelText('Learning rate')).toBeNull();
    expect(screen.queryByLabelText('Rhobeg')).toBeNull();
    // the only select left is the penalty mode
    expect(screen.getAllByRole('combobox').map((el) => el.id)).toEqual(['q-pen']);
    // approved user settings are still editable
    for (const label of ['Depth p', 'Shots', 'Evaluation budget / restart', 'Restarts', 'Seed']) {
      expect(screen.getByLabelText(label)).toBeTruthy();
    }
  });

  it('says so while capabilities are loading or unavailable (no placeholder values)', async () => {
    renderSettings({ capabilities: vi.fn(() => new Promise(() => {})) });
    expect(screen.getByText('Loading QAOA configuration…')).toBeTruthy();
    expect(screen.queryByText('COBYLA')).toBeNull();
    cleanup();
    renderSettings({ capabilities: vi.fn(async () => Promise.reject(new Error('down'))) });
    expect(await screen.findByText('Backend unavailable: QAOA configuration unknown.')).toBeTruthy();
  });
});
