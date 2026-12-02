// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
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

/** The loading placeholder is replaced once capabilities arrive; wait for the real list. */
async function loadedOptimizerSelect() {
  await screen.findByRole('option', { name: 'Powell' });
  return screen.getByLabelText('Optimizer');
}

describe('QaoaSettings optimizer selection', () => {
  it('offers the five backend optimizers with COBYLA selected', async () => {
    renderSettings();
    const select = await loadedOptimizerSelect();
    expect([...select.options].map((o) => o.textContent)).toEqual(['COBYLA', 'SPSA', 'Adam', 'Nelder-Mead', 'Powell']);
    expect(select.value).toBe('COBYLA');
    expect(screen.getByLabelText('Rhobeg')).toBeTruthy();
    expect(screen.queryByLabelText('Learning rate')).toBeNull();
  });

  it('shows only the selected optimizer’s settings', async () => {
    renderSettings();
    const select = await loadedOptimizerSelect();
    fireEvent.change(select, { target: { value: 'POWELL' } });
    expect(screen.getByLabelText('Xtol')).toBeTruthy();
    expect(screen.queryByLabelText('Rhobeg')).toBeNull();
    fireEvent.change(select, { target: { value: 'ADAM' } });
    expect(screen.getByLabelText('Learning rate')).toBeTruthy();
    expect(screen.queryByLabelText('Finite difference step')).toBeNull();
    fireEvent.change(screen.getByLabelText('Gradient'), { target: { value: 'finite_difference' } });
    expect(screen.getByLabelText('Finite difference step')).toBeTruthy();
  });

  it('flags invalid values with the backend bound', async () => {
    renderSettings();
    const select = await loadedOptimizerSelect();
    fireEvent.change(select, { target: { value: 'ADAM' } });
    fireEvent.change(screen.getByLabelText('Learning rate'), { target: { value: '0' } });
    expect(screen.getByText('Must be > 0.')).toBeTruthy();
  });

  it('says so while capabilities are loading or unavailable', async () => {
    renderSettings({ capabilities: vi.fn(() => new Promise(() => {})) });
    expect(screen.getByRole('option', { name: 'Loading optimizers…' })).toBeTruthy();
    cleanup();
    renderSettings({ capabilities: vi.fn(async () => Promise.reject(new Error('down'))) });
    expect(await screen.findByRole('option', { name: 'Backend unavailable' })).toBeTruthy();
  });
});
