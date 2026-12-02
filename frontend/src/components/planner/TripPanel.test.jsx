// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { capabilities, places } from '../../test/fixtures.js';
import { AppStateProvider } from '../../state/AppState.jsx';
import MatrixPanel from './MatrixPanel.jsx';
import TripPanel from './TripPanel.jsx';

afterEach(cleanup);

const api = {
  capabilities: vi.fn(async () => capabilities),
  searchLocations: vi.fn(async () => ({ results: places, cached: false })),
};

function renderPanels() {
  render(
    <AppStateProvider api={api}>
      <TripPanel />
      <MatrixPanel />
    </AppStateProvider>,
  );
}

async function searchAll() {
  fireEvent.change(screen.getByLabelText('Search for a place'), { target: { value: 'phnom penh' } });
  fireEvent.click(screen.getByRole('button', { name: 'Search' }));
  return screen.findByRole('list', { name: 'Search results' });
}

describe('TripPanel', () => {
  it('counts selections, blocks a sixth and enables the matrix at exactly five', async () => {
    renderPanels();
    expect(screen.getByText('locations selected', { exact: false }).textContent).toMatch('0 / 5');
    const generate = screen.getByRole('button', { name: 'Generate Distance Matrix' });
    expect(generate.disabled).toBe(true);

    const list = await searchAll();
    const addButtons = within(list).getAllByRole('button', { name: 'Add' });
    for (const button of addButtons.slice(0, 5)) fireEvent.click(button);

    expect(screen.getByText('locations selected', { exact: false }).textContent).toMatch('5 / 5');
    expect(within(list).getAllByRole('button', { name: 'Added' })).toHaveLength(5);
    const sixth = within(list).getByRole('button', { name: 'Add' });
    expect(sixth.disabled).toBe(true);
    expect(sixth.title).toMatch(/Maximum of 5/);
    expect(generate.disabled).toBe(false);
  });

  it('removes a location and re-enables adding', async () => {
    renderPanels();
    const list = await searchAll();
    for (const button of within(list).getAllByRole('button', { name: 'Add' }).slice(0, 5)) fireEvent.click(button);
    fireEvent.click(screen.getByRole('button', { name: `Remove ${places[2].name}` }));
    expect(screen.getByText('locations selected', { exact: false }).textContent).toMatch('4 / 5');
    await waitFor(() => expect(within(list).getAllByRole('button', { name: 'Add' }).every((b) => !b.disabled)).toBe(true));
    expect(screen.getByRole('button', { name: 'Generate Distance Matrix' }).disabled).toBe(true);
  });

  it('makes another location the start', async () => {
    renderPanels();
    const list = await searchAll();
    for (const button of within(list).getAllByRole('button', { name: 'Add' }).slice(0, 3)) fireEvent.click(button);
    const stops = screen.getByRole('list', { name: 'Selected locations, start first' });
    expect(within(stops).getAllByRole('listitem')[0].textContent).toContain(places[0].name);
    fireEvent.click(within(stops).getAllByRole('button', { name: 'Make start' })[1]); // places[2]
    expect(within(stops).getAllByRole('listitem')[0].textContent).toContain(places[2].name);
    expect(within(stops).getAllByRole('listitem')[0].textContent).toContain('Start and end');
  });
});
