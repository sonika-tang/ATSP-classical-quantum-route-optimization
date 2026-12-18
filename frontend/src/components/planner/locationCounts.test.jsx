// @vitest-environment jsdom
// The counts the planner shows for a trip of MAX_LOCATIONS = 5 locations: 24 tours, a 5 × 5 matrix, 10 pairs.
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { LOCATION_PAIR_COUNT, MAX_LOCATIONS, TOUR_COUNT } from '../../lib/algorithms.js';
import { AppStateProvider } from '../../state/AppState.jsx';
import { capabilities, matrix, places } from '../../test/fixtures.js';
import MatrixPanel from './MatrixPanel.jsx';
import ResultCard from './ResultCard.jsx';
import RunPanel from './RunPanel.jsx';
import TripPanel from './TripPanel.jsx';

afterEach(cleanup);

function renderPlanner() {
  const api = {
    capabilities: vi.fn(async () => capabilities),
    searchLocations: vi.fn(async () => ({ results: places, cached: false })),
    createMatrix: vi.fn(async () => matrix),
  };
  render(
    <AppStateProvider api={api}>
      <TripPanel />
      <MatrixPanel />
      <RunPanel />
      <ResultCard />
    </AppStateProvider>,
  );
}

async function addFiveLocations() {
  fireEvent.change(screen.getByLabelText('Search for a place'), { target: { value: 'phnom penh' } });
  fireEvent.click(screen.getByRole('button', { name: 'Search' }));
  const list = await screen.findByRole('list', { name: 'Search results' });
  for (const button of within(list).getAllByRole('button', { name: 'Add' }).slice(0, 5)) fireEvent.click(button);
}

const firstStep = () => screen.getByText('Select 5 locations and a start').closest('li');

describe('location-dependent counts', () => {
  it('derives 24 tours and 10 pairs from five locations', () => {
    expect(MAX_LOCATIONS).toBe(5);
    expect(TOUR_COUNT).toBe(24); // (5 - 1)!
    expect(LOCATION_PAIR_COUNT).toBe(10); // 5 · 4 / 2
  });

  it('shows the Brute Force tour count and the getting-started step', async () => {
    renderPlanner();
    expect(screen.getByText('Exact: checks all 24 tours. No parameters.')).toBeTruthy();
    expect(firstStep().className).toBe('');

    await addFiveLocations();
    expect(firstStep().className).toBe('done');
    expect(screen.getByText('Builds a 5 × 5 directed road-distance matrix with OSRM.')).toBeTruthy();
  });

  it('shows the directed pair count of the matrix', async () => {
    renderPlanner();
    await addFiveLocations();
    fireEvent.click(screen.getByRole('button', { name: 'Generate Distance Matrix' }));
    expect(await screen.findByText('10 of 10 pairs differ by direction')).toBeTruthy();
  });

  it('shows the Grover search space', async () => {
    renderPlanner();
    const grover = await screen.findByRole('button', { name: 'Grover' });
    await waitFor(() => expect(grover.disabled).toBe(false));
    fireEvent.click(grover);
    expect(screen.getByText('Valid tours only (24 for 5 locations)')).toBeTruthy();
    expect(
      screen.getByText(
        'Automatic: the backend uses the optimal number of oracle + diffuser rounds for the marked tours among the 24 valid tours.',
      ),
    ).toBeTruthy();
  });
});
