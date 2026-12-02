import { describe, expect, it } from 'vitest';
import { matrix, places } from '../test/fixtures.js';
import { MAX_LOCATIONS_MESSAGE, appReducer, initialState, tripSignature } from './appReducer.js';
import { canGenerateMatrix, currentMatrix } from './selectors.js';

const reduce = (actions, state = initialState) => actions.reduce(appReducer, state);
const add = (place) => ({ type: 'ADD_LOCATION', location: place });
const fiveSelected = () => reduce(places.slice(0, 5).map(add));
const withMatrix = () => {
  const s = fiveSelected();
  const signature = tripSignature(s.trip);
  return reduce([{ type: 'MATRIX_REQUESTED', signature }, { type: 'MATRIX_SUCCEEDED', signature, data: matrix }], s);
};

describe('selecting locations', () => {
  it('selects five locations in order, the first becoming the start', () => {
    const s = fiveSelected();
    expect(s.trip.locations.map((l) => l.id)).toEqual(places.slice(0, 5).map((p) => p.id));
    expect(s.trip.startId).toBe(places[0].id);
    expect(canGenerateMatrix(s)).toBe(true);
  });

  it('refuses a sixth location with the maximum-five message', () => {
    const s = reduce([add(places[5])], fiveSelected());
    expect(s.trip.locations).toHaveLength(5);
    expect(s.trip.notice).toMatchObject({ kind: 'error', text: MAX_LOCATIONS_MESSAGE });
  });

  it('cannot generate a matrix with fewer than five', () => {
    const s = reduce(places.slice(0, 4).map(add));
    expect(canGenerateMatrix(s)).toBe(false);
  });

  it('rejects duplicates by id and by coordinates', () => {
    const s = reduce([add(places[0]), add(places[0])]);
    expect(s.trip.locations).toHaveLength(1);
    expect(s.trip.notice.text).toMatch(/already selected/);
    const sameSpot = reduce([add({ ...places[0], id: 'pin:x', name: 'Pin' })], s);
    expect(sameSpot.trip.locations).toHaveLength(1);
    expect(sameSpot.trip.notice.kind).toBe('error');
  });

  it('removes a location and moves the start if needed', () => {
    const s = reduce([{ type: 'REMOVE_LOCATION', id: places[0].id }], fiveSelected());
    expect(s.trip.locations).toHaveLength(4);
    expect(s.trip.startId).toBe(places[1].id);
    const all = reduce(places.slice(1, 5).map((p) => ({ type: 'REMOVE_LOCATION', id: p.id })), s);
    expect(all.trip.locations).toHaveLength(0);
    expect(all.trip.startId).toBeNull();
  });

  it('replaces a location in place, keeping its position and start role', () => {
    const s = reduce([{ type: 'START_REPLACE', id: places[0].id }, add(places[5])], fiveSelected());
    expect(s.trip.locations.map((l) => l.id)).toEqual([places[5].id, ...places.slice(1, 5).map((p) => p.id)]);
    expect(s.trip.startId).toBe(places[5].id);
    expect(s.trip.replacingId).toBeNull();
    expect(s.trip.locations).toHaveLength(5); // replacing works even at the maximum
  });

  it('will not replace with a location that is already selected', () => {
    const s = reduce([{ type: 'START_REPLACE', id: places[0].id }, add(places[2])], fiveSelected());
    expect(s.trip.locations[0].id).toBe(places[0].id);
    expect(s.trip.notice.text).toMatch(/already selected/);
  });

  it('sets the start only to a selected location', () => {
    const s = reduce([{ type: 'SET_START', id: places[3].id }], fiveSelected());
    expect(s.trip.startId).toBe(places[3].id);
    expect(reduce([{ type: 'SET_START', id: 'nope' }], s).trip.startId).toBe(places[3].id);
  });
});

describe('matrix invalidation', () => {
  it('stores the matrix for the current selection', () => {
    expect(currentMatrix(withMatrix())).toEqual(matrix);
  });

  it.each([
    ['changing the start', { type: 'SET_START', id: places[2].id }],
    ['removing a location', { type: 'REMOVE_LOCATION', id: places[4].id }],
  ])('%s invalidates the matrix', (_, action) => {
    const s = reduce([action], withMatrix());
    expect(currentMatrix(s)).toBeNull();
    expect(s.matrix.status).toBe('idle');
    expect(s.matrix.note).toMatch(/Generate the distance matrix again/);
  });

  it('replacing a location invalidates the matrix', () => {
    const s = reduce([{ type: 'START_REPLACE', id: places[4].id }, add(places[5])], withMatrix());
    expect(currentMatrix(s)).toBeNull();
  });

  it('renaming keeps the matrix (distances do not change)', () => {
    const s = reduce([{ type: 'RENAME_LOCATION', id: places[1].id, name: 'Mall' }], withMatrix());
    expect(currentMatrix(s)).toEqual(matrix);
    expect(s.trip.locations[1].name).toBe('Mall');
  });

  it('ignores a matrix response for an outdated selection', () => {
    let s = fiveSelected();
    const signature = tripSignature(s.trip);
    s = reduce([{ type: 'MATRIX_REQUESTED', signature }, { type: 'SET_START', id: places[1].id }], s);
    s = reduce([{ type: 'MATRIX_SUCCEEDED', signature, data: matrix }], s);
    expect(currentMatrix(s)).toBeNull();
  });
});
