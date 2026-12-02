import { describe, expect, it, vi } from 'vitest';
import { places } from '../test/fixtures.js';
import { atspApi } from './atspApi.js';
import { ApiError, request } from './client.js';

const reply = (status, body) => vi.fn(async () => ({ ok: status < 400, status, text: async () => (body === undefined ? '' : JSON.stringify(body)) }));

describe('API service layer', () => {
  it('sends the five locations and the start id for a matrix', async () => {
    const fetchImpl = reply(201, { matrix_id: 'mx_1' });
    const data = await atspApi.createMatrix(
      places.slice(0, 5).map((p) => ({ ...p, source: 'search' })),
      places[2].id,
      { fetchImpl },
    );
    expect(data.matrix_id).toBe('mx_1');
    const [url, init] = fetchImpl.mock.calls[0];
    expect(url).toBe('/api/distance-matrices');
    expect(init.method).toBe('POST');
    const body = JSON.parse(init.body);
    expect(body.start_id).toBe(places[2].id);
    expect(body.locations).toHaveLength(5);
    expect(Object.keys(body.locations[0])).toEqual(['id', 'name', 'lat', 'lng']); // no UI-only fields
  });

  it('starts a run with one matrix id and the requested algorithms', async () => {
    const fetchImpl = reply(202, { run_id: 'run_1', status: 'queued' });
    await atspApi.createRun('mx_1', ['brute_force', 'qaoa'], { qaoa: { p: 1 } }, { fetchImpl });
    expect(JSON.parse(fetchImpl.mock.calls[0][1].body)).toEqual({
      matrix_id: 'mx_1',
      algorithms: ['brute_force', 'qaoa'],
      config: { qaoa: { p: 1 } },
    });
  });

  it('encodes ids in paths', async () => {
    const fetchImpl = reply(200, {});
    await atspApi.getRun('run/../x', { fetchImpl });
    expect(fetchImpl.mock.calls[0][0]).toBe('/api/optimization-runs/run%2F..%2Fx');
  });

  it('turns backend errors into ApiError with code and details', async () => {
    const fetchImpl = reply(409, { error: { code: 'matrix_incomplete', message: 'unreachable pairs', details: [{ from: 1, to: 3 }] } });
    const error = await atspApi.createRun('mx_1', ['brute_force'], {}, { fetchImpl }).catch((e) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect(error).toMatchObject({ status: 409, code: 'matrix_incomplete', message: 'unreachable pairs', details: [{ from: 1, to: 3 }] });
  });

  it('reports an unreachable backend clearly', async () => {
    const fetchImpl = vi.fn(async () => {
      throw new TypeError('Failed to fetch');
    });
    const error = await request('GET', '/api/health', undefined, { fetchImpl }).catch((e) => e);
    expect(error).toMatchObject({ status: 0, code: 'network_error' });
    expect(error.message).toMatch(/python -m atsp.api/);
  });

  it('handles non-JSON error bodies', async () => {
    const fetchImpl = vi.fn(async () => ({ ok: false, status: 502, text: async () => '<html>Bad gateway</html>' }));
    const error = await request('GET', '/api/health', undefined, { fetchImpl }).catch((e) => e);
    expect(error).toMatchObject({ status: 502, code: 'http_error' });
  });
});
