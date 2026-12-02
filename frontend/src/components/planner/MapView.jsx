// OpenStreetMap via React Leaflet: selected locations (start = square "S", others numbered in
// matrix order), search results, map-click selection, and road routes from the OSRM Route API.
// A route is drawn ONLY from road geometry; without it nothing is drawn (never a straight line).
import L from 'leaflet';
import { useEffect, useMemo } from 'react';
import { MapContainer, Marker, Polyline, TileLayer, Tooltip, useMap, useMapEvents } from 'react-leaflet';
import { ALGORITHMS, ALGORITHM_KEYS, MAX_LOCATIONS } from '../../lib/algorithms.js';
import { km, shortName } from '../../lib/format.js';
import { MAX_LOCATIONS_MESSAGE, tripSignature } from '../../state/appReducer.js';
import { useAppState } from '../../state/AppState.jsx';
import { currentMatrix, currentResults, geometryKey } from '../../state/selectors.js';

const PHNOM_PENH = [11.5564, 104.9282];
const TILE_URL = import.meta.env.VITE_TILE_URL || 'https://tile.openstreetmap.org/{z}/{x}/{y}.png';
const TILE_ATTRIBUTION =
  import.meta.env.VITE_TILE_ATTRIBUTION ||
  '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors';

const esc = (s) => String(s).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);

function pinIcon(label, { start = false, replacing = false, order = null, color = null } = {}) {
  const badge = order === null ? '' : `<span class="pin-order" style="background:${color}">${order}</span>`;
  return L.divIcon({
    className: 'pin-icon',
    html: `<div style="position:relative"><div class="pin${start ? ' start' : ''}${replacing ? ' replacing' : ''}">${esc(label)}</div>${badge}</div>`,
    iconSize: [30, 30],
    iconAnchor: [15, 15],
    tooltipAnchor: [0, -16],
  });
}
const resultIcon = L.divIcon({ className: 'pin-icon', html: '<div class="result-dot"></div>', iconSize: [14, 14], iconAnchor: [7, 7] });

function MapClicks({ onPick }) {
  useMapEvents({ click: (event) => onPick(event.latlng) });
  return null;
}

/** Fit the view to the selection whenever it changes; fix the size when the page reappears. */
function ViewController({ points, signature, active }) {
  const map = useMap();
  useEffect(() => {
    if (points.length >= 2) map.fitBounds(points, { padding: [60, 60], maxZoom: 15 });
    else if (points.length === 1) map.setView(points[0], Math.max(map.getZoom(), 14));
  }, [signature]); // only when the selection changes, not on every render
  useEffect(() => {
    if (active) setTimeout(() => map.invalidateSize(), 0);
  }, [active, map]);
  return null;
}

export default function MapView({ active }) {
  const { state, dispatch, notify } = useAppState();
  const { trip, search, ui } = state;
  const matrix = currentMatrix(state);
  const results = currentResults(state);
  const signature = tripSignature(trip);

  // Matrix order numbering: start = S, the others 1..4 in selection order (= matrix index).
  const labels = useMemo(() => {
    const others = trip.locations.filter((l) => l.id !== trip.startId);
    return Object.fromEntries([[trip.startId, 'S'], ...others.map((l, i) => [l.id, String(i + 1)])]);
  }, [trip.locations, trip.startId]);

  const shown = ui.view === 'compare' ? ALGORITHM_KEYS : [ui.view];
  const lines = matrix
    ? shown
        .map((key) => ({ key, route: results[key]?.result?.route }))
        .filter((entry) => entry.route)
        .map((entry) => ({ ...entry, geometry: state.geometry[geometryKey(matrix.matrix_id, entry.route)] }))
    : [];
  const single = ui.view !== 'compare' && lines[0]?.geometry?.status === 'ready' ? lines[0] : null;
  const visitOrder = single
    ? Object.fromEntries(single.route.slice(1, -1).map((index, pos) => [matrix.locations[index].id, pos + 1]))
    : {};

  const onPick = ({ lat, lng }) => {
    if (!trip.replacingId && trip.locations.length >= MAX_LOCATIONS) {
      dispatch({ type: 'SHOW_NOTICE', kind: 'error', text: MAX_LOCATIONS_MESSAGE });
      notify(MAX_LOCATIONS_MESSAGE);
      return;
    }
    const pins = trip.locations.filter((l) => l.id.startsWith('pin:')).length;
    dispatch({
      type: 'ADD_LOCATION',
      location: { id: `pin:${lat.toFixed(6)},${lng.toFixed(6)}`, name: `Dropped pin ${pins + 1}`, lat, lng, source: 'map' },
    });
  };

  const failed = lines.find((l) => l.geometry?.status === 'error');
  const loading = lines.some((l) => !l.geometry || l.geometry.status === 'loading');

  return (
    <div className="mapwrap">
      <MapContainer center={PHNOM_PENH} zoom={12} className="map" scrollWheelZoom aria-label="Map">
        <TileLayer url={TILE_URL} attribution={TILE_ATTRIBUTION} maxZoom={19} />
        <MapClicks onPick={onPick} />
        <ViewController points={trip.locations.map((l) => [l.lat, l.lng])} signature={signature} active={active} />

        {lines.map(({ key, geometry }) =>
          geometry?.status === 'ready' ? (
            <Polyline
              key={key}
              positions={geometry.data.coordinates}
              pathOptions={{
                color: ALGORITHMS[key].fallbackColor,
                className: `route-line ${ALGORITHMS[key].className}`,
                weight: ui.view === 'compare' ? 4 : 5,
                opacity: ui.view === 'compare' ? 0.8 : 0.95,
                // In "compare", identical routes would hide each other: dash all but Brute Force.
                dashArray: ui.view === 'compare' ? { brute_force: null, qaoa: '10 8', grover: '2 8' }[key] : null,
              }}
            >
              <Tooltip sticky>{`${ALGORITHMS[key].short}: ${km(results[key].result.distance_km)} (road route)`}</Tooltip>
            </Polyline>
          ) : null,
        )}

        {search.results
          .filter((r) => !trip.locations.some((l) => l.id === r.id))
          .map((r) => (
            <Marker
              key={r.id}
              position={[r.lat, r.lng]}
              icon={resultIcon}
              eventHandlers={{ click: () => dispatch({ type: 'ADD_LOCATION', location: { ...r, source: 'search' } }) }}
            >
              <Tooltip>{`${shortName(r.name, 40)}: click to ${trip.replacingId ? 'use as replacement' : 'add'}`}</Tooltip>
            </Marker>
          ))}

        {trip.locations.map((l) => (
          <Marker
            key={l.id}
            position={[l.lat, l.lng]}
            icon={pinIcon(labels[l.id] ?? '?', {
              start: l.id === trip.startId,
              replacing: l.id === trip.replacingId,
              order: visitOrder[l.id] ?? null,
              color: single ? ALGORITHMS[single.key].fallbackColor : null,
            })}
            keyboard={false}
          >
            <Tooltip>{`${l.name}${l.id === trip.startId ? ' (start and end)' : ''}`}</Tooltip>
          </Marker>
        ))}
      </MapContainer>

      {single && (
        <div className="ov tl" aria-live="polite">
          <div className="small mut">{ALGORITHMS[single.key].short} · matrix distance</div>
          <div className="big-km">{km(results[single.key].result.distance_km)}</div>
          <div
            className="small mut"
            title="The OSRM Route and Table APIs snap waypoints independently, so the drawn road path can differ slightly from the matrix distance the algorithms optimize."
          >
            Road path drawn: {km(single.geometry.data.geometry_distance_km)} (OSRM Route)
          </div>
        </div>
      )}
      {ui.view === 'compare' && lines.length > 0 && (
        <div className="ov tl" aria-live="polite">
          {lines.map(({ key }) => (
            <div className="row" key={key}>
              <span className="sw" style={{ background: ALGORITHMS[key].colorVar }} />
              {ALGORITHMS[key].short} <b className="tnum">{km(results[key].result.distance_km)}</b>
            </div>
          ))}
        </div>
      )}
      {failed && (
        <div className="ov msg bad" role="status">
          Road geometry unavailable for {ALGORITHMS[failed.key].short}: {failed.geometry.error?.message}. The route is listed
          in the result card; no straight line is drawn in its place.
        </div>
      )}
      {!failed && loading && lines.length > 0 && (
        <div className="ov msg" role="status">
          <span className="spin" /> Loading road geometry…
        </div>
      )}
      <div className="ov bl legend" aria-label="Legend">
        <div>
          <span className="sw sq" style={{ background: 'var(--navy)' }} /> Start and end
        </div>
        <div>
          <span className="sw" style={{ border: '2px solid var(--teal)', background: 'var(--card)' }} /> Stop (matrix order)
        </div>
        {search.results.length > 0 && (
          <div>
            <span className="sw" style={{ border: '2px solid var(--mut)', background: 'var(--card)' }} /> Search result
          </div>
        )}
      </div>
    </div>
  );
}
