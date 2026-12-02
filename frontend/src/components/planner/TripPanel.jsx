import { useState } from 'react';
import { MAX_LOCATIONS } from '../../lib/algorithms.js';
import { coord } from '../../lib/format.js';
import { useAppState } from '../../state/AppState.jsx';
import LocationSearch from './LocationSearch.jsx';

function StopRow({ location, label, isStart, replacing, dispatch }) {
  const [editing, setEditing] = useState(false);
  const [name, setName] = useState(location.name);
  const save = () => {
    dispatch({ type: 'RENAME_LOCATION', id: location.id, name });
    setEditing(false);
  };
  return (
    <li className={`${isStart ? 'start' : ''} ${replacing ? 'replacing' : ''}`}>
      <span className="badge" aria-hidden="true">
        {label}
      </span>
      <span className="stop-name">
        {editing ? (
          <input
            aria-label={`Name of ${location.name}`}
            value={name}
            autoFocus
            maxLength={200}
            onChange={(e) => setName(e.target.value)}
            onBlur={save}
            onKeyDown={(e) => {
              if (e.key === 'Enter') save();
              if (e.key === 'Escape') setEditing(false);
            }}
          />
        ) : (
          <>
            {location.name}
            <small>
              {isStart ? 'Start and end · ' : ''}
              {coord(location.lat, location.lng)}
            </small>
          </>
        )}
      </span>
      <span className="stop-actions">
        {!isStart && (
          <button type="button" className="lnk" onClick={() => dispatch({ type: 'SET_START', id: location.id })}>
            Make start
          </button>
        )}
        <button
          type="button"
          className="lnk"
          onClick={() => {
            setName(location.name);
            setEditing(true);
          }}
        >
          Rename
        </button>
        <button
          type="button"
          className="lnk"
          aria-pressed={replacing}
          onClick={() => dispatch({ type: replacing ? 'CANCEL_REPLACE' : 'START_REPLACE', id: location.id })}
        >
          {replacing ? 'Cancel' : 'Replace'}
        </button>
        <button
          type="button"
          className="lnk danger"
          aria-label={`Remove ${location.name}`}
          onClick={() => dispatch({ type: 'REMOVE_LOCATION', id: location.id })}
        >
          Remove
        </button>
      </span>
    </li>
  );
}

export default function TripPanel() {
  const { state, dispatch } = useAppState();
  const { trip } = state;
  const count = trip.locations.length;
  const start = trip.locations.find((l) => l.id === trip.startId);
  const others = trip.locations.filter((l) => l.id !== trip.startId);
  const ordered = start ? [start, ...others] : others;
  const replacing = trip.locations.find((l) => l.id === trip.replacingId);

  return (
    <section className="card" aria-labelledby="trip-title">
      <h2 id="trip-title">Your trip</h2>
      <p className="counter" aria-live="polite">
        <span className="dots" aria-hidden="true">
          {Array.from({ length: MAX_LOCATIONS }, (_, i) => (
            <span key={i} className={i < count ? 'on' : ''} />
          ))}
        </span>
        <span>
          <b>{count}</b> / {MAX_LOCATIONS} locations selected
        </span>
      </p>
      <p className="small mut" style={{ marginTop: 4 }}>
        Choose exactly {MAX_LOCATIONS} places, including the start. The trip returns to the start; that is not a sixth stop.
      </p>

      <LocationSearch />

      {replacing && (
        <div className="notice info" role="status">
          <span>
            Pick a search result or click the map to replace <b>{replacing.name}</b>.
          </span>
          <button type="button" aria-label="Cancel replace" onClick={() => dispatch({ type: 'CANCEL_REPLACE' })}>
            ×
          </button>
        </div>
      )}
      {trip.notice && (
        <div className={`notice ${trip.notice.kind}`} role={trip.notice.kind === 'error' ? 'alert' : 'status'}>
          <span>{trip.notice.text}</span>
          <button type="button" aria-label="Dismiss" onClick={() => dispatch({ type: 'DISMISS_NOTICE' })}>
            ×
          </button>
        </div>
      )}

      <ul className="stops" aria-label="Selected locations, start first">
        {ordered.map((l, i) => (
          <StopRow
            key={l.id}
            location={l}
            label={l.id === trip.startId ? 'S' : String(start ? i : i + 1)}
            isStart={l.id === trip.startId}
            replacing={l.id === trip.replacingId}
            dispatch={dispatch}
          />
        ))}
        {Array.from({ length: MAX_LOCATIONS - count }, (_, i) => (
          <li key={`empty-${i}`} className="empty">
            Empty slot
          </li>
        ))}
      </ul>
    </section>
  );
}
