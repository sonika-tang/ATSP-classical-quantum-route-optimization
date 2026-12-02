// Submitted search (no live autocomplete, as the Nominatim usage policy requires).
import { useState } from 'react';
import { MAX_LOCATIONS } from '../../lib/algorithms.js';
import { useAppState } from '../../state/AppState.jsx';

export default function LocationSearch() {
  const { state, dispatch, actions } = useAppState();
  const { search, trip, capabilities } = state;
  const [query, setQuery] = useState('');
  const geocoder = capabilities.data?.geocoder;
  const disabled = geocoder && !geocoder.enabled;
  const full = trip.locations.length >= MAX_LOCATIONS && !trip.replacingId;
  const replacing = trip.locations.find((l) => l.id === trip.replacingId);

  const submit = (event) => {
    event.preventDefault();
    if (query.trim().length >= 2) actions.search(query);
  };

  return (
    <div>
      <form className="search" onSubmit={submit} role="search">
        <label htmlFor="place-search" className="visually-hidden">
          Search for a place
        </label>
        <input
          id="place-search"
          type="search"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder={disabled ? 'Search disabled: click the map' : 'Search a place or address'}
          disabled={disabled}
          maxLength={200}
          autoComplete="off"
        />
        <button className="btn" type="submit" disabled={disabled || query.trim().length < 2 || search.status === 'loading'}>
          {search.status === 'loading' ? <span className="spin" aria-label="Searching" /> : 'Search'}
        </button>
      </form>
      {search.status === 'error' && <p className="hint bad">{search.error?.message}</p>}
      {search.status === 'ready' && search.results.length === 0 && (
        <p className="hint">No places found for “{search.query}”.</p>
      )}
      {search.results.length > 0 && (
        <>
          <ul className="results" aria-label="Search results">
            {search.results.map((r) => {
              const chosen = trip.locations.some((l) => l.id === r.id);
              return (
                <li key={r.id}>
                  <span className="rname">
                    {r.name}
                    <small title={r.display_name}>{r.display_name}</small>
                  </span>
                  <button
                    type="button"
                    className="lnk"
                    disabled={chosen || full}
                    title={full ? `Maximum of ${MAX_LOCATIONS} locations` : undefined}
                    onClick={() => dispatch({ type: 'ADD_LOCATION', location: { ...r, source: 'search' } })}
                  >
                    {chosen ? 'Added' : replacing ? `Use instead of ${replacing.name}` : 'Add'}
                  </button>
                </li>
              );
            })}
          </ul>
          <p className="hint">
            {search.cached ? 'Cached result. ' : ''}Search by {geocoder?.provider === 'nominatim' ? 'Nominatim' : 'the geocoder'}, data ©
            OpenStreetMap contributors.{' '}
            <button type="button" className="lnk" onClick={() => dispatch({ type: 'SEARCH_CLEARED' })}>
              Clear results
            </button>
          </p>
        </>
      )}
    </div>
  );
}
