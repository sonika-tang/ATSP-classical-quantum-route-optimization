import { ALGORITHMS, ALGORITHM_KEYS } from '../../lib/algorithms.js';
import { useAppState } from '../../state/AppState.jsx';
import AlgorithmSwatch from '../AlgorithmSwatch.jsx';
import { currentResults } from '../../state/selectors.js';

export default function RouteViewTabs() {
  const { state, dispatch } = useAppState();
  const results = currentResults(state);
  const withRoute = ALGORITHM_KEYS.filter((key) => results[key]?.result?.route);
  return (
    <div className="vtabs" role="group" aria-label="Route shown on the map">
      {ALGORITHM_KEYS.map((key) => (
        <button
          key={key}
          type="button"
          aria-pressed={state.ui.view === key}
          disabled={!results[key]}
          onClick={() => dispatch({ type: 'SET_VIEW', view: key })}
        >
          <AlgorithmSwatch algorithm={key} />
          {ALGORITHMS[key].short}
        </button>
      ))}
      <button
        type="button"
        aria-pressed={state.ui.view === 'compare'}
        disabled={withRoute.length < 2}
        onClick={() => dispatch({ type: 'SET_VIEW', view: 'compare' })}
      >
        Compare
      </button>
    </div>
  );
}
