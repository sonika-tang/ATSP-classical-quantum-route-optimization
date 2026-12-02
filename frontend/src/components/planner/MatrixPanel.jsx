import { MAX_LOCATIONS } from '../../lib/algorithms.js';
import { shortName, time } from '../../lib/format.js';
import { useAppState } from '../../state/AppState.jsx';
import { canGenerateMatrix, currentMatrix } from '../../state/selectors.js';

const head = (i) => (i === 0 ? 'S' : String(i));

export function MatrixTable({ matrix }) {
  const unreachable = new Set(matrix.unreachable_pairs.map((p) => `${p.from}-${p.to}`));
  return (
    <>
      <div className="scroll">
        <table className="mtx tnum" aria-label="Distance matrix in km, row = from, column = to">
          <thead>
            <tr>
              <th scope="col">From \ To</th>
              {matrix.locations.map((l) => (
                <th key={l.id} scope="col" title={l.name}>
                  {head(l.index)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {matrix.distances_km.map((row, i) => (
              <tr key={matrix.locations[i].id}>
                <th scope="row" title={matrix.locations[i].name} style={{ textAlign: 'left', fontWeight: 500 }}>
                  {head(i)}
                </th>
                {row.map((v, j) =>
                  i === j ? (
                    <td key={j} className="d">
                      —
                    </td>
                  ) : unreachable.has(`${i}-${j}`) ? (
                    <td key={j} className="miss" title="No road route">
                      none
                    </td>
                  ) : (
                    <td key={j}>{v.toFixed(2)}</td>
                  ),
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <ul className="legend-list">
        {matrix.locations.map((l) => (
          <li key={l.id}>
            <b>{head(l.index)}</b> {l.name}
            {l.index === 0 ? ' (start and end)' : ''}
          </li>
        ))}
      </ul>
    </>
  );
}

export default function MatrixPanel() {
  const { state, actions } = useAppState();
  const { matrix: m, trip } = state;
  const matrix = currentMatrix(state);
  const ready = canGenerateMatrix(state);
  const missing = MAX_LOCATIONS - trip.locations.length;

  return (
    <section className="card" aria-labelledby="matrix-title">
      <div className="card-head">
        <h2 id="matrix-title">Distance matrix</h2>
        {matrix && <span className="small mut">km · row = from, column = to</span>}
      </div>
      <button type="button" className="btn primary block" style={{ marginTop: 12 }} disabled={!ready} onClick={actions.generateMatrix}>
        {m.status === 'loading' ? (
          <>
            <span className="spin" /> Requesting road distances…
          </>
        ) : matrix ? (
          'Regenerate Distance Matrix'
        ) : (
          'Generate Distance Matrix'
        )}
      </button>
      {!matrix && m.status !== 'loading' && (
        <p className={`hint ${m.status === 'error' ? 'bad' : ''}`} role="status">
          {m.status === 'error'
            ? m.error?.message
            : m.note
              ? m.note
              : missing > 0
                ? `Select ${missing} more location${missing > 1 ? 's' : ''} first.`
                : 'Builds a 5 × 5 directed road-distance matrix with OSRM.'}
        </p>
      )}

      {matrix && (
        <>
          {!matrix.complete && (
            <div className="notice error" role="alert">
              <span>
                No road route for:{' '}
                {matrix.unreachable_pairs.map((p) => `${shortName(p.from_name)} → ${shortName(p.to_name)}`).join(', ')}.
                Distances are never estimated, so algorithms cannot run. Replace a location and regenerate.
              </span>
            </div>
          )}
          {matrix.warnings.map((w) => (
            <div className="notice info" key={w}>
              <span>{w}</span>
            </div>
          ))}
          <MatrixTable matrix={matrix} />
          <dl className="meta">
            <dt>Matrix ID</dt>
            <dd>
              <code>{matrix.matrix_id}</code>
            </dd>
            <dt>Generated</dt>
            <dd>{time(matrix.created_at)}</dd>
            <dt>Provider</dt>
            <dd>
              OSRM {matrix.provider.service} API, profile {matrix.provider.profile}
            </dd>
            <dt>Directed</dt>
            <dd>{matrix.asymmetric_pairs ?? '—'} of 10 pairs differ by direction</dd>
          </dl>
          <p className="foot">Road data {matrix.provider.attribution}.</p>
        </>
      )}
    </section>
  );
}
