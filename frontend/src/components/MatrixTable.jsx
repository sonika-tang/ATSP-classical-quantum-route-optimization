// Row and column labels: S for the start (index 0), then the matrix order 1..n-1.
const head = (i) => (i === 0 ? 'S' : String(i));

export default function MatrixTable({ matrix }) {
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
