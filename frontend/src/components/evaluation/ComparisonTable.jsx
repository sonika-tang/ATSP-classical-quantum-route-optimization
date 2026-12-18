import { useState } from 'react';
import { ALGORITHMS, ALGORITHM_KEYS } from '../../lib/algorithms.js';
import { comparisonRows } from '../../lib/evaluation.js';
import AlgorithmSwatch from '../AlgorithmSwatch.jsx';

export default function ComparisonTable({ results, availability }) {
  const [all, setAll] = useState(false);
  const rows = comparisonRows(results, availability).filter((row) => all || row.group === 'core');
  return (
    <section className="card sec">
      <h2>Side by side</h2>
      <p className="small mut">Every value comes from the Python backend for the same matrix snapshot. N/A = the metric does not apply.</p>
      <div className="scroll">
        <table className="data stack" style={{ marginTop: 8 }}>
          <thead>
            <tr>
              <th scope="col">Metric</th>
              {ALGORITHM_KEYS.map((key) => (
                <th scope="col" key={key}>
                  <AlgorithmSwatch algorithm={key} />
                  {ALGORITHMS[key].short}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.key}>
                <td className="h" title={row.note}>
                  <b style={{ fontWeight: 500 }}>{row.label}</b>
                </td>
                {ALGORITHM_KEYS.map((key) => {
                  const c = row.cells[key];
                  return (
                    <td key={key} data-label={ALGORITHMS[key].short} className={c.na || c.missing || c.unavailable ? 'na' : 'tnum'}>
                      {c.text}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <button type="button" className="toggle" onClick={() => setAll(!all)}>
        {all ? 'Show fewer metrics' : 'Show all metrics'}
      </button>
    </section>
  );
}
