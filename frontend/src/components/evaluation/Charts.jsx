import { ALGORITHMS, ALGORITHM_KEYS } from '../../lib/algorithms.js';
import { gapPercent } from '../../lib/evaluation.js';
import { isNum, km, pct, seconds } from '../../lib/format.js';

function BarChart({ title, items, format, note }) {
  const max = Math.max(...items.filter((i) => isNum(i.value)).map((i) => i.value), 0) || 1;
  return (
    <section className="card">
      <h2>{title}</h2>
      <div className="bars">
        {items.map((item) => (
          <div className="bar" key={item.key}>
            <span>{ALGORITHMS[item.key].short}</span>
            <div className="tr" role="img" aria-label={`${ALGORITHMS[item.key].short}: ${isNum(item.value) ? format(item.value) : item.missing}`}>
              {isNum(item.value) && (
                <div
                  className="fl"
                  style={{ width: `${Math.max((item.value / max) * 100, item.value > 0 ? 1.5 : 0)}%`, background: ALGORITHMS[item.key].colorVar }}
                />
              )}
            </div>
            <span className="val tnum">{isNum(item.value) ? format(item.value) : item.missing}</span>
          </div>
        ))}
      </div>
      {note && <p className="foot">{note}</p>}
    </section>
  );
}

export default function Charts({ results, availability }) {
  const missing = (key, fallback = '—') =>
    availability[key] === false ? 'Unavailable' : !results[key] ? 'Not run' : fallback;
  const items = (fn, fallback) =>
    ALGORITHM_KEYS.map((key) => ({ key, value: results[key] ? fn(key) : null, missing: missing(key, fallback) }));
  return (
    <div className="charts">
      <BarChart title="Route distance" items={items((k) => results[k].result.distance_km, 'No tour')} format={(v) => km(v)} />
      <BarChart
        title="Gap to exact optimum"
        items={items((k) => gapPercent(k, results))}
        format={(v) => pct(v, 2)}
        note="Relative to Brute Force on the same matrix."
      />
      <BarChart
        title="Execution time"
        items={items((k) => results[k].result.execution_time_s)}
        format={(v) => seconds(v)}
        note="Backend wall-clock. Brute Force enumerates 24 tours; QAOA simulates and optimizes a 16-qubit circuit. Not a measure of quantum advantage."
      />
    </div>
  );
}
