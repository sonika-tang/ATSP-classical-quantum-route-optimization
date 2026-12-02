import { ALGORITHMS } from '../../lib/algorithms.js';
import { kpis } from '../../lib/evaluation.js';
import { km, pct, seconds } from '../../lib/format.js';

function Kpi({ label, value, sub }) {
  return (
    <div className="card kpi">
      <div className="l">{label}</div>
      <div className="v tnum">{value ?? '—'}</div>
      <div className="s">{sub}</div>
    </div>
  );
}

export default function KpiCards({ results }) {
  const k = kpis(results);
  return (
    <div className="kpis">
      <Kpi label="Shortest route" value={k.shortest && km(k.shortest.v)} sub={k.shortest ? ALGORITHMS[k.shortest.k].short : 'No route yet'} />
      <Kpi
        label="Fastest run (backend)"
        value={k.fastest && seconds(k.fastest.v)}
        sub={k.fastest ? `${ALGORITHMS[k.fastest.k].short} · timings measure different work` : 'Not measured'}
      />
      <Kpi label="QAOA valid-tour rate" value={k.qaoaValidRate !== null ? pct(k.qaoaValidRate) : null} sub={k.qaoaValidRate !== null ? 'of measured shots' : 'QAOA not run'} />
      <Kpi
        label="Grover success probability"
        value={k.groverSuccess !== null ? pct(k.groverSuccess) : null}
        sub={k.groverSuccess !== null ? 'tours with distance ≤ K' : 'N/A: Grover not run'}
      />
    </div>
  );
}
