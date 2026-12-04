import { groverSimulator, thresholdSource } from '../../lib/evaluation.js';
import { isNum, km, num, pct, routeNames, seconds, time } from '../../lib/format.js';
import { describeOptimizer } from '../../lib/optimizerOptions.js';
import { MatrixTable } from '../planner/MatrixPanel.jsx';

function Sparkline({ values, label }) {
  if (!values || values.length < 2) return <p className="small mut">Not enough evaluations to plot.</p>;
  const W = 600;
  const H = 140;
  const lo = Math.min(...values);
  const hi = Math.max(...values);
  const span = hi - lo || 1;
  const points = values
    .map((v, i) => `${((i / (values.length - 1)) * W).toFixed(1)},${(H - 8 - ((v - lo) / span) * (H - 16)).toFixed(1)}`)
    .join(' ');
  return (
    <>
      <svg className="spark" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" role="img" aria-label={label}>
        <polyline points={points} fill="none" stroke="var(--qa)" strokeWidth="2" vectorEffect="non-scaling-stroke" />
      </svg>
      <p className="fh">
        {values.length} evaluations of the best restart; penalized energy from {num(values[0], 2)} to{' '}
        {num(values.at(-1), 2)} (min {num(lo, 2)}).
      </p>
    </>
  );
}

const Row = ({ label, children }) => (
  <tr>
    <td className="mut" style={{ width: '36%' }}>
      {label}
    </td>
    <td>{children}</td>
  </tr>
);

function BruteForce({ entry, matrix }) {
  const r = entry.result;
  return (
    <>
      <table className="data">
        <tbody>
          <Row label="Route">{routeNames(r.route, matrix, { short: true })}</Row>
          <Row label="Distance">{km(r.distance_km)}</Row>
          <Row label="Tours evaluated">{r.tours_evaluated} (all valid tours; ties at the optimum: {r.optimal_ties})</Row>
          <Row label="Execution time">
            {seconds(r.execution_time_s)}
            <div className="fh">{r.timing_note}</div>
          </Row>
          <Row label="Run">
            <code>{entry.run.run_id}</code> · {time(entry.run.created_at)}
          </Row>
        </tbody>
      </table>
      <h3>All {r.all_tours.length} tours</h3>
      <div className="scroll">
        <table className="data stack">
          <thead>
            <tr>
              <th className="n">#</th>
              <th>Tour</th>
              <th className="n">km</th>
            </tr>
          </thead>
          <tbody>
            {r.all_tours.map((t, i) => (
              <tr key={t.route.join('-')}>
                <td className="n" data-label="#">
                  {i + 1}
                </td>
                <td data-label="Tour">{routeNames(t.route, matrix, { short: true })}</td>
                <td className="n tnum" data-label="km">
                  {t.distance_km.toFixed(3)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}

function Qaoa({ entry, matrix }) {
  const r = entry.result;
  const sim = r.simulator ?? {};
  return (
    <>
      <table className="data">
        <tbody>
          <Row label="Best sampled valid route">{r.route ? routeNames(r.route, matrix, { short: true }) : 'None sampled'}</Row>
          <Row label="Route distance">
            {km(r.distance_km) ?? '—'}
            <div className="fh">{r.route_source}</div>
          </Row>
          <Row label="Valid-tour rate">
            {pct(r.valid_rate_percent)} ({r.valid_shots} of {r.shots} shots)
          </Row>
          <Row label="Optimal-tour frequency">
            {pct(r.optimal_frequency_percent, 2)} ({r.optimal_shots} shots
            {r.optimum_rank ? `, rank ${r.optimum_rank} among sampled bitstrings` : ', never sampled'})
          </Row>
          <Row label="Mean valid distance">
            {km(r.mean_valid_distance_km) ?? '—'} (ratio to optimum {num(r.valid_mean_cost_ratio, 3) ?? '—'})
          </Row>
          <Row label="Circuit">
            {r.qubits} qubits, p = {r.p}, depth {r.circuit_depth}, {r.gate_count} gates ({r.cx_count} CX)
          </Row>
          <Row label="Penalty λ">
            {num(r.penalty.weight, 6)} ({r.penalty.mode}); sufficient bound {num(r.penalty.sufficient_bound, 4)}, suggested{' '}
            {num(r.penalty.suggested_weight, 6)}
            {!r.penalty.above_sufficient_bound && <div className="fh" style={{ color: 'var(--bad)' }}>Below the sufficient bound: an invalid assignment may have lower energy than some valid tours.</div>}
          </Row>
          <Row label="Penalized energy">
            initial {num(r.energy.initial, 3)} → final {num(r.energy.final, 3)} (uniform superposition{' '}
            {num(r.energy.uniform_superposition, 3)}; cheapest valid state {num(r.energy.min_valid_state, 3)})
            <div className="fh">{r.energy.units}.</div>
          </Row>
          <Row label="Optimizer">
            {describeOptimizer(r.optimizer)}, {r.optimizer.initialization} start: {r.optimizer.termination} (success{' '}
            {String(r.optimizer.success)}, status {r.optimizer.status})
            <div className="fh">{r.optimizer.message}</div>
            {r.optimizer.gradient_kind && <div className="fh">Gradient: {r.optimizer.gradient_kind.replaceAll('_', ' ')}</div>}
          </Row>
          {r.optimizer.circuit_executions != null && (
            <Row label="Optimizer cost (best restart)">
              {r.optimizer.circuit_executions} of {r.optimizer.evaluation_budget} circuit executions ·{' '}
              {r.optimizer.nfev_best_restart} objective evaluations · {r.optimizer.gradient_evaluations} gradient evaluations (
              {r.optimizer.gradient_circuit_executions} gradient circuits) · {r.optimizer.primitive_calls} primitive calls ·{' '}
              {r.optimizer.iterations ?? '—'} iterations
              <div className="fh">
                Final energy {r.optimizer.energy_source === 'verified' ? 'independently re-evaluated' : 'as evaluated during the run'}
                {r.optimizer.optimizer_seed != null && ` · SPSA seed ${r.optimizer.optimizer_seed}`}
              </div>
              <div className="fh">
                Settings: <code>{JSON.stringify(r.optimizer.config)}</code>
              </div>
            </Row>
          )}
          <Row label="Simulator">
            {sim.simulator} · estimator <code>{sim.estimator}</code> · sampler <code>{sim.sampler}</code>
            <div className="fh">
              qiskit {sim.versions?.qiskit}, qiskit-aer {sim.versions?.qiskit_aer}, seed {r.seed} ({r.seed_source})
            </div>
          </Row>
          <Row label="Execution time">
            {seconds(r.execution_time_s)} (+ penalty analysis {seconds(r.timing.penalty_analysis_s)})
          </Row>
        </tbody>
      </table>
      <h3>Optimizer convergence</h3>
      <Sparkline values={r.optimizer.convergence} label="Penalized energy per optimizer evaluation" />
      <h3>Most frequent measurements</h3>
      <div className="scroll">
        <table className="data stack">
          <thead>
            <tr>
              <th>Bitstring</th>
              <th className="n">Count</th>
              <th>Decoded</th>
            </tr>
          </thead>
          <tbody>
            {r.top_samples.map((s) => (
              <tr key={s.bitstring}>
                <td data-label="Bitstring">
                  <code>{s.bitstring}</code>
                </td>
                <td className="n tnum" data-label="Count">
                  {s.count}
                </td>
                <td data-label="Decoded" className={s.valid ? '' : 'na'}>
                  {s.valid ? `${routeNames(s.route, matrix, { short: true })} (${km(s.distance_km)})` : 'invalid assignment (never scored)'}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}

/** What the default Grover configuration does classically and what the oracle receives. */
export function GroverPreprocessingNote({ result }) {
  const pre = result?.classical_preprocessing;
  return (
    <div className="small" aria-label="Grover classical preprocessing">
      <p>
        <b>Classical preprocessing.</b> Brute force evaluates
        {isNum(pre?.tours_evaluated) ? ` all ${pre.tours_evaluated}` : ' the'} tours before the circuit is built. It sets the
        default threshold K (the shortest tour) and counts the marked tours (distance ≤ K), which fixes the automatic number
        of Grover iterations and the theoretical success probability.
      </p>
      <p style={{ marginTop: 6 }}>
        The Grover oracle itself receives only the distance matrix and K: it adds each tour&apos;s road distances inside the
        circuit and marks the valid tours with distance ≤ K. Grover searches the valid-tour states only. With the default K
        the answer is already known classically, so this demonstrates amplitude amplification; it does not show Grover
        independently discovering the optimum.
      </p>
    </div>
  );
}

function Grover({ entry, matrix, capability }) {
  if (!entry) {
    return <p className="small mut">{capability?.available === false ? capability.reason : 'Not run on this matrix.'}</p>;
  }
  const r = entry.result;
  const ran = isNum(r.iterations);
  const pre = r.classical_preprocessing ?? {};
  const t = r.timing ?? {};
  return (
    <>
      <table className="data">
        <tbody>
          <Row label="Most measured tour">
            {r.route ? routeNames(r.route, matrix, { short: true }) : 'None'}
            {r.route_source && <div className="fh">{r.route_source} Not an exact classical result.</div>}
          </Row>
          <Row label="Distance">
            {km(r.distance_km) ?? '—'}
            {r.meets_threshold != null && <div className="fh">{r.meets_threshold ? 'Meets K (≤ K)' : 'Above K'}</div>}
          </Row>
          <Row label="Gap to optimum">
            {isNum(r.optimality_gap_percent) ? pct(r.optimality_gap_percent, 2) : '—'}
            {isNum(r.reference_optimum_km) && <div className="fh">Optimum {km(r.reference_optimum_km, 3)} (brute-force preprocessing)</div>}
          </Row>
          <Row label="Threshold K">
            {km(r.threshold_km, 3) ?? '—'} ({thresholdSource(r)})
            {r.threshold_rule && <div className="fh">{r.threshold_rule}</div>}
          </Row>
          <Row label="Marked tours">
            {r.marked_tours} of {r.total_tours} valid tours have distance ≤ K
          </Row>
          <Row label="Search">
            {r.search_space === 'valid_tours' ? 'Valid tours only' : r.search_space} · oracle <code>{r.oracle}</code>
          </Row>
          {ran ? (
            <>
              <Row label="Grover iterations">
                {r.iterations} ({r.iterations_source}) · {r.oracle_calls_per_shot} oracle call{r.oracle_calls_per_shot === 1 ? '' : 's'} per
                shot
              </Row>
              <Row label="Success probability (≤ K)">
                measured {pct(r.success_probability_percent)} · theory {pct(r.theory_success_percent)}
              </Row>
              <Row label="Valid measurements">
                {pct(r.valid_rate_percent)} ({isNum(r.valid_shots) ? r.valid_shots.toLocaleString() : '—'} of{' '}
                {r.shots.toLocaleString()} shots)
              </Row>
              <Row label="Simulator">
                {groverSimulator(r) ?? '—'}
                <div className="fh">
                  {r.shots.toLocaleString()} shots · seed {r.seed} ({r.seed_source})
                </div>
              </Row>
              <Row label="Circuit">
                {r.route_qubits} route qubits, {r.qubits} qubits in total · depth {r.circuit_depth} · {r.gate_count} gates (
                {r.cx_count} CX)
                {r.resources_note && <div className="fh">{r.resources_note}</div>}
              </Row>
            </>
          ) : (
            <Row label="Circuit">{r.timing_note ?? 'No circuit was run.'}</Row>
          )}
          <Row label="Execution time">
            {seconds(r.execution_time_s)}
            {ran && (
              <div className="fh">
                preprocessing {seconds(t.preprocessing_s)} · circuit build {seconds(t.circuit_build_s)} · simulation{' '}
                {seconds(t.simulation_s)} · resource count {seconds(t.resources_s)} (not included)
              </div>
            )}
          </Row>
          <Row label="Classical preprocessing">
            {pre.method ?? 'brute force'}
            {isNum(pre.seconds) && ` · ${seconds(pre.seconds)}`}
            {pre.used_for?.length > 0 && <div className="fh">Used for: {pre.used_for.join('; ')}.</div>}
          </Row>
        </tbody>
      </table>
      <div style={{ marginTop: 12 }}>
        <GroverPreprocessingNote result={r} />
      </div>
      {r.top_tours?.length > 0 && (
        <>
          <h3>Most frequent measured tours</h3>
          <div className="scroll">
            <table className="data stack">
              <thead>
                <tr>
                  <th>Tour</th>
                  <th className="n">Count</th>
                  <th className="n">km</th>
                  <th>≤ K</th>
                </tr>
              </thead>
              <tbody>
                {r.top_tours.map((tour) => (
                  <tr key={tour.route.join('-')}>
                    <td data-label="Tour">{routeNames(tour.route, matrix, { short: true })}</td>
                    <td className="n tnum" data-label="Count">
                      {tour.count}
                    </td>
                    <td className="n tnum" data-label="km">
                      {tour.distance_km.toFixed(3)}
                    </td>
                    <td data-label="≤ K">{tour.meets_threshold ? 'yes' : 'no'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </>
  );
}

export default function AlgorithmDetails({ results, matrix, capabilities }) {
  return (
    <section className="card acc sec">
      <h2 style={{ marginBottom: 8 }}>Details</h2>
      <details>
        <summary>Brute Force</summary>
        <div className="in">{results.brute_force ? <BruteForce entry={results.brute_force} matrix={matrix} /> : <p className="small mut">Not run on this matrix.</p>}</div>
      </details>
      <details>
        <summary>QAOA</summary>
        <div className="in">{results.qaoa ? <Qaoa entry={results.qaoa} matrix={matrix} /> : <p className="small mut">Not run on this matrix.</p>}</div>
      </details>
      <details>
        <summary>Grover&apos;s Algorithm</summary>
        <div className="in">
          <Grover entry={results.grover} matrix={matrix} capability={capabilities?.algorithms?.grover} />
        </div>
      </details>
      <details>
        <summary>Distance matrix and locations</summary>
        <div className="in">
          <MatrixTable matrix={matrix} />
          <table className="data" style={{ marginTop: 12 }}>
            <tbody>
              <Row label="Matrix ID">
                <code>{matrix.matrix_id}</code>
              </Row>
              <Row label="Generated">{time(matrix.created_at)}</Row>
              <Row label="Provider">
                OSRM {matrix.provider.service}, profile {matrix.provider.profile}, {matrix.units}; {matrix.provider.attribution}
              </Row>
              {matrix.locations.map((l) => (
                <Row key={l.id} label={`${l.index === 0 ? 'S' : l.index} · ${l.name}`}>
                  {l.lat.toFixed(6)}, {l.lng.toFixed(6)}
                  {l.snapped && ` (road point ${l.snapped.distance_m.toFixed(0)} m away)`}
                </Row>
              ))}
            </tbody>
          </table>
        </div>
      </details>
      <details>
        <summary>Method</summary>
        <div className="in small">
          <p>
            Visit every location once, starting and ending at the chosen start, with the least total road distance. Roads can be
            one-way, so A→B may differ from B→A (asymmetric TSP). Five locations give (5−1)! = 24 tours.
          </p>
          <p style={{ marginTop: 8 }}>
            Brute Force checks all 24 tours and is exact. QAOA minimizes a penalized QUBO energy on a simulated 16-qubit circuit
            and reports the best valid tour it measured; it is not guaranteed to find the optimum. Grover answers a threshold
            question (is there a tour ≤ K?) over the valid tours; by default K is the shortest tour, found classically by brute
            force, and its oracle receives only the matrix and K. Every answer is checked against the matrix. With 24 tours this instance is trivial
            classically, so no quantum advantage is claimed.
          </p>
        </div>
      </details>
    </section>
  );
}
