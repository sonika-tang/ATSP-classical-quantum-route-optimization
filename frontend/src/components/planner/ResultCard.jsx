import { ALGORITHMS, ALGORITHM_KEYS, MAX_LOCATIONS } from '../../lib/algorithms.js';
import { gapPercent, thresholdSource } from '../../lib/evaluation.js';
import { isNum, km, num, pct, seconds, shortName } from '../../lib/format.js';
import { describeOptimizer } from '../../lib/optimizerOptions.js';
import { useAppState } from '../../state/AppState.jsx';
import { currentMatrix, currentResults } from '../../state/selectors.js';
import AlgorithmSwatch from '../AlgorithmSwatch.jsx';

function Legs({ route, matrix }) {
  return (
    <ol className="legs">
      {route.slice(0, -1).map((a, i) => {
        const b = route[i + 1];
        return (
          <li key={`${a}-${b}`}>
            <span className="i">{i + 1}</span>
            <span>
              {shortName(matrix.locations[a].name)} <span className="mut">→</span> {shortName(matrix.locations[b].name)}
            </span>
            <b className="tnum">{km(matrix.distances_km[a][b])}</b>
          </li>
        );
      })}
    </ol>
  );
}

function AlgorithmResult({ algorithm, result, results, matrix }) {
  const meta = ALGORITHMS[algorithm];
  const gap = gapPercent(algorithm, results);
  let sub;
  if (algorithm === 'brute_force') sub = `Exact shortest route · ${result.tours_evaluated} tours checked`;
  else if (result.route) sub = gap === 0 ? 'Matches the exact optimum' : `${pct(gap, 2)} longer than the exact optimum`;
  else sub = algorithm === 'qaoa' ? 'No valid tour among the measured samples' : 'No tour found';

  return (
    <>
      <div className="card-head">
        <h2>
          <AlgorithmSwatch algorithm={algorithm} />
          {meta.label}
        </h2>
        <span className="small mut">{seconds(result.execution_time_s)}</span>
      </div>
      <div className="big tnum">{result.route ? km(result.distance_km) : '—'}</div>
      <p className="sub">{sub}</p>
      {result.route && <Legs route={result.route} matrix={matrix} />}
      {algorithm === 'qaoa' && (
        <div className="energy">
          <div>
            Valid tours: <b>{pct(result.valid_rate_percent)}</b> of {result.shots.toLocaleString()} shots · optimal tour{' '}
            {pct(result.optimal_frequency_percent, 2)}
          </div>
          <div>
            Final penalized energy <b className="tnum">{num(result.energy.final, 3)}</b> (QUBO/Ising energy with penalties, not a
            distance) · λ = {num(result.penalty.weight, 4)} ({result.penalty.mode})
            {!result.penalty.above_sufficient_bound && <b className="text-bad"> below the sufficient bound</b>}
          </div>
          <div className="mut">
            {describeOptimizer(result.optimizer)}: {result.optimizer.termination.replaceAll('_', ' ')}
            {result.optimizer.circuit_executions != null &&
              ` · ${result.optimizer.circuit_executions} / ${result.optimizer.evaluation_budget} circuit executions`}{' '}
            · {result.simulator?.simulator} simulator · seed {result.seed}
          </div>
        </div>
      )}
      {algorithm === 'grover' && (
        <div className="energy">
          {isNum(result.iterations) ? (
            <div>
              Success (≤ K): <b>{pct(result.success_probability_percent)}</b> of {result.shots.toLocaleString()} shots · theory{' '}
              {pct(result.theory_success_percent)} · {result.iterations} iteration{result.iterations === 1 ? '' : 's'} (
              {result.iterations_source})
            </div>
          ) : (
            <div>No tour has distance ≤ K, so no circuit was run.</div>
          )}
          <div className="mut">
            K = {km(result.threshold_km, 3)} ({thresholdSource(result)}) · {result.marked_tours} of {result.total_tours} tours ≤ K
            · K and the marked-tour count come from brute-force preprocessing
          </div>
        </div>
      )}
      <p className="foot">{meta.guarantee}.</p>
    </>
  );
}

export default function ResultCard() {
  const { state } = useAppState();
  const matrix = currentMatrix(state);
  const results = currentResults(state);
  const view = state.ui.view;
  const any = ALGORITHM_KEYS.some((k) => results[k]);

  if (!matrix || !any) {
    const done = [state.trip.locations.length === MAX_LOCATIONS, Boolean(matrix), any];
    return (
      <section className="card" aria-live="polite">
        <h2>Route</h2>
        <ol className="howto">
          {[`Select ${MAX_LOCATIONS} locations and a start`, 'Generate the distance matrix', 'Run an algorithm or compare all'].map((t, i) => (
            <li key={t} className={done[i] ? 'done' : ''}>
              <b>{done[i] ? '✓' : i + 1}</b>
              {t}
            </li>
          ))}
        </ol>
      </section>
    );
  }

  if (view === 'compare' || !results[view]) {
    return (
      <section className="card" aria-live="polite">
        <h2>Compare routes</h2>
        <ul className="cmp">
          {ALGORITHM_KEYS.map((key) => {
            const r = results[key]?.result;
            return (
              <li key={key}>
                <AlgorithmSwatch algorithm={key} />
                <span>{ALGORITHMS[key].short}</span>
                <b className="tnum">{r ? (r.route ? km(r.distance_km) : 'no tour') : 'not run'}</b>
              </li>
            );
          })}
        </ul>
        <a className="small" href="#evaluation" style={{ display: 'inline-block', marginTop: 12 }}>
          See the full evaluation →
        </a>
      </section>
    );
  }

  return (
    <section className="card" aria-live="polite">
      <AlgorithmResult algorithm={view} result={results[view].result} results={results} matrix={matrix} />
      <a className="small" href="#evaluation" style={{ display: 'inline-block', marginTop: 4 }}>
        Compare algorithms →
      </a>
    </section>
  );
}
