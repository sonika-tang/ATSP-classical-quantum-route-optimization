import { ALGORITHM_KEYS } from '../../lib/algorithms.js';
import { shortName, time } from '../../lib/format.js';
import { useAppState } from '../../state/AppState.jsx';
import { currentMatrix, currentResults, runsInOrder } from '../../state/selectors.js';
import AlgorithmDetails from './AlgorithmDetails.jsx';
import Charts from './Charts.jsx';
import ComparisonTable from './ComparisonTable.jsx';
import ExportMenu from './ExportMenu.jsx';
import KpiCards from './KpiCards.jsx';
import RunHistory from './RunHistory.jsx';

export default function EvaluationPage() {
  const { state } = useAppState();
  const matrix = currentMatrix(state);
  const results = currentResults(state);
  const runs = runsInOrder(state);
  const availability = Object.fromEntries(
    ALGORITHM_KEYS.map((key) => [key, state.capabilities.data?.algorithms?.[key]?.available ?? true]),
  );
  const any = ALGORITHM_KEYS.some((key) => results[key]);

  return (
    <>
      <div className="evhead">
        <div>
          <h1>Evaluation</h1>
          <p className="mut small">
            {matrix
              ? `${matrix.locations.map((l) => shortName(l.name, 18)).join(' · ')} — matrix ${matrix.matrix_id}, ${time(matrix.created_at)}`
              : 'Nothing to compare yet'}
          </p>
        </div>
        <ExportMenu matrix={matrix} results={results} runs={runs} availability={availability} disabled={!matrix || !any} />
      </div>

      {!matrix || !any ? (
        <section className="card empty-state sec">
          <h2>No results for the current matrix</h2>
          <p className="mut" style={{ margin: '6px 0 16px' }}>
            {matrix
              ? 'Run an algorithm on the Route Planner page.'
              : 'Select five locations, generate the distance matrix, then run the algorithms.'}{' '}
            Only results computed on the same matrix snapshot are compared.
          </p>
          <a className="btn" href="#planner">
            Go to Route Planner
          </a>
        </section>
      ) : (
        <>
          <KpiCards results={results} />
          <Charts results={results} availability={availability} />
          <ComparisonTable results={results} availability={availability} />
          <AlgorithmDetails results={results} matrix={matrix} capabilities={state.capabilities.data} />
        </>
      )}
      <RunHistory runs={runs} currentMatrixId={matrix?.matrix_id} />
    </>
  );
}
