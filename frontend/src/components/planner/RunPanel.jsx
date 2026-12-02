import { ALGORITHMS, ALGORITHM_KEYS } from '../../lib/algorithms.js';
import { useAppState } from '../../state/AppState.jsx';
import { activeRun, algorithmAvailable, currentMatrix, qaoaOptimizerErrors, runsInOrder } from '../../state/selectors.js';
import QaoaSettings from './QaoaSettings.jsx';

const STEP_ICON = { queued: '○', running: null, succeeded: '✓', failed: '✕' };

function RunProgress({ run }) {
  return (
    <ul className="steps" aria-live="polite" aria-label="Run progress">
      {run.algorithms.map((key) => {
        const step = run.steps?.[key] ?? { status: 'queued' };
        return (
          <li key={key}>
            <span className={`st ${step.status === 'succeeded' ? 'ok' : step.status === 'failed' ? 'bad' : ''}`}>
              {step.status === 'running' ? <span className="spin" /> : STEP_ICON[step.status]}
            </span>
            <span>
              {ALGORITHMS[key].label}: {step.status}
              {step.error && <span className="err">{step.error}</span>}
            </span>
          </li>
        );
      })}
      {run.localError && (
        <li>
          <span className="st bad">✕</span>
          <span className="err">{run.localError}</span>
        </li>
      )}
    </ul>
  );
}

export default function RunPanel() {
  const { state, dispatch, actions } = useAppState();
  const matrix = currentMatrix(state);
  const selected = state.ui.selectedAlgorithm;
  const running = activeRun(state);
  const available = ALGORITHM_KEYS.filter((key) => algorithmAvailable(state, key));
  const latest = matrix ? runsInOrder(state).find((run) => run.matrix_id === matrix.matrix_id) : null;
  const grover = state.capabilities.data?.algorithms?.grover;
  const optionErrors = Object.keys(qaoaOptimizerErrors(state));
  const qaoaInvalid = optionErrors.length > 0;
  const blocked = !matrix || !matrix.complete || Boolean(running) || state.runs.starting;
  const reason = !matrix
    ? 'Generate the distance matrix first.'
    : !matrix.complete
      ? 'The matrix has unreachable pairs.'
      : running
        ? 'A run is in progress.'
        : qaoaInvalid
          ? `Fix the QAOA optimizer setting${optionErrors.length > 1 ? 's' : ''}: ${optionErrors.join(', ').replaceAll('_', ' ')}.`
          : null;

  return (
    <section className="card" aria-labelledby="run-title">
      <h2 id="run-title">Algorithms</h2>
      <div className="seg" role="group" aria-label="Algorithm to run">
        {ALGORITHM_KEYS.map((key) => (
          <button
            key={key}
            type="button"
            aria-pressed={selected === key}
            disabled={!algorithmAvailable(state, key)}
            title={!algorithmAvailable(state, key) ? state.capabilities.data?.algorithms?.[key]?.reason : undefined}
            onClick={() => dispatch({ type: 'SELECT_ALGORITHM', algorithm: key })}
          >
            <span className="sw" style={{ background: ALGORITHMS[key].colorVar }} />
            {ALGORITHMS[key].short}
          </button>
        ))}
      </div>

      {selected === 'brute_force' && (
        <p className="hint">Exact: checks all 24 tours. No parameters.</p>
      )}
      {selected === 'qaoa' && <QaoaSettings disabled={Boolean(running)} />}
      {grover && !grover.available && (
        <p className="hint" title={grover.reason}>
          Grover&apos;s algorithm is not available in this backend version yet, so it is skipped.
        </p>
      )}

      <div className="btn-row">
        <button
          type="button"
          className="btn primary"
          disabled={blocked || !algorithmAvailable(state, selected) || (selected === 'qaoa' && qaoaInvalid)}
          onClick={() => actions.startRun([selected])}
        >
          Run {ALGORITHMS[selected].short}
        </button>
        <button
          type="button"
          className="btn"
          disabled={blocked || available.length < 2 || (available.includes('qaoa') && qaoaInvalid)}
          onClick={() => actions.startRun(available)}
          title={`Runs ${available.map((k) => ALGORITHMS[k].short).join(', ')} on the same matrix snapshot`}
        >
          Compare all
        </button>
      </div>
      {reason && <p className="hint">{reason}</p>}
      {state.runs.startError && (
        <p className="hint bad" role="alert">
          {state.runs.startError.message}
        </p>
      )}
      {available.length > 0 && available.length < ALGORITHM_KEYS.length && (
        <p className="fh">
          Compare all runs {available.map((k) => ALGORITHMS[k].short).join(' and ')} (unavailable algorithms are skipped).
        </p>
      )}
      {latest && <RunProgress run={latest} />}
    </section>
  );
}
