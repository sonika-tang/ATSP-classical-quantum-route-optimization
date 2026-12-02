import { ALGORITHMS } from '../../lib/algorithms.js';
import { km, time } from '../../lib/format.js';

export default function RunHistory({ runs, currentMatrixId }) {
  return (
    <section className="card sec">
      <h2>Run history</h2>
      <p className="small mut">
        Runs started in this browser tab. The backend keeps them in memory only, so they disappear when the API server restarts.
      </p>
      {runs.length === 0 ? (
        <p className="small mut" style={{ marginTop: 10 }}>
          No runs yet.
        </p>
      ) : (
        <div className="scroll">
          <table className="data stack" style={{ marginTop: 8 }}>
            <thead>
              <tr>
                <th>Run</th>
                <th>Started</th>
                <th>Matrix</th>
                <th>Results</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {runs.map((run) => (
                <tr key={run.run_id}>
                  <td data-label="Run">
                    <code>{run.run_id}</code>
                  </td>
                  <td data-label="Started">{time(run.created_at)}</td>
                  <td data-label="Matrix">
                    <code>{run.matrix_id}</code>
                    {run.matrix_id === currentMatrixId ? ' (current)' : ''}
                  </td>
                  <td data-label="Results">
                    {run.algorithms.map((key) => {
                      const step = run.steps?.[key];
                      const sim = key === 'qaoa' && step?.result?.simulator?.simulator;
                      const opt = key === 'qaoa' && (step?.result?.optimizer?.name ?? run.config?.qaoa?.optimizer?.name);
                      return (
                        <div key={key}>
                          {ALGORITHMS[key].short}
                          {opt ? ` (${opt})` : ''}:{' '}
                          {step?.status === 'succeeded'
                            ? `${km(step.result.distance_km) ?? 'no tour'}${sim ? ` · ${sim}` : ''}`
                            : step?.error ?? step?.status ?? 'queued'}
                        </div>
                      );
                    })}
                  </td>
                  <td data-label="Status">
                    <span className={`status ${run.status}`}>{run.status.replaceAll('_', ' ')}</span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
