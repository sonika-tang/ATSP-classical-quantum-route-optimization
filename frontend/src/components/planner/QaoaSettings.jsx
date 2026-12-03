// Only parameters solver.run_qaoa accepts; bounds come from GET /api/capabilities.
// The optimizer, simulator and initialization are NOT user settings: the backend fixes them to
// the configuration selected by the optimizer x simulator benchmark and reports it in
// capabilities.algorithms.qaoa.fixed_configuration, shown here read-only.
import { useAppState } from '../../state/AppState.jsx';
import { qaoaFixedConfiguration } from '../../state/selectors.js';

/** Read-only summary of the benchmark-selected configuration (no placeholders). */
function FixedConfiguration({ depth }) {
  const { state } = useAppState();
  const status = state.capabilities.status;
  const fixed = qaoaFixedConfiguration(state);

  if (!fixed) {
    return (
      <p className="fh" role="status">
        {status === 'error' ? 'Backend unavailable: QAOA configuration unknown.' : 'Loading QAOA configuration…'}
      </p>
    );
  }
  return (
    <section aria-labelledby="q-fixed-title" style={{ marginTop: 4 }}>
      <h3 id="q-fixed-title" className="small" style={{ margin: '0 0 4px' }}>
        Fixed configuration
      </h3>
      <dl className="meta" aria-label="Fixed QAOA configuration" style={{ marginTop: 0 }}>
        <dt>Classical optimizer</dt>
        <dd>{fixed.optimizer_label}</dd>
        <dt>Simulator</dt>
        <dd>{fixed.simulator_label}</dd>
        <dt>Initialization</dt>
        <dd>{fixed.initialization_label}</dd>
        <dt>QAOA depth</dt>
        <dd>p = {depth === '' ? '—' : depth}</dd>
      </dl>
      <p className="fh" title={fixed.simulator_kind}>
        Selected by benchmark {fixed.benchmark_id}. {fixed.summary} Not user-configurable.
      </p>
    </section>
  );
}

function NumberField({ id, label, value, limits, onChange, placeholder, hint, step = 1 }) {
  return (
    <div className="field">
      <label htmlFor={id}>{label}</label>
      <input
        id={id}
        type="number"
        inputMode="decimal"
        min={limits?.minimum}
        max={limits?.maximum}
        step={step}
        value={value}
        placeholder={placeholder}
        onChange={(e) => onChange(e.target.value)}
      />
      {hint && <div className="fh">{hint}</div>}
    </div>
  );
}

export default function QaoaSettings({ disabled }) {
  const { state, dispatch } = useAppState();
  const q = state.config.qaoa;
  const caps = state.capabilities.data?.algorithms?.qaoa;
  const limits = caps?.parameters ?? {};
  const set = (patch) => dispatch({ type: 'SET_CONFIG', algorithm: 'qaoa', patch });

  return (
    <fieldset className="fields" disabled={disabled} style={{ border: 0, padding: 0, margin: '12px 0 0' }}>
      <legend className="visually-hidden">QAOA settings</legend>
      <FixedConfiguration depth={q.p} />
      <div className="grid2">
        <NumberField id="q-p" label="Depth p" value={q.p} limits={limits.p} onChange={(v) => set({ p: v })} />
        <NumberField id="q-shots" label="Shots" value={q.shots} limits={limits.shots} onChange={(v) => set({ shots: v })} />
      </div>
      <div className="grid2">
        <NumberField
          id="q-maxiter"
          label="Evaluation budget / restart"
          value={q.maxiter}
          limits={limits.maxiter}
          onChange={(v) => set({ maxiter: v })}
          hint="Circuit executions per restart."
        />
        <NumberField id="q-restarts" label="Restarts" value={q.restarts} limits={limits.restarts} onChange={(v) => set({ restarts: v })} />
      </div>
      <div className="grid2">
        <NumberField id="q-seed" label="Seed" value={q.seed} limits={limits.seed} placeholder="Random (recorded)" onChange={(v) => set({ seed: v })} />
      </div>
      <div className="grid2">
        <div className="field">
          <label htmlFor="q-pen">Penalty λ</label>
          <select id="q-pen" value={q.penaltyMode} onChange={(e) => set({ penaltyMode: e.target.value })}>
            <option value="suggested">Suggested for this matrix</option>
            <option value="custom">Custom value</option>
          </select>
        </div>
        {q.penaltyMode === 'custom' && (
          <NumberField id="q-penv" label="λ value" value={q.penaltyValue} step={0.5} onChange={(v) => set({ penaltyValue: v })} placeholder="e.g. 40" />
        )}
      </div>
      <p className="fh">
        Suggested λ = 1.25 × the sufficient bound C<sub>max</sub>/P<sub>min</sub>, computed by penalty.analyze_penalty for this
        matrix. A custom λ below the bound is allowed but flagged.
      </p>
    </fieldset>
  );
}
