// Only parameters solver.run_qaoa accepts; bounds come from GET /api/capabilities.
// The optimizer (and its settings), gradient, simulator and initialization are NOT user
// settings: the backend fixes them to the benchmark-v2 deployment selection and reports them
// in capabilities.algorithms.qaoa.fixed_configuration, shown here read-only. Nothing about the
// fixed profile is hardcoded in this component.
import { useAppState } from '../../state/AppState.jsx';
import { qaoaFixedConfiguration } from '../../state/selectors.js';

/** Read-only summary of the deployed configuration (no placeholders). */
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
        {fixed.gradient_label && (
          <>
            <dt>Gradient</dt>
            <dd>
              {fixed.gradient_label}
              {fixed.finite_difference_step != null && `, h = ${fixed.finite_difference_step}`}
            </dd>
          </>
        )}
        <dt>Simulator</dt>
        <dd>{fixed.simulator_label}</dd>
        <dt>Initialization</dt>
        <dd>{fixed.initialization_label}</dd>
        <dt>QAOA depth</dt>
        <dd>p = {depth === '' ? '—' : depth}</dd>
      </dl>
      <p className="fh">{fixed.simulator_kind}.</p>
      <p className="fh">
        Selected by the benchmark {fixed.benchmark_id} deployment selection. {fixed.summary} Not user-configurable.
      </p>
    </section>
  );
}

/** The backend's per-depth minimum budget (one complete optimizer step), if it reports one. */
function minBudget(fixed, p) {
  const value = fixed?.min_budget?.[String(p)];
  return typeof value === 'number' ? value : null;
}

export function NumberField({ id, label, value, limits, onChange, placeholder, hint, step = 1, disabled = false }) {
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
        disabled={disabled}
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
  const fixed = qaoaFixedConfiguration(state);
  const needed = minBudget(fixed, q.p);
  const set = (patch) => dispatch({ type: 'SET_CONFIG', algorithm: 'qaoa', patch });

  return (
    <fieldset className="fields" disabled={disabled} style={{ border: 0, padding: 0, margin: '12px 0 0' }}>
      <legend className="visually-hidden">QAOA settings</legend>
      <FixedConfiguration depth={q.p} />
      <div className="grid2">
        <NumberField
          id="q-p"
          label="QAOA depth p"
          value={q.p}
          limits={limits.p}
          onChange={(v) => set({ p: v })}
          hint="Number of cost + mixer layers (2p angles)."
        />
        <NumberField
          id="q-shots"
          label="Measurement shots"
          value={q.shots}
          limits={limits.shots}
          onChange={(v) => set({ shots: v })}
          hint="One final measurement at the optimized angles; optimization itself is exact."
        />
      </div>
      <div className="grid2">
        <NumberField
          id="q-maxiter"
          label="Circuit-execution budget / restart"
          value={q.maxiter}
          limits={needed !== null ? { ...limits.maxiter, minimum: needed } : limits.maxiter}
          onChange={(v) => set({ maxiter: v })}
          hint={`Exact energy evaluations the optimizer may use, gradient probes included (not optimizer steps, not shots).${
            needed !== null ? ` At least ${needed} at p = ${q.p} (one complete step).` : ''
          }`}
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
