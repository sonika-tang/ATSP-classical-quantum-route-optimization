// Only parameters solver.run_qaoa accepts; bounds come from GET /api/capabilities.
import { optimizerList, optionSchema, validateOptions, visibleOptions } from '../../lib/optimizerOptions.js';
import { useAppState } from '../../state/AppState.jsx';

const label = (key) => key.replaceAll('_', ' ').replace(/^./, (c) => c.toUpperCase());

/** Optimizer dropdown plus ONLY the selected optimizer's settings, from the backend schema. */
function OptimizerFields() {
  const { state, dispatch } = useAppState();
  const caps = state.capabilities;
  const q = state.config.qaoa;
  const list = optimizerList(caps.data);
  const name = q.optimizer;
  const schema = optionSchema(caps.data, name);
  const values = q.optimizerOptions[name] ?? {};
  const errors = validateOptions(name, schema, values);
  const details = list.find((o) => o.name === name);
  const setOption = (key, value) => dispatch({ type: 'SET_OPTIMIZER_OPTION', optimizer: name, key, value });

  if (caps.status !== 'ready') {
    return (
      <div className="field">
        <label htmlFor="q-opt">Optimizer</label>
        <select id="q-opt" disabled>
          <option>{caps.status === 'error' ? 'Backend unavailable' : 'Loading optimizers…'}</option>
        </select>
      </div>
    );
  }
  return (
    <div className="fields" style={{ marginTop: 0 }}>
      <div className="field">
        <label htmlFor="q-opt">Optimizer</label>
        <select id="q-opt" value={name} onChange={(e) => dispatch({ type: 'SET_CONFIG', algorithm: 'qaoa', patch: { optimizer: e.target.value } })}>
          {list.map((o) => (
            <option key={o.name} value={o.name}>
              {o.label}
            </option>
          ))}
        </select>
        {details && (
          <div className="fh">
            {details.kind}
            {details.gradient ? ` · gradient: ${details.gradient}` : ' · no gradient'}
          </div>
        )}
      </div>
      <div className="grid2">
        {visibleOptions(name, schema, values).map(([key, spec]) => {
          const id = `opt-${name}-${key}`;
          const value = values[key] ?? '';
          if (spec.type === 'boolean') {
            return (
              <label key={key} className="field" htmlFor={id} style={{ display: 'flex', gap: 8, alignItems: 'center', minHeight: 40 }}>
                <input id={id} type="checkbox" checked={value === '' ? Boolean(spec.default) : Boolean(value)} onChange={(e) => setOption(key, e.target.checked)} />
                <span className="small">{label(key)}</span>
              </label>
            );
          }
          return (
            <div className="field" key={key}>
              <label htmlFor={id}>{label(key)}</label>
              {spec.options ? (
                <select id={id} value={value === '' ? spec.default : value} onChange={(e) => setOption(key, e.target.value)}>
                  {spec.options.map((o) => (
                    <option key={o} value={o}>
                      {o.replaceAll('_', ' ')}
                    </option>
                  ))}
                </select>
              ) : (
                <input
                  id={id}
                  type="number"
                  inputMode="decimal"
                  step="any"
                  min={spec.minimum}
                  max={spec.maximum}
                  value={value}
                  placeholder={spec.default === null || spec.default === undefined ? 'default' : String(spec.default)}
                  aria-invalid={Boolean(errors[key])}
                  onChange={(e) => setOption(key, e.target.value)}
                />
              )}
              {errors[key] ? <div className="fh" style={{ color: 'var(--bad)' }}>{errors[key]}</div> : spec.description && <div className="fh">{spec.description}</div>}
            </div>
          );
        })}
      </div>
      {name === 'ADAM' && (values.gradient ?? 'parameter_shift') === 'parameter_shift' && (
        <p className="fh">
          One exact gradient costs 2 circuit executions per parameterized gate (232 at p = 1 on 16 qubits), charged to the
          evaluation budget.
        </p>
      )}
    </div>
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
          hint="Circuit executions, shared by every optimizer."
        />
        <NumberField id="q-restarts" label="Restarts" value={q.restarts} limits={limits.restarts} onChange={(v) => set({ restarts: v })} />
      </div>
      <div className="grid2">
        <div className="field">
          <label htmlFor="q-sim">Simulator</label>
          <select id="q-sim" value={q.simulator} onChange={(e) => set({ simulator: e.target.value })}>
            <option value="aer">Aer (fast)</option>
            <option value="reference">Reference (Statevector)</option>
          </select>
        </div>
        <NumberField id="q-seed" label="Seed" value={q.seed} limits={limits.seed} placeholder="Random (recorded)" onChange={(v) => set({ seed: v })} />
      </div>
      <OptimizerFields />
      <div className="grid2">
        <div className="field">
          <label htmlFor="q-init">Initial angles</label>
          <select id="q-init" value={q.initialization} onChange={(e) => set({ initialization: e.target.value })}>
            <option value="random">Random starts</option>
            <option value="layerwise">Layerwise (INTERP)</option>
          </select>
        </div>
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
        matrix. A custom λ below the bound is allowed but flagged. Keep the same simulator for QAOA runs you compare: the
        simulators agree on energies but not on sampled counts.
      </p>
    </fieldset>
  );
}
