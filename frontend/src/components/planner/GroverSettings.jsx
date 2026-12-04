// Grover settings: only fields the backend's GroverConfig accepts (threshold_km, iterations,
// shots, seed). Bounds come from GET /api/capabilities -> algorithms.grover.parameters. The oracle
// (threshold_oracle), the search space (valid tours) and the simulator (Aer, matrix product
// state) are fixed by the backend and shown read-only.
import { useAppState } from '../../state/AppState.jsx';
import { GROVER_MAX_ITERATIONS } from '../../state/appReducer.js';
import { groverIterationsMode } from '../../state/selectors.js';
import { NumberField } from './QaoaSettings.jsx';

export default function GroverSettings({ disabled }) {
  const { state, dispatch } = useAppState();
  const g = state.config.grover;
  const caps = state.capabilities.data?.algorithms?.grover;
  const limits = caps?.parameters ?? {};
  const maxIterations = limits.iterations?.maximum ?? GROVER_MAX_ITERATIONS;
  const mode = groverIterationsMode(g);
  const set = (patch) => dispatch({ type: 'SET_CONFIG', algorithm: 'grover', patch });

  const setMode = (next) =>
    set(next === 'manual' ? { iterationsMode: 'manual', iterations: g.iterations === '' ? '1' : g.iterations } : { iterationsMode: 'auto' });

  return (
    <fieldset className="fields" disabled={disabled} style={{ border: 0, padding: 0, margin: '12px 0 0' }}>
      <legend className="visually-hidden">Grover settings</legend>
      <section aria-labelledby="g-fixed-title" style={{ marginTop: 4 }}>
        <h3 id="g-fixed-title" className="small" style={{ margin: '0 0 4px' }}>
          Fixed configuration
        </h3>
        <dl className="meta" aria-label="Fixed Grover configuration" style={{ marginTop: 0 }}>
          <dt>Oracle</dt>
          <dd>Threshold oracle (distance matrix and K only)</dd>
          <dt>Search space</dt>
          <dd>Valid tours only (24 for 5 locations)</dd>
          <dt>Simulator</dt>
          <dd>{caps?.simulator ? `${caps.simulator.name === 'aer' ? 'Aer' : caps.simulator.name}, ${caps.simulator.method?.replaceAll('_', ' ')}` : 'Aer'}</dd>
        </dl>
      </section>
      <div className="grid2">
        <NumberField
          id="g-threshold"
          label="Threshold K (km)"
          value={g.thresholdKm}
          limits={limits.threshold_km}
          step={0.001}
          placeholder="Auto: shortest tour"
          onChange={(v) => set({ thresholdKm: v })}
          hint="Grover looks for a tour with distance ≤ K. Empty: K = the shortest tour (from brute force)."
        />
        <NumberField id="g-shots" label="Shots" value={g.shots} limits={limits.shots} onChange={(v) => set({ shots: v })} />
      </div>
      <div className="grid2">
        <div className="field">
          <label htmlFor="g-iter-mode">Iterations</label>
          <select id="g-iter-mode" value={mode} onChange={(e) => setMode(e.target.value)}>
            <option value="auto">Automatic (optimal count)</option>
            <option value="manual">Manual (0–{maxIterations})</option>
          </select>
        </div>
        <NumberField
          id="g-iterations"
          label="Manual iterations"
          value={mode === 'manual' ? g.iterations : ''}
          limits={{ minimum: limits.iterations?.minimum ?? 0, maximum: maxIterations }}
          placeholder="Automatic"
          disabled={mode !== 'manual'}
          onChange={(v) => set({ iterations: v })}
        />
      </div>
      <p className="fh">
        {mode === 'auto'
          ? 'Automatic: the backend uses the optimal number of oracle + diffuser rounds for the marked tours among the 24 valid tours.'
          : `Manual: exactly this many oracle + diffuser rounds (0–${maxIterations}); too many rounds overshoot and lower the success probability.`}
      </p>
      <div className="grid2">
        <NumberField
          id="g-seed"
          label="Seed"
          value={g.seed}
          limits={limits.seed}
          placeholder="Random (recorded)"
          onChange={(v) => set({ seed: v })}
          hint="Same seed, same settings and matrix: the same measurements."
        />
      </div>
      <p className="fh">
        Classical preprocessing: brute force evaluates the tours to set the default K and to count the marked tours used for
        the automatic iterations. The oracle itself receives only the distance matrix and K.
      </p>
    </fieldset>
  );
}
