// Comparison metrics for the Evaluation page and the exports. Pure functions.
//
// Each algorithm is measured on its own terms: Brute Force is an exact enumeration (no sampling),
// QAOA is judged by its measured samples, Grover by its threshold-search measurements. A metric
// that does not apply to an algorithm is N/A, never 0.
import { ALGORITHMS, ALGORITHM_KEYS } from './algorithms.js';
import { isNum, km, num, pct, seconds } from './format.js';
import { describeOptimizer } from './optimizerOptions.js';

const NA = { text: 'N/A', na: true };

/** Gap to the exact optimum of the SAME matrix (Brute Force), or the run's own reference. */
export function gapPercent(key, results) {
  const result = results[key]?.result;
  if (!result) return null;
  if (key === 'brute_force') return 0;
  if (!isNum(result.distance_km)) return null;
  const exact = results.brute_force?.result?.distance_km ?? result.reference_optimum_km;
  if (!isNum(exact) || exact <= 0) return null;
  return ((result.distance_km - exact) / exact) * 100;
}

function cell(text, value = null) {
  return text === null || text === undefined ? { text: '—', value: null } : { text, value };
}

/** "aer (matrix product state)" from a Grover result's simulator block, or null. */
export function groverSimulator(result) {
  const sim = result?.simulator;
  if (!sim?.name) return null;
  return sim.method ? `${sim.name} (${sim.method.replaceAll('_', ' ')})` : sim.name;
}

/** Human label of a Grover threshold source: the backend's "auto" is the shortest tour. */
export function thresholdSource(result) {
  if (result?.threshold_source === 'auto') return 'auto: shortest tour';
  if (result?.threshold_source === 'user') return 'user';
  return result?.threshold_source ?? '—';
}

/**
 * Rows of the comparison table. `availability[key]` is false for an algorithm the backend
 * does not implement. Returns [{key, label, group, note?, cells: {brute_force, qaoa, grover}}].
 */
export function comparisonRows(results, availability = {}) {
  const r = (key) => results[key]?.result;
  const rows = [
    {
      key: 'distance',
      label: 'Route distance',
      group: 'core',
      note: 'Road distance of the returned tour, summed from the matrix (km).',
      get: (key) => {
        const res = r(key);
        if (isNum(res.distance_km)) return cell(km(res.distance_km), res.distance_km);
        return cell(key === 'qaoa' ? 'No valid tour sampled' : key === 'grover' ? 'No tour found' : '—');
      },
    },
    {
      key: 'gap',
      label: 'Gap to exact optimum',
      group: 'core',
      get: (key) => {
        const gap = gapPercent(key, results);
        if (key === 'brute_force') return cell('0% (reference)', 0);
        return cell(pct(gap, 2), gap);
      },
    },
    {
      key: 'time',
      label: 'Execution time',
      group: 'core',
      note: 'Backend wall-clock time; each algorithm times different work (see timing notes).',
      get: (key) => cell(seconds(r(key).execution_time_s), r(key).execution_time_s),
    },
    {
      key: 'valid_rate',
      label: 'Valid-tour rate (samples)',
      group: 'core',
      get: (key) => (key === 'brute_force' ? NA : cell(pct(r(key).valid_rate_percent), r(key).valid_rate_percent)),
    },
    {
      key: 'optimal_frequency',
      label: 'Optimal-tour frequency',
      group: 'core',
      get: (key) =>
        key === 'qaoa' ? cell(pct(r(key).optimal_frequency_percent, 2), r(key).optimal_frequency_percent) : NA,
    },
    {
      key: 'success_probability',
      label: 'Success probability (≤ K)',
      group: 'core',
      get: (key) =>
        key === 'grover' ? cell(pct(r(key).success_probability_percent), r(key).success_probability_percent) : NA,
    },
    {
      key: 'guarantee',
      label: 'Guarantee',
      group: 'core',
      get: (key) => cell(ALGORITHMS[key].guarantee),
    },
    { key: 'kind', label: 'Type', group: 'extra', get: (key) => cell(ALGORITHMS[key].kind) },
    {
      key: 'tours',
      label: 'Tours evaluated',
      group: 'extra',
      get: (key) => (key === 'brute_force' ? cell(String(r(key).tours_evaluated), r(key).tours_evaluated) : NA),
    },
    {
      key: 'shots',
      label: 'Shots',
      group: 'extra',
      get: (key) => (key === 'brute_force' ? NA : cell(r(key).shots?.toLocaleString(), r(key).shots)),
    },
    {
      key: 'qubits',
      label: 'Qubits',
      group: 'extra',
      get: (key) => (key === 'brute_force' ? NA : cell(r(key).qubits?.toString(), r(key).qubits)),
    },
    {
      key: 'depth',
      label: 'Circuit depth',
      group: 'extra',
      get: (key) => (key === 'brute_force' ? NA : cell(r(key).circuit_depth?.toString(), r(key).circuit_depth)),
    },
    {
      key: 'gates',
      label: 'Gates (CX)',
      group: 'extra',
      get: (key) =>
        key === 'brute_force'
          ? NA
          : cell(isNum(r(key).gate_count) ? `${r(key).gate_count} (${r(key).cx_count ?? '—'})` : null, r(key).gate_count),
    },
    { key: 'p', label: 'QAOA depth p', group: 'extra', get: (key) => (key === 'qaoa' ? cell(String(r(key).p), r(key).p) : NA) },
    {
      key: 'penalty',
      label: 'Penalty λ',
      group: 'extra',
      get: (key) =>
        key === 'qaoa'
          ? cell(`${num(r(key).penalty.weight, 4)} (${r(key).penalty.mode})`, r(key).penalty.weight)
          : NA,
    },
    {
      key: 'energy',
      label: 'Final penalized energy',
      group: 'extra',
      note: 'QUBO/Ising energy including penalty terms. Not a distance.',
      get: (key) => (key === 'qaoa' ? cell(num(r(key).energy.final, 3), r(key).energy.final) : NA),
    },
    {
      key: 'simulator',
      label: 'Simulator',
      group: 'extra',
      get: (key) =>
        key === 'qaoa' ? cell(r(key).simulator?.simulator ?? null) : key === 'grover' ? cell(groverSimulator(r(key))) : NA,
    },
    {
      key: 'optimizer',
      label: 'Classical optimizer',
      group: 'core',
      get: (key) => (key === 'qaoa' ? cell(describeOptimizer(r(key).optimizer), r(key).optimizer.name) : NA),
    },
    {
      key: 'termination',
      label: 'Optimizer termination',
      group: 'extra',
      get: (key) => (key === 'qaoa' ? cell(`${r(key).optimizer.name}: ${r(key).optimizer.termination}`) : NA),
    },
    {
      key: 'executions',
      label: 'Circuit executions (budget)',
      group: 'extra',
      note: 'Every expectation value counts, including gradient circuits; this is the shared budget.',
      get: (key) => {
        if (key !== 'qaoa') return NA;
        const o = r(key).optimizer;
        if (o.circuit_executions == null) return cell(null);
        return cell(`${o.circuit_executions} / ${o.evaluation_budget}`, o.circuit_executions);
      },
    },
    {
      key: 'gradients',
      label: 'Gradient evaluations',
      group: 'extra',
      get: (key) => (key === 'qaoa' ? cell(String(r(key).optimizer.gradient_evaluations ?? 0), r(key).optimizer.gradient_evaluations ?? 0) : NA),
    },
    {
      key: 'threshold',
      label: 'Threshold K',
      group: 'extra',
      get: (key) =>
        key === 'grover'
          ? cell(isNum(r(key).threshold_km) ? `${km(r(key).threshold_km, 3)} (${thresholdSource(r(key))})` : null, r(key).threshold_km)
          : NA,
    },
    {
      key: 'marked',
      label: 'Marked tours (≤ K)',
      group: 'extra',
      note: 'Counted by classical brute-force preprocessing; the oracle itself only receives the matrix and K.',
      get: (key) =>
        key === 'grover' && isNum(r(key).marked_tours)
          ? cell(`${r(key).marked_tours} of ${r(key).total_tours}`, r(key).marked_tours)
          : key === 'grover'
            ? cell(null)
            : NA,
    },
    {
      key: 'oracle_calls',
      label: 'Grover iterations (oracle calls per shot)',
      group: 'extra',
      get: (key) =>
        key === 'grover'
          ? cell(isNum(r(key).iterations) ? `${r(key).iterations} (${r(key).iterations_source})` : 'No circuit run', r(key).iterations ?? null)
          : NA,
    },
    {
      key: 'theory_success',
      label: 'Theoretical success (≤ K)',
      group: 'extra',
      get: (key) =>
        key === 'grover' ? cell(pct(r(key).theory_success_percent), r(key).theory_success_percent ?? null) : NA,
    },
    {
      key: 'seed',
      label: 'Seed',
      group: 'extra',
      get: (key) => (key === 'brute_force' ? NA : cell(String(r(key).seed), r(key).seed)),
    },
  ];

  return rows.map(({ get, ...row }) => ({
    ...row,
    cells: Object.fromEntries(
      ALGORITHM_KEYS.map((key) => {
        if (availability[key] === false) return [key, { text: 'Unavailable', value: null, unavailable: true }];
        if (!r(key)) return [key, { text: 'Not run', value: null, missing: true }];
        return [key, get(key)];
      }),
    ),
  }));
}

/** Headline numbers. Each is null when nothing measured it. */
export function kpis(results) {
  const have = ALGORITHM_KEYS.filter((k) => results[k]?.result);
  const pick = (values, better) => values.reduce((a, b) => (a === null || better(b.v, a.v) ? b : a), null);
  const shortest = pick(
    have.filter((k) => isNum(results[k].result.distance_km)).map((k) => ({ k, v: results[k].result.distance_km })),
    (a, b) => a < b,
  );
  const fastest = pick(
    have.filter((k) => isNum(results[k].result.execution_time_s)).map((k) => ({ k, v: results[k].result.execution_time_s })),
    (a, b) => a < b,
  );
  const qaoa = results.qaoa?.result;
  const grover = results.grover?.result;
  return {
    shortest,
    fastest,
    qaoaValidRate: qaoa && isNum(qaoa.valid_rate_percent) ? qaoa.valid_rate_percent : null,
    groverSuccess: grover && isNum(grover.success_probability_percent) ? grover.success_probability_percent : null,
  };
}
