// CSV, JSON and Markdown exports. They contain only real backend results for ONE matrix
// snapshot (never placeholders), the matrix metadata, every configuration and the run history.
import { ALGORITHMS, ALGORITHM_KEYS } from './algorithms.js';
import { comparisonRows } from './evaluation.js';

const STORAGE_NOTE =
  'Run history lives in the API server memory and in this browser tab only; it is lost when either restarts.';
export const GROVER_NOTE =
  "Grover uses classical preprocessing: brute force sets the default threshold K (the shortest tour) and counts the marked tours for the automatic iteration count; the Grover oracle receives only the distance matrix and K and searches the valid tours.";

/** The complete export object (also the JSON export). */
export function buildReport({ matrix, results, runs, availability = {}, generatedAt = new Date().toISOString() }) {
  if (!matrix) throw new Error('Generate a distance matrix first.');
  const algorithms = Object.fromEntries(
    ALGORITHM_KEYS.map((key) => {
      if (availability[key] === false) return [key, { status: 'unavailable' }];
      const entry = results[key];
      if (!entry) return [key, { status: 'not_run' }];
      return [
        key,
        {
          status: 'succeeded',
          run_id: entry.run.run_id,
          run_created_at: entry.run.created_at,
          run_finished_at: entry.run.finished_at,
          config: entry.run.config?.[key] ?? {},
          result: entry.result,
        },
      ];
    }),
  );
  return {
    report: 'ATSP Route Optimization evaluation',
    generated_at: generatedAt,
    notes: [
      'All results were computed by the Python backend on the matrix snapshot below.',
      'QAOA energies are penalized QUBO/Ising energies, not route distances.',
      GROVER_NOTE,
      'No quantum advantage is claimed: Brute Force solves 5 locations exactly.',
      STORAGE_NOTE,
    ],
    matrix: {
      matrix_id: matrix.matrix_id,
      created_at: matrix.created_at,
      provider: matrix.provider,
      units: matrix.units,
      directed: matrix.directed,
      start_id: matrix.start_id,
      order: matrix.order,
      selection_order: matrix.selection_order,
      locations: matrix.locations,
      distances_km: matrix.distances_km,
      unreachable_pairs: matrix.unreachable_pairs,
      warnings: matrix.warnings,
    },
    algorithms,
    comparison: comparisonRows(results, availability).map((row) => ({
      metric: row.label,
      ...Object.fromEntries(ALGORITHM_KEYS.map((key) => [key, row.cells[key].text])),
    })),
    run_history: runs
      .filter((run) => run.matrix_id === matrix.matrix_id)
      .map((run) => ({
        run_id: run.run_id,
        matrix_id: run.matrix_id,
        created_at: run.created_at,
        finished_at: run.finished_at,
        status: run.status,
        algorithms: run.algorithms,
        config: run.config,
        steps: Object.fromEntries(
          Object.entries(run.steps ?? {}).map(([key, step]) => [
            key,
            { status: step.status, error: step.error ?? null, distance_km: step.result?.distance_km ?? null },
          ]),
        ),
      })),
  };
}

export const toJson = (report) => `${JSON.stringify(report, null, 2)}\n`;

const csvCell = (value) => {
  const text = value === null || value === undefined ? '' : String(value);
  return /[",\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
};
const csvLine = (cells) => cells.map(csvCell).join(',');

export function toCsv(report) {
  const names = report.matrix.locations.map((l) => l.name);
  const lines = [
    csvLine(['Metric', ...ALGORITHM_KEYS.map((k) => ALGORITHMS[k].short)]),
    ...report.comparison.map((row) => csvLine([row.metric, ...ALGORITHM_KEYS.map((k) => row[k])])),
    csvLine(['Status', ...ALGORITHM_KEYS.map((k) => report.algorithms[k].status)]),
    csvLine(['Run ID', ...ALGORITHM_KEYS.map((k) => report.algorithms[k].run_id ?? '')]),
    '',
    csvLine(['Matrix ID', report.matrix.matrix_id]),
    csvLine(['Generated', report.matrix.created_at]),
    csvLine(['Provider', `${report.matrix.provider.name} ${report.matrix.provider.service} (${report.matrix.provider.profile})`]),
    csvLine(['Units', report.matrix.units]),
    '',
    csvLine(['Distance (km): row = from, column = to', ...names]),
    ...report.matrix.distances_km.map((row, i) => csvLine([names[i], ...row.map((v) => (v === null ? 'unreachable' : v))])),
    '',
    csvLine(['Index', 'Location', 'Latitude', 'Longitude', 'Role']),
    ...report.matrix.locations.map((l) =>
      csvLine([l.index, l.name, l.lat, l.lng, l.id === report.matrix.start_id ? 'start and end' : 'stop']),
    ),
  ];
  return `${lines.join('\n')}\n`;
}

const mdCell = (v) => String(v ?? '').replace(/\|/g, '\\|');

export function toMarkdown(report) {
  const m = report.matrix;
  const names = m.locations.map((l) => l.name);
  const routeText = (route) => (route ? route.map((i) => names[i]).join(' → ') : '—');
  const lines = [
    `# ${report.report}`,
    '',
    `Generated: ${report.generated_at}  `,
    `Matrix: \`${m.matrix_id}\` (${m.provider.name} ${m.provider.service}, ${m.provider.profile}, ${m.units}, created ${m.created_at})  `,
    `Start and end: ${names[0]}`,
    '',
    ...report.notes.map((n) => `- ${n}`),
    '',
    '## Routes',
    '',
    ...ALGORITHM_KEYS.map((key) => {
      const a = report.algorithms[key];
      if (a.status !== 'succeeded') return `- **${ALGORITHMS[key].label}**: ${a.status.replace('_', ' ')}`;
      return `- **${ALGORITHMS[key].label}**: ${routeText(a.result.route)} (${a.result.distance_km ?? '—'} km, run \`${a.run_id}\`)`;
    }),
    '',
    '## Comparison',
    '',
    `| Metric | ${ALGORITHM_KEYS.map((k) => ALGORITHMS[k].short).join(' | ')} |`,
    `|---|${ALGORITHM_KEYS.map(() => '---').join('|')}|`,
    ...report.comparison.map((row) => `| ${mdCell(row.metric)} | ${ALGORITHM_KEYS.map((k) => mdCell(row[k])).join(' | ')} |`),
    '',
    '## Distance matrix (km, row = from, column = to)',
    '',
    `| From \\ To | ${names.map(mdCell).join(' | ')} |`,
    `|---|${names.map(() => '---:').join('|')}|`,
    ...m.distances_km.map((row, i) => `| ${mdCell(names[i])} | ${row.map((v) => (v === null ? 'unreachable' : v)).join(' | ')} |`),
    '',
  ];
  const qaoa = report.algorithms.qaoa;
  if (qaoa.status === 'succeeded') {
    const r = qaoa.result;
    lines.push(
      '## QAOA configuration and provenance',
      '',
      `- p = ${r.p}, shots = ${r.shots}, seed = ${r.seed} (${r.seed_source}), optimizer ${r.optimizer.name} (${r.optimizer.termination})`,
      `- Optimizer settings: \`${JSON.stringify(r.optimizer.config ?? { name: r.optimizer.name })}\``,
      ...(r.optimizer.circuit_executions != null
        ? [
            `- Optimizer cost (best restart): ${r.optimizer.circuit_executions} of ${r.optimizer.evaluation_budget} circuit executions, ${r.optimizer.nfev_best_restart} objective evaluations, ${r.optimizer.gradient_evaluations} gradient evaluations, ${r.optimizer.iterations ?? '—'} iterations`,
          ]
        : []),
      `- Penalty λ = ${r.penalty.weight} (${r.penalty.mode}; sufficient bound ${r.penalty.sufficient_bound}, above bound: ${r.penalty.above_sufficient_bound})`,
      `- Final penalized energy ${r.energy.final} (not a distance)`,
      `- Simulator: ${r.simulator?.simulator} (estimator ${r.simulator?.estimator}, sampler ${r.simulator?.sampler}; qiskit ${r.simulator?.versions?.qiskit}, qiskit-aer ${r.simulator?.versions?.qiskit_aer})`,
      '',
    );
  }
  const grover = report.algorithms.grover;
  if (grover.status === 'succeeded') {
    const r = grover.result;
    const ran = typeof r.iterations === 'number';
    lines.push(
      '## Grover configuration and provenance',
      '',
      `- Threshold K = ${r.threshold_km} km (${r.threshold_source}${r.threshold_source === 'auto' ? ': shortest tour' : ''}); ${r.marked_tours} of ${r.total_tours} valid tours marked`,
      `- Search space: ${r.search_space}; oracle: ${r.oracle}`,
      ...(ran
        ? [
            `- Iterations: ${r.iterations} (${r.iterations_source}), ${r.oracle_calls_per_shot} oracle calls per shot`,
            `- Success probability (≤ K): measured ${r.success_probability_percent}%, theory ${r.theory_success_percent}%; valid measurements ${r.valid_rate_percent}%`,
            `- Shots = ${r.shots}, seed = ${r.seed} (${r.seed_source}); simulator: ${r.simulator?.name} (${r.simulator?.method})`,
            `- Circuit: ${r.route_qubits} route qubits, ${r.qubits} qubits in total, depth ${r.circuit_depth}, ${r.gate_count} gates (${r.cx_count} CX)`,
          ]
        : ['- No tour has distance ≤ K: no circuit was run']),
      `- Classical preprocessing: ${r.classical_preprocessing?.method ?? 'brute force'}; used for: ${(r.classical_preprocessing?.used_for ?? []).join('; ')}`,
      '',
    );
  }
  lines.push('## Run history', '', '| Run | Created | Algorithms | Status |', '|---|---|---|---|');
  lines.push(
    ...report.run_history.map((run) => `| \`${run.run_id}\` | ${run.created_at} | ${run.algorithms.join(', ')} | ${run.status} |`),
    '',
  );
  return lines.join('\n');
}
