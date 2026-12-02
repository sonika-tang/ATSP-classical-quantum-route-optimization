// Shapes copied from real backend responses (src/atsp/api), trimmed to what the UI reads.
// qaoaCapabilities.json is generated from GET /api/capabilities; tests/test_api.py fails if
// the backend contract changes without regenerating it.
import qaoaCapabilities from './qaoaCapabilities.json';
export const places = [
  { id: 'osm:way:1', name: 'CADT', lat: 11.6545, lng: 104.9116 },
  { id: 'osm:way:2', name: 'AEON Mall Sen Sok', lat: 11.5945, lng: 104.8913 },
  { id: 'osm:way:3', name: 'Royal Palace', lat: 11.5636, lng: 104.9312 },
  { id: 'osm:way:4', name: 'Central Market', lat: 11.5697, lng: 104.921 },
  { id: 'osm:way:5', name: 'Independence Monument', lat: 11.5563, lng: 104.9282 },
  { id: 'osm:way:6', name: 'Wat Phnom', lat: 11.5762, lng: 104.923 },
];

export const matrix = {
  matrix_id: 'mx_abc',
  created_at: '2026-12-02T03:00:00+00:00',
  start_id: 'osm:way:1',
  start_index: 0,
  order: places.slice(0, 5).map((p) => p.id),
  selection_order: places.slice(0, 5).map((p) => p.id),
  locations: places.slice(0, 5).map((p, index) => ({ ...p, index, snapped: { lat: p.lat, lng: p.lng, distance_m: 5, road: null } })),
  distances_km: [
    [0, 10.1, 12.2, 11.3, 13.4],
    [9.9, 0, 6.5, 5.5, 7.5],
    [12.0, 6.6, 0, 1.6, 1.1],
    [11.0, 5.4, 1.7, 0, 2.1],
    [13.1, 7.7, 1.2, 2.2, 0],
  ],
  units: 'km',
  directed: true,
  complete: true,
  unreachable_pairs: [],
  asymmetric_pairs: 10,
  provider: { name: 'osrm', service: 'table', base_url: 'https://router.project-osrm.org', profile: 'driving', metric: 'distance', attribution: '© OpenStreetMap contributors' },
  warnings: [],
};

export const bruteResult = {
  algorithm: 'brute_force',
  route: [0, 1, 3, 2, 4, 0],
  distance_km: 32.6,
  is_valid: true,
  is_exact: true,
  optimality_gap_percent: 0,
  execution_time_s: 0.0004,
  timing_note: 'Wall-clock time of bruteforce.solve_brute_force.',
  tours_evaluated: 24,
  optimal_ties: 1,
  all_tours: [{ route: [0, 1, 3, 2, 4, 0], distance_km: 32.6 }],
};

export const qaoaResult = {
  algorithm: 'qaoa',
  route: [0, 1, 2, 3, 4, 0],
  distance_km: 33.3,
  is_valid: true,
  is_exact: false,
  optimality_gap_percent: 2.147239,
  execution_time_s: 4.2,
  timing: { penalty_analysis_s: 2.1, run_qaoa_s: 4.2 },
  route_source: 'Lowest-distance VALID tour among the measured samples.',
  shots: 1024,
  valid_shots: 31,
  valid_rate_percent: 3.02734375,
  optimal_shots: 2,
  optimal_frequency_percent: 0.1953125,
  optimum_rank: 40,
  mean_valid_distance_km: 36.1,
  valid_mean_cost_ratio: 1.107,
  reference_optimum_km: 32.6,
  reference_optimum_route: [0, 1, 3, 2, 4, 0],
  p: 1,
  qubits: 16,
  circuit_depth: 96,
  gate_count: 396,
  cx_count: 168,
  penalty: { mode: 'suggested', weight: 21.5, sufficient_bound: 17.2, suggested_weight: 21.5, margin: 1.25, above_sufficient_bound: true, min_invalid_penalty: 2 },
  energy: { units: 'penalized QUBO/Ising energy (km + penalty terms), not a route distance', initial: 400.1, final: 120.5, normalized_final: 2.1, uniform_superposition: 410.0, min_valid_state: 32.6, scale: 55.0 },
  optimizer: {
    name: 'ADAM',
    config: { name: 'ADAM', maxiter: 2, learning_rate: 0.05, beta1: 0.9, beta2: 0.999, epsilon: 1e-8, tol: 1e-6, gradient: 'parameter_shift', finite_difference_step: 1e-4 },
    uses_gradient: true,
    gradient_kind: 'parameter_shift',
    initialization: 'random',
    success: false,
    status: 1,
    message: 'Reached maxiter = 2 Adam steps.',
    termination: 'max_iterations',
    iterations: 2,
    nfev_best_restart: 3,
    gradient_evaluations: 2,
    gradient_circuit_executions: 464,
    circuit_executions: 467,
    primitive_calls: 5,
    evaluation_budget: 500,
    energy_source: 'recorded',
    optimizer_seed: null,
    time_s: 9.1,
    total_evaluations: 3,
    chain_evaluations: 3,
    convergence: [400.1, 300.2, 120.5],
  },
  angles: { betas: [1.1], gammas: [0.5], physical_gammas: [0.009] },
  seed: 7,
  seed_source: 'user',
  simulator: { simulator: 'reference', estimator: 'qiskit.primitives.StatevectorEstimator', sampler: 'qiskit.primitives.StatevectorSampler', aer_method: null, sampler_seed: 7, versions: { qiskit: '2.6.2', qiskit_aer: '0.18.4' } },
  top_samples: [{ bitstring: '0000000000000000', count: 9, valid: false, route: null, distance_km: null }],
};

export function run({ id = 'run_1', matrixId = 'mx_abc', steps, status = 'succeeded', created = '2026-12-02T03:01:00+00:00' }) {
  return {
    run_id: id,
    matrix_id: matrixId,
    matrix_order: matrix.order,
    start_id: matrix.start_id,
    algorithms: Object.keys(steps),
    config: Object.fromEntries(Object.keys(steps).map((k) => [k, k === 'qaoa' ? { p: 1, shots: 1024, simulator: 'reference' } : {}])),
    status,
    created_at: created,
    started_at: created,
    finished_at: status === 'succeeded' ? created : null,
    steps,
  };
}

export const capabilities = {
  num_locations: 5,
  algorithms: {
    brute_force: { available: true },
    qaoa: { available: true, ...qaoaCapabilities },
    grover: { available: false, reason: 'Grover is not implemented on this branch.' },
  },
  geocoder: { provider: 'nominatim', enabled: true },
};
