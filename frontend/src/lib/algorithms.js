// Display metadata for the three algorithms. Colours are CSS variables (theme-aware); the hex
// value is a fallback for places that cannot resolve variables.
export const ALGORITHM_KEYS = ['brute_force', 'qaoa', 'grover'];

export const ALGORITHMS = {
  brute_force: {
    label: 'Brute Force',
    short: 'Brute Force',
    kind: 'Classical exact search',
    colorVar: 'var(--bf)',
    className: 'route-bf',
    fallbackColor: '#1d3866',
    guarantee: 'Exact shortest route (checks every tour)',
    problem: 'Shortest tour (exhaustive)',
  },
  qaoa: {
    label: 'QAOA',
    short: 'QAOA',
    kind: 'Quantum-classical, simulated',
    colorVar: 'var(--qa)',
    className: 'route-qa',
    fallbackColor: '#0e7c7e',
    guarantee: 'Not guaranteed: best valid tour among measured samples',
    problem: 'Shortest tour (penalized QUBO)',
  },
  grover: {
    label: "Grover's Algorithm",
    short: 'Grover',
    kind: 'Quantum threshold search, simulated',
    colorVar: 'var(--gr)',
    className: 'route-gr',
    fallbackColor: '#6a4bbf',
    guarantee: 'Not guaranteed: the most frequently measured tour, ≤ K with high probability',
    problem: 'Is there a tour ≤ K? (threshold search)',
  },
};

export const MAX_LOCATIONS = 5;
export const TOUR_COUNT = Array.from({ length: MAX_LOCATIONS - 1 }, (_, i) => i + 1).reduce((product, k) => product * k, 1);
export const LOCATION_PAIR_COUNT = (MAX_LOCATIONS * (MAX_LOCATIONS - 1)) / 2;
export const TERMINAL_RUN_STATUSES = ['succeeded', 'failed', 'completed_with_errors'];
export const isTerminalRun = (run) => TERMINAL_RUN_STATUSES.includes(run?.status);
