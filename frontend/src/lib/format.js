export const isNum = (v) => typeof v === 'number' && Number.isFinite(v);

export const km = (v, digits = 2) => (isNum(v) ? `${v.toFixed(digits)} km` : null);
export const pct = (v, digits = 1) => (isNum(v) ? `${v.toFixed(digits)}%` : null);
export const seconds = (v) => {
  if (!isNum(v)) return null;
  if (v < 0.001) return `${(v * 1e6).toFixed(0)} µs`;
  if (v < 1) return `${(v * 1000).toFixed(1)} ms`;
  return `${v.toFixed(2)} s`;
};
export const num = (v, digits = 2) => (isNum(v) ? v.toFixed(digits) : null);

export const time = (iso) => {
  if (!iso) return '';
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString();
};

export const coord = (lat, lng) => `${lat.toFixed(5)}, ${lng.toFixed(5)}`;

/** [0, 2, 4, 3, 1, 0] -> "Start → B → D → C → A → Start" using the matrix's location names. */
export function routeNames(route, matrix, { short = false } = {}) {
  if (!route || !matrix) return '';
  return route
    .map((i) => {
      const name = matrix.locations[i]?.name ?? `#${i}`;
      return short ? shortName(name) : name;
    })
    .join(' → ');
}

export const shortName = (name, max = 22) => {
  const first = String(name).split(',')[0].trim();
  return first.length > max ? `${first.slice(0, max - 1)}…` : first;
};
