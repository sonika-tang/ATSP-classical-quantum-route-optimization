// Optimizer settings driven by the backend: GET /api/capabilities lists every optimizer and
// the schema of each of its options (type, bounds, default, choices). Nothing here hard-codes
// an optimizer's settings, so the UI can only send options the backend accepts.

export const DEFAULT_OPTIMIZER = 'COBYLA';

/** Options that only matter for a particular value of another option. */
const VISIBLE_WHEN = {
  ADAM: { finite_difference_step: (values) => (values.gradient ?? 'parameter_shift') === 'finite_difference' },
};

export function optimizerList(capabilities) {
  const qaoa = capabilities?.algorithms?.qaoa;
  if (!qaoa?.optimizer_details) return [];
  return qaoa.optimizers.map((name) => ({ name, ...qaoa.optimizer_details[name] }));
}

export function optionSchema(capabilities, name) {
  return capabilities?.algorithms?.qaoa?.optimizer_details?.[name]?.options ?? {};
}

export function visibleOptions(name, schema, values = {}) {
  return Object.entries(schema).filter(([key]) => {
    const rule = VISIBLE_WHEN[name]?.[key];
    return !rule || rule(values);
  });
}

const blank = (v) => v === '' || v === null || v === undefined;

/** {key: message} for every visible option that the backend would reject. */
export function validateOptions(name, schema, values = {}) {
  const errors = {};
  for (const [key, spec] of visibleOptions(name, schema, values)) {
    const raw = values[key];
    if (blank(raw)) continue; // the backend default applies
    if (spec.type === 'boolean' || spec.options) continue;
    const v = Number(raw);
    if (!Number.isFinite(v)) errors[key] = 'Enter a finite number.';
    else if (spec.type === 'integer' && !Number.isInteger(v)) errors[key] = 'Enter a whole number.';
    else if (spec.minimum !== undefined && v < spec.minimum) errors[key] = `Must be ≥ ${spec.minimum}.`;
    else if (spec.exclusiveMinimum !== undefined && v <= spec.exclusiveMinimum) errors[key] = `Must be > ${spec.exclusiveMinimum}.`;
    else if (spec.maximum !== undefined && v > spec.maximum) errors[key] = `Must be ≤ ${spec.maximum}.`;
    else if (spec.exclusiveMaximum !== undefined && v >= spec.exclusiveMaximum) errors[key] = `Must be < ${spec.exclusiveMaximum}.`;
  }
  return errors;
}

/** The backend payload {name, ...options}: blank values are omitted (backend default). */
export function optimizerPayload(name, schema, values = {}) {
  const payload = { name };
  for (const [key, spec] of visibleOptions(name, schema, values)) {
    const raw = values[key];
    if (blank(raw)) continue;
    if (spec.type === 'boolean') payload[key] = Boolean(raw);
    else if (spec.type === 'integer' || spec.type === 'number') payload[key] = Number(raw);
    else payload[key] = String(raw);
  }
  return payload;
}

/** Short human summary of a run's optimizer config, e.g. "ADAM (lr 0.05, parameter_shift)". */
export function describeOptimizer(optimizer) {
  if (!optimizer) return '';
  const c = optimizer.config ?? {};
  const bits = {
    ADAM: [c.learning_rate !== undefined && `lr ${c.learning_rate}`, c.gradient],
    SPSA: [c.learning_rate === null ? 'calibrated a' : c.learning_rate !== undefined && `a ${c.learning_rate}`, c.perturbation !== undefined && `c ${c.perturbation}`],
    NELDER_MEAD: [c.adaptive && 'adaptive'],
    POWELL: [],
    COBYLA: [c.rhobeg && `rhobeg ${c.rhobeg}`],
  }[optimizer.name] ?? [];
  const extra = bits.filter(Boolean);
  return extra.length ? `${optimizer.name} (${extra.join(', ')})` : optimizer.name;
}
