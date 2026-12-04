// Describing a QAOA run's optimizer. The optimizer is no longer a user setting: the backend
// fixes it to the benchmark-v2 deployment selection (GET /api/capabilities ->
// algorithms.qaoa.fixed_configuration). Results still record the optimizer and its settings.
// The supported optimizers are COBYLA, SPSA and Adam; any other name is shown as it is.

/** Short human summary of a run's optimizer config, e.g. "ADAM (lr 0.05, finite_difference)". */
export function describeOptimizer(optimizer) {
  if (!optimizer) return '';
  const c = optimizer.config ?? {};
  const bits = {
    ADAM: [c.learning_rate !== undefined && `lr ${c.learning_rate}`, c.gradient],
    SPSA: [c.learning_rate === null ? 'calibrated a' : c.learning_rate !== undefined && `a ${c.learning_rate}`, c.perturbation !== undefined && `c ${c.perturbation}`],
    COBYLA: [c.rhobeg && `rhobeg ${c.rhobeg}`],
  }[optimizer.name] ?? [];
  const extra = bits.filter(Boolean);
  return extra.length ? `${optimizer.name} (${extra.join(', ')})` : optimizer.name;
}
