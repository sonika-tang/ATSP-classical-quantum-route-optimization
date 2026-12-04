import { describe, expect, it } from 'vitest';
import { qaoaResult } from '../test/fixtures.js';
import { describeOptimizer } from './optimizerOptions.js';

describe('optimizer description of recorded results', () => {
  it('describes a run’s optimizer', () => {
    expect(describeOptimizer(qaoaResult.optimizer)).toBe('ADAM (lr 0.05, finite_difference)'); // the deployed profile
    expect(describeOptimizer({ name: 'ADAM', config: { learning_rate: 0.05, gradient: 'parameter_shift' } })).toBe('ADAM (lr 0.05, parameter_shift)');
    expect(describeOptimizer({ name: 'SPSA', config: { learning_rate: null, perturbation: 0.2 } })).toBe('SPSA (calibrated a, c 0.2)');
    expect(describeOptimizer({ name: 'LBFGS', config: { maxiter: 5 } })).toBe('LBFGS'); // unknown: name only
    expect(describeOptimizer({ name: 'COBYLA', config: { name: 'COBYLA', rhobeg: null, tol: null } })).toBe('COBYLA');
  });
});
