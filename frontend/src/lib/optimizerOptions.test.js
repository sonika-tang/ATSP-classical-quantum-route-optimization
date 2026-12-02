import { describe, expect, it } from 'vitest';
import { capabilities, qaoaResult } from '../test/fixtures.js';
import {
  describeOptimizer,
  optimizerList,
  optimizerPayload,
  optionSchema,
  validateOptions,
  visibleOptions,
} from './optimizerOptions.js';

const schema = (name) => optionSchema(capabilities, name);

describe('optimizer capabilities', () => {
  it('lists the five backend optimizers with COBYLA first (the default)', () => {
    const list = optimizerList(capabilities);
    expect(list.map((o) => o.name)).toEqual(['COBYLA', 'SPSA', 'ADAM', 'NELDER_MEAD', 'POWELL']);
    expect(list.map((o) => o.label)).toEqual(['COBYLA', 'SPSA', 'Adam', 'Nelder-Mead', 'Powell']);
    expect(capabilities.algorithms.qaoa.default_optimizer).toBe('COBYLA');
  });

  it('shows only the settings of the selected optimizer', () => {
    const keys = (name, values) => visibleOptions(name, schema(name), values).map(([k]) => k);
    expect(keys('COBYLA')).toEqual(['rhobeg', 'tol']);
    expect(keys('POWELL')).toEqual(['maxiter', 'xtol', 'ftol']);
    expect(keys('NELDER_MEAD')).toEqual(['maxiter', 'xatol', 'fatol', 'adaptive']);
    expect(keys('SPSA')).toContain('perturbation');
    expect(keys('ADAM')).not.toContain('finite_difference_step');
    expect(keys('ADAM', { gradient: 'finite_difference' })).toContain('finite_difference_step');
  });

  it('is empty before capabilities load', () => {
    expect(optimizerList(null)).toEqual([]);
    expect(optionSchema(null, 'ADAM')).toEqual({});
  });
});

describe('validation and payload', () => {
  it('validates against the backend bounds', () => {
    expect(validateOptions('ADAM', schema('ADAM'), { learning_rate: '0' })).toEqual({ learning_rate: 'Must be > 0.' });
    expect(validateOptions('ADAM', schema('ADAM'), { beta1: '1' }).beta1).toMatch('< 1');
    expect(validateOptions('ADAM', schema('ADAM'), { maxiter: '2.5' }).maxiter).toMatch('whole number');
    expect(validateOptions('SPSA', schema('SPSA'), { perturbation: 'abc' }).perturbation).toMatch('finite');
    expect(validateOptions('SPSA', schema('SPSA'), { learning_rate: '' })).toEqual({}); // blank = default
    expect(validateOptions('POWELL', schema('POWELL'), { xtol: '0.001' })).toEqual({});
  });

  it('types values and omits blanks', () => {
    expect(optimizerPayload('NELDER_MEAD', schema('NELDER_MEAD'), { maxiter: '50', fatol: '', adaptive: true })).toEqual({
      name: 'NELDER_MEAD',
      maxiter: 50,
      adaptive: true,
    });
    expect(optimizerPayload('COBYLA', schema('COBYLA'), {})).toEqual({ name: 'COBYLA' });
  });

  it('describes a run’s optimizer', () => {
    expect(describeOptimizer(qaoaResult.optimizer)).toBe('ADAM (lr 0.05, parameter_shift)');
    expect(describeOptimizer({ name: 'SPSA', config: { learning_rate: null, perturbation: 0.2 } })).toBe('SPSA (calibrated a, c 0.2)');
    expect(describeOptimizer({ name: 'POWELL', config: {} })).toBe('POWELL');
  });
});
