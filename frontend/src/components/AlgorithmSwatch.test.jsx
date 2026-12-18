// @vitest-environment jsdom
import { cleanup, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it } from 'vitest';
import AlgorithmSwatch from './AlgorithmSwatch.jsx';

afterEach(cleanup);

describe('AlgorithmSwatch', () => {
  it('is a decorative dot in the algorithm colour, hidden from assistive technology', () => {
    const { container } = render(
      <button type="button">
        <AlgorithmSwatch algorithm="qaoa" />
        QAOA
      </button>,
    );
    const dot = container.querySelector('.sw');
    expect(dot.getAttribute('aria-hidden')).toBe('true');
    expect(dot.style.background).toBe('var(--qa)');
    expect(screen.getByRole('button', { name: 'QAOA' })).toBeTruthy();
  });
});
