import { ALGORITHMS } from '../lib/algorithms.js';

/** The colour dot of an algorithm. Decorative (aria-hidden): its name is always written next to it. */
export default function AlgorithmSwatch({ algorithm }) {
  return <span className="sw" style={{ background: ALGORITHMS[algorithm].colorVar }} aria-hidden="true" />;
}
