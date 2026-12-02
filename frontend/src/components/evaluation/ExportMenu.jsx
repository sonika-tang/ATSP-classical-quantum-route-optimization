import { useEffect, useRef, useState } from 'react';
import { downloadText } from '../../lib/download.js';
import { buildReport, toCsv, toJson, toMarkdown } from '../../lib/exports.js';
import { useAppState } from '../../state/AppState.jsx';

export default function ExportMenu({ matrix, results, runs, availability, disabled }) {
  const { notify } = useAppState();
  const [open, setOpen] = useState(false);
  const ref = useRef(null);

  useEffect(() => {
    if (!open) return undefined;
    const close = (event) => {
      if (event.type === 'keydown' ? event.key === 'Escape' : !ref.current?.contains(event.target)) setOpen(false);
    };
    document.addEventListener('click', close);
    document.addEventListener('keydown', close);
    return () => {
      document.removeEventListener('click', close);
      document.removeEventListener('keydown', close);
    };
  }, [open]);

  const save = (kind) => {
    setOpen(false);
    const report = buildReport({ matrix, results, runs, availability });
    const base = `atsp-${matrix.matrix_id}`;
    if (kind === 'csv') downloadText(`${base}-comparison.csv`, toCsv(report), 'text/csv');
    if (kind === 'json') downloadText(`${base}-results.json`, toJson(report), 'application/json');
    if (kind === 'md') downloadText(`${base}-report.md`, toMarkdown(report), 'text/markdown');
    notify('Export saved.');
  };

  return (
    <div className="menu" ref={ref}>
      <button type="button" className="btn" aria-haspopup="true" aria-expanded={open} disabled={disabled} onClick={() => setOpen(!open)}>
        Export ▾
      </button>
      {open && (
        <div className="menu-list" role="menu">
          <button type="button" role="menuitem" onClick={() => save('csv')}>
            Comparison (CSV)
          </button>
          <button type="button" role="menuitem" onClick={() => save('json')}>
            Full results (JSON)
          </button>
          <button type="button" role="menuitem" onClick={() => save('md')}>
            Report (Markdown)
          </button>
        </div>
      )}
    </div>
  );
}
