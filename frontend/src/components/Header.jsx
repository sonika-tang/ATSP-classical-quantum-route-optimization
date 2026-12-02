import { useTheme } from '../hooks/useTheme.js';
import { useAppState } from '../state/AppState.jsx';

const THEME_LABEL = { system: 'Theme: system', light: 'Theme: light', dark: 'Theme: dark' };

export default function Header({ page }) {
  const { state } = useAppState();
  const { theme, cycle } = useTheme();
  const caps = state.capabilities;
  const chip =
    caps.status === 'ready'
      ? { cls: 'ok', text: 'Backend connected' }
      : caps.status === 'error'
        ? { cls: 'bad', text: 'Backend offline' }
        : { cls: '', text: 'Connecting…' };

  return (
    <header className="top">
      <div className="top-in">
        <a className="brand" href="#planner" aria-label="ATSP Route Optimization, route planner">
          <svg viewBox="0 0 32 32" aria-hidden="true">
            <rect width="32" height="32" rx="8" fill="var(--navy)" />
            <path d="M8 22 L14 9 L24 13 L20 24 Z" fill="none" stroke="var(--teal)" strokeWidth="2" />
            <circle cx="8" cy="22" r="3" fill="var(--onnavy)" />
            <circle cx="14" cy="9" r="2.2" fill="var(--teal)" />
            <circle cx="24" cy="13" r="2.2" fill="var(--teal)" />
            <circle cx="20" cy="24" r="2.2" fill="var(--teal)" />
          </svg>
          <span>ATSP Route Optimization</span>
        </a>
        <nav className="tabs" aria-label="Pages">
          <a href="#planner" aria-current={page === 'planner' ? 'page' : undefined}>
            Route Planner
          </a>
          <a href="#evaluation" aria-current={page === 'evaluation' ? 'page' : undefined}>
            Evaluation
          </a>
        </nav>
        <div className="top-right">
          <span
            className={`chip ${chip.cls}`}
            title={caps.status === 'error' ? caps.error?.message : 'FastAPI backend (python -m atsp.api)'}
          >
            {chip.text}
          </span>
          <button type="button" className="icon-btn" onClick={cycle} aria-label={`${THEME_LABEL[theme]}. Change theme`}>
            {THEME_LABEL[theme]}
          </button>
        </div>
      </div>
    </header>
  );
}
