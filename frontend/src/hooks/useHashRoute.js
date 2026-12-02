import { useEffect, useState } from 'react';

export const PAGES = ['planner', 'evaluation'];
const pageFromHash = () => (window.location.hash === '#evaluation' ? 'evaluation' : 'planner');

/** Two pages addressed by the URL hash (#planner, #evaluation); back/forward work. */
export function useHashRoute() {
  const [page, setPage] = useState(pageFromHash);
  useEffect(() => {
    const onChange = () => {
      setPage(pageFromHash());
      window.scrollTo(0, 0);
    };
    window.addEventListener('hashchange', onChange);
    return () => window.removeEventListener('hashchange', onChange);
  }, []);
  return page;
}
