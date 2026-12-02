import { useEffect, useState } from 'react';
import { useAppState } from '../state/AppState.jsx';

export default function Toast() {
  const { toast } = useAppState();
  const [visible, setVisible] = useState(false);
  useEffect(() => {
    if (!toast) return undefined;
    setVisible(true);
    const timer = setTimeout(() => setVisible(false), 3200);
    return () => clearTimeout(timer);
  }, [toast]);
  return (
    <div className="toast" role="status" aria-live="polite" hidden={!visible || !toast}>
      {toast?.text}
    </div>
  );
}
