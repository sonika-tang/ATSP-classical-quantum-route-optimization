import Header from './components/Header.jsx';
import Toast from './components/Toast.jsx';
import EvaluationPage from './components/evaluation/EvaluationPage.jsx';
import PlannerPage from './components/planner/PlannerPage.jsx';
import { useHashRoute } from './hooks/useHashRoute.js';

export default function App() {
  const page = useHashRoute();
  return (
    <>
      <Header page={page} />
      <div className="wrap">
        {/* The planner stays mounted so the map keeps its position between pages. */}
        <main hidden={page !== 'planner'} aria-label="Route planner">
          <PlannerPage active={page === 'planner'} />
        </main>
        {page === 'evaluation' && (
          <main aria-label="Evaluation">
            <EvaluationPage />
          </main>
        )}
      </div>
      <Toast />
    </>
  );
}
