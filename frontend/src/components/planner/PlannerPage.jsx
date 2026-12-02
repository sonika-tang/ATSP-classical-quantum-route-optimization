import MapView from './MapView.jsx';
import MatrixPanel from './MatrixPanel.jsx';
import ResultCard from './ResultCard.jsx';
import RouteViewTabs from './RouteViewTabs.jsx';
import RunPanel from './RunPanel.jsx';
import TripPanel from './TripPanel.jsx';

export default function PlannerPage({ active }) {
  return (
    <div className="planner">
      <section className="card mapcard" aria-label="Map">
        <div className="maphead">
          <RouteViewTabs />
          <p className="small mut">Click the map to add a location, or search on the right.</p>
        </div>
        <MapView active={active} />
      </section>
      <aside className="side">
        <TripPanel />
        <MatrixPanel />
        <RunPanel />
        <ResultCard />
      </aside>
    </div>
  );
}
