import { useEffect, useState, lazy, Suspense } from 'react';
import { NavLink, Routes, Route, Link, useLocation } from 'react-router-dom';
import {
  ChevronRight,
  CircleHelp,
  FlaskConical,
  GitBranch,
  Layers3,
  LayoutDashboard,
  Menu,
  RefreshCw,
  Sparkles,
  Terminal,
  X,
} from 'lucide-react';
import { api, type ModelInfo, type Routing, type Experiments } from './api';
import { Empty } from './Panels';
import './routing.css';
import Overview from './Overview';
import Architecture from './Architecture';
import Playground from './Playground';
import RoutingPage from './RoutingPage';

const ExperimentPage = lazy(() => import('./ExperimentPage'));
const nav = [
  { path: '/', label: 'Overview', icon: LayoutDashboard },
  { path: '/playground', label: 'MoE Playground', icon: Terminal },
  { path: '/routing', label: 'Expert Routing', icon: GitBranch },
  { path: '/architecture', label: 'Architecture', icon: Layers3 },
  { path: '/experiments', label: 'Experiments', icon: FlaskConical },
];
export default function App() {
  const [model, setModel] = useState<ModelInfo | null>(null);
  const [experiments, setExperiments] = useState<Experiments | null>(null);
  const [error, setError] = useState('');
  const [experimentError, setExperimentError] = useState('');
  const [loading, setLoading] = useState(true);
  const [routing, setRouting] = useState<Routing | null>(null);
  const [mobile, setMobile] = useState(false);
  const location = useLocation();
  async function refresh() {
    setLoading(true);
    setError('');
    setExperimentError('');
    await Promise.all([
      api<ModelInfo>('/model')
        .then(setModel)
        .catch((e) => {
          setModel(null);
          setError(e.message);
        }),
      api<Experiments>('/experiments')
        .then(setExperiments)
        .catch((e) => {
          setExperiments(null);
          setExperimentError(e.message);
        }),
    ]);
    setLoading(false);
  }
  useEffect(() => {
    void refresh();
  }, []);
  return (
    <div className="app-shell">
      <a className="skip-link" href="#main">
        Skip to content
      </a>
      <aside className={`sidebar ${mobile ? 'open' : ''}`}>
        <Link to="/" className="brand" onClick={() => setMobile(false)}>
          <span className="brand-mark">
            <GitBranch size={23} />
          </span>
          MoE <strong>Lab</strong>
          <span className="badge">BETA</span>
        </Link>
        <div className="workspace">
          <span className="workspace-avatar">M</span>
          <div>
            Research workspace<small>Local environment</small>
          </div>
          <ChevronRight size={15} />
        </div>
        <span className="nav-label">WORKSPACE</span>
        <nav>
          {nav.map((n) => (
            <NavLink key={n.path} to={n.path} end={n.path === '/'} onClick={() => setMobile(false)}>
              <n.icon size={18} />
              {n.label}
              {n.path === '/routing' && <span className="new-dot" />}
            </NavLink>
          ))}
        </nav>
        <div className="sidebar-bottom">
          <div className="lab-note">
            <Sparkles size={18} />
            <strong>Sparse by design.</strong>
            <p>
              Built from scratch.
              <br />
              Explored one token at a time.
            </p>
          </div>
          <div className="environment">
            <span className={`status-dot ${model ? 'online' : ''}`} />
            {model ? 'Model connected' : 'Model offline'}
            <span>{model?.device ?? 'local'}</span>
          </div>
          <small>
            MoE Lab <span className="float-right">v1.0</span>
          </small>
        </div>
      </aside>
      {mobile && (
        <button
          aria-label="Close navigation"
          className="sidebar-overlay"
          onClick={() => setMobile(false)}
        />
      )}
      <div className="main-shell">
        <header className="topbar">
          <button
            className="mobile-menu icon-button"
            onClick={() => setMobile(!mobile)}
            aria-label="Toggle navigation"
          >
            {mobile ? <X size={20} /> : <Menu size={20} />}
          </button>
          <span>Workspace</span>
          <ChevronRight size={14} />
          <strong>{nav.find((n) => n.path === location.pathname)?.label ?? 'Overview'}</strong>
          <div className="topbar-right">
            <span className="local-label">
              <span className="status-dot online" />
              Local research
            </span>
            <a
              className="icon-button"
              href="http://127.0.0.1:8000/docs"
              target="_blank"
              rel="noreferrer"
              aria-label="Open local API documentation"
            >
              <CircleHelp size={18} />
            </a>
            <span className="avatar">ML</span>
          </div>
        </header>
        <main id="main">
          {loading ? (
            <div role="status" className="connection">
              Connecting to the research API…
            </div>
          ) : error ? (
            <div className="connection">
              <span>
                {error.includes('fetch')
                  ? 'API unavailable. Start the FastAPI server on port 8000.'
                  : error}
              </span>
              <a className="text-link" href="./demo.html">
                Open recorded demo
              </a>
              <button onClick={refresh}>
                <RefreshCw size={14} />
                Retry connection
              </button>
            </div>
          ) : (
            <div className="model-context">
              <span className="status-dot online" />
              CHECKPOINT <strong>{model?.name}</strong>
              <span className="ml-auto">
                {model?.device.toUpperCase()} <span className="divider">/</span> LIVE MODEL
              </span>
            </div>
          )}
          <Routes>
            <Route path="/" element={<Overview model={model} experiments={experiments} />} />
            <Route
              path="/playground"
              element={<Playground model={model} onRouting={setRouting} />}
            />
            <Route
              path="/routing"
              element={<RoutingPage model={model} routing={routing} setRouting={setRouting} />}
            />
            <Route path="/architecture" element={<Architecture model={model} />} />
            <Route
              path="/experiments"
              element={
                <Suspense fallback={<p role="status">Loading charts...</p>}>
                  <ExperimentPage experiments={experiments} error={experimentError} />
                </Suspense>
              }
            />
            <Route
              path="*"
              element={
                <Empty title="Page not found">
                  <Link to="/">Return to overview</Link>
                </Empty>
              }
            />
          </Routes>
          <footer className="app-footer">
            <span>
              <GitBranch size={13} /> MoE Lab · From-scratch intelligence
            </span>
            <span>Observe. Experiment. Understand.</span>
          </footer>
        </main>
      </div>
    </div>
  );
}
