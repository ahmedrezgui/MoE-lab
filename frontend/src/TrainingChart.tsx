import { useEffect, useState } from 'react';
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
} from 'recharts';
import { api } from './api';
interface History {
  points: { step: number; train_loss?: number; val_ce?: number }[];
  step: number;
  total_steps: number | null;
  source: string;
}
export default function TrainingChart() {
  const [history, setHistory] = useState<History | null>(null);
  const [error, setError] = useState('');
  useEffect(() => {
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    const update = async () => {
      try {
        const data = await api<History>('/training', undefined, controller.signal);
        setHistory(data);
        setError('');
      } catch (e) {
        if (!controller.signal.aborted)
          setError(e instanceof Error ? e.message : 'Training metrics unavailable');
      } finally {
        if (!controller.signal.aborted) timer = setTimeout(update, 5000);
      }
    };
    void update();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, []);
  return (
    <section className="panel">
      <div className="panel-title">
        <div>
          <span className="eyebrow">CURRENT MODEL · TRAINING HISTORY</span>
          <h2>Training & validation loss</h2>
        </div>
        <span className="badge">REFRESHES EVERY 5s</span>
      </div>
      {error && (
        <p className="error px-6" role="alert">
          {error}
        </p>
      )}
      {history?.points.length ? (
        <>
          <div className="px-6 pb-4 text-sm text-slate-400">
            Iteration {history.step.toLocaleString()}
            {history.total_steps
              ? ` / ${history.total_steps.toLocaleString()} · ${Math.max(0, history.total_steps - history.step).toLocaleString()} remaining`
              : ''}
          </div>
          <div className="chart">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={history.points} margin={{ top: 10, right: 25, left: 5, bottom: 25 }}>
                <CartesianGrid stroke="#253047" strokeDasharray="3 5" vertical={false} />
                <XAxis
                  dataKey="step"
                  type="number"
                  domain={['dataMin', 'dataMax']}
                  stroke="#94a3b8"
                  label={{ value: 'Optimizer iteration', position: 'bottom', fill: '#94a3b8' }}
                />
                <YAxis domain={[0, 'auto']} stroke="#94a3b8" />
                <Tooltip
                  contentStyle={{ background: '#151d30', border: '1px solid #334155' }}
                  formatter={(v) => Number(v).toFixed(4)}
                />
                <Legend verticalAlign="top" height={35} />
                <Line
                  name="Training loss (includes balancing)"
                  dataKey="train_loss"
                  stroke="#a78bfa"
                  dot={false}
                  strokeWidth={1.5}
                />
                <Line
                  name="Validation CE (no balancing)"
                  dataKey="val_ce"
                  stroke="#22d3ee"
                  connectNulls
                  dot={{ r: 2 }}
                  strokeWidth={2}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
          <details className="px-6 pb-4">
            <summary>Chart values and source</summary>
            <p className="micro">
              {history.source} · Training points are sampled for readability; every validation point
              is retained. Connecting validation points is a visual guide, not an extra measurement.
            </p>
            <div className="table-scroll max-h-64">
              <table>
                <thead>
                  <tr>
                    <th>Iteration</th>
                    <th>Training loss</th>
                    <th>Validation CE</th>
                  </tr>
                </thead>
                <tbody>
                  {history.points.map((p) => (
                    <tr key={p.step}>
                      <td>{p.step}</td>
                      <td>{p.train_loss?.toFixed(4) ?? '—'}</td>
                      <td>{p.val_ce?.toFixed(4) ?? '—'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </details>
        </>
      ) : (
        <div className="empty">
          <h3>{history ? 'No training metrics yet' : 'Loading training history…'}</h3>
          <p>
            The loss curve appears when the canonical training run writes its first measurements.
          </p>
        </div>
      )}
      <div className="panel-footer">
        Random block sampling: iterations are optimizer updates, not epochs. Refreshing metrics does
        not confirm the trainer is still running.
      </div>
    </section>
  );
}
