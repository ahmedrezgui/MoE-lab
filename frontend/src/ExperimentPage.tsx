import { useState } from 'react';
import { FlaskConical } from 'lucide-react';
import { type Experiments } from './api';
import { PageTitle, PanelTitle, Empty, formatNumber } from './Panels';
import TrainingChart from './TrainingChart';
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

export default function ExperimentPage({
  experiments,
  error,
}: {
  experiments: Experiments | null;
  error: string;
}) {
  const [seed, setSeed] = useState(42);
  const runs = experiments?.runs.filter((r) => r.seed === seed) ?? [];
  const dense = runs.find((r) => r.model === 'dense');
  const moe = runs.find((r) => r.model === 'moe');
  const curve =
    (dense ?? moe)?.validation_curve.map((p) => ({
      step: p.step,
      Dense: dense?.validation_curve.find((x) => x.step === p.step)?.val_ce,
      MoE: moe?.validation_curve.find((x) => x.step === p.step)?.val_ce,
    })) ?? [];
  return (
    <>
      <PageTitle
        eyebrow="MEASURED, NOT ASSUMED"
        title="Experiments"
        description="Follow your model loss curve and explore the archived research evidence."
      />
      <TrainingChart />
      {!experiments?.runs.length ? (
        <section className="panel">
          <Empty title={error ? 'Experiments unavailable' : 'No archived runs'}>
            {error || 'Place the recorded analysis report in the configured reports directory.'}
          </Empty>
        </section>
      ) : (
        <>
          <div className="notice">
            <FlaskConical size={19} />
            <div>
              <strong>Archived experiment · TinyStories 1k / 200 steps</strong>
              <p>
                {experiments.protocol}. These results are separate from the active checkpoint. Small
                runs do not establish a general architecture ranking.
              </p>
            </div>
          </div>
          <section className="panel">
            <PanelTitle title="Validation cross-entropy">
              <label className="compact-label">
                Paired seed{' '}
                <select value={seed} onChange={(e) => setSeed(+e.target.value)}>
                  {[...new Set(experiments.runs.map((r) => r.seed))].map((s) => (
                    <option key={s}>{s}</option>
                  ))}
                </select>
              </label>
            </PanelTitle>
            <div className="chart">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={curve} margin={{ top: 15, right: 25, left: 5, bottom: 25 }}>
                  <CartesianGrid stroke="#253047" strokeDasharray="3 5" vertical={false} />
                  <XAxis
                    dataKey="step"
                    stroke="#94a3b8"
                    label={{ value: 'Training step', position: 'bottom', fill: '#94a3b8' }}
                  />
                  <YAxis
                    domain={[0, 'auto']}
                    stroke="#94a3b8"
                    label={{
                      value: 'CE (nats)',
                      angle: -90,
                      position: 'insideLeft',
                      fill: '#94a3b8',
                    }}
                  />
                  <Tooltip
                    contentStyle={{
                      background: '#151d30',
                      border: '1px solid #334155',
                      borderRadius: 8,
                    }}
                    formatter={(v) => Number(v).toFixed(4)}
                  />
                  <Legend verticalAlign="top" height={35} />
                  <Line dataKey="Dense" stroke="#a78bfa" strokeWidth={2} dot={false} />
                  <Line dataKey="MoE" stroke="#22d3ee" strokeWidth={2} dot={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
            <div className="panel-footer">
              CE excludes auxiliary loss · same sampled validation targets · lower is better
            </div>
          </section>
          <section className="panel">
            <PanelTitle title="Recorded runs">
              <span className="badge">{experiments.runs.length} COMPLETED</span>
            </PanelTitle>
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th>Run</th>
                    <th>Seed</th>
                    <th>Final CE</th>
                    <th>Loop time</th>
                    <th>Targets / s</th>
                    <th>Peak allocated</th>
                  </tr>
                </thead>
                <tbody>
                  {experiments.runs.map((r) => (
                    <tr key={`${r.model}-${r.seed}`}>
                      <td>
                        <span className={`legend-dot ${r.model === 'moe' ? 'cyan' : 'violet'}`} />
                        {r.model === 'moe' ? 'MoE · sparse' : 'Dense · baseline'}
                      </td>
                      <td>{r.seed}</td>
                      <td>{r.final_val_ce.toFixed(4)}</td>
                      <td>{r.loop_seconds.toFixed(2)}s</td>
                      <td>{Math.round(r.loop_tokens_per_second).toLocaleString()}</td>
                      <td>{r.peak_allocated_mib?.toFixed(2) ?? '—'} MiB</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="panel-footer">
              Loop time includes evaluation, logging and checkpoint writes. Memory measures the
              PyTorch allocator, not total device usage.
            </div>
          </section>
          <details className="panel padded">
            <summary>Inspect the exact chart values and provenance</summary>
            <p>
              Source: <code>{experiments.source}</code>
            </p>
            <p>
              Each run processed {formatNumber(runs[0]?.session_training_tokens)} training targets.
              Comparisons here remain within the same archived protocol.
            </p>
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th>Step</th>
                    <th>Dense CE</th>
                    <th>MoE CE</th>
                  </tr>
                </thead>
                <tbody>
                  {curve.map((p) => (
                    <tr key={p.step}>
                      <td>{p.step}</td>
                      <td>{p.Dense?.toFixed(5) ?? '—'}</td>
                      <td>{p.MoE?.toFixed(5) ?? '—'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </details>
        </>
      )}
    </>
  );
}
