import { useState } from 'react';
import { ChevronDown } from 'lucide-react';
import dense from '../../reports/matched-20k/dense.json';
import moe from '../../reports/story-5k-20k/evaluation.json';
import cpu from '../../reports/inference-cache/cpu.json';
import cuda from '../../reports/inference-cache/cuda.json';

const devices = { CPU: cpu, CUDA: cuda };
const models = [
  { name: 'Dense', active: 689024, score: dense.full_stream.last },
  { name: 'MoE', active: 689280, score: moe.full_stream.last },
];

function MatchedStudy() {
  const delta = moe.full_stream.last.val_ce - dense.full_stream.last.val_ce;
  return (
    <section>
      <small>Matched training budget</small>
      <h2>Dense vs MoE at 20,000 steps</h2>
      <p>
        Both models trained on 5,000 stories, with 20.48 million targets and the same seed. We
        scored each final checkpoint on all 28,667 development targets.
      </p>
      <table>
        <thead>
          <tr>
            <th>Model</th>
            <th>Est. active</th>
            <th>CE</th>
            <th>Perplexity</th>
          </tr>
        </thead>
        <tbody>
          {models.map(({ name, active, score }) => (
            <tr key={name}>
              <td>{name}</td>
              <td>{active.toLocaleString('en-US')}</td>
              <td>{score.val_ce.toFixed(4)}</td>
              <td>{score.val_perplexity.toFixed(2)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p>
        <strong>
          {delta > 0 ? 'Dense' : 'MoE'} had {Math.abs(delta).toFixed(4)} nats lower cross-entropy
          per target.
        </strong>{' '}
        The gap was small and the ranking reversed when using each model's lowest sampled validation
        loss to select checkpoints. This single seed cannot establish a winner.
      </p>
    </section>
  );
}

function CacheStudy() {
  const [device, setDevice] = useState<keyof typeof devices>('CPU');
  const [batch, setBatch] = useState(1);
  const report = devices[device];
  const cases = report.cases.filter((c) => c.batch_size === batch);
  const longest = cases[cases.length - 1];
  return (
    <section>
      <small>Inference benchmark</small>
      <h2>When does a KV cache help?</h2>
      <p>
        Median milliseconds to generate 64 tokens per sequence over{' '}
        {report.protocol.repeats_per_mode} requests. Lower latency is better. A ratio above 1×
        favors caching.
      </p>
      <div className="bench-controls row">
        <div className="tabs">
          {(['CPU', 'CUDA'] as const).map((key) => (
            <button key={key} aria-pressed={device === key} onClick={() => setDevice(key)}>
              {key}
            </button>
          ))}
        </div>
        <label>
          Batch
          <span className="prompt-picker">
            <select value={batch} onChange={(event) => setBatch(Number(event.target.value))}>
              {[...new Set(report.cases.map((c) => c.batch_size))].map((n) => (
                <option key={n}>{n}</option>
              ))}
            </select>
            <ChevronDown size={16} aria-hidden />
          </span>
        </label>
      </div>
      <table aria-label="Cache timing" aria-live="polite">
        <thead>
          <tr>
            <th>Prompt</th>
            <th>Uncached</th>
            <th>Cached</th>
            <th>Ratio</th>
          </tr>
        </thead>
        <tbody>
          {cases.map((c) => (
            <tr key={c.prompt_tokens_per_sequence}>
              <td>{c.prompt_tokens_per_sequence} tokens</td>
              <td>{c.reference.median_ms.toFixed(1)}</td>
              <td>{c.cached.median_ms.toFixed(1)}</td>
              <td>
                <b>{c.speedup.toFixed(2)}×</b>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <p>
        With a {longest.prompt_tokens_per_sequence}-token prompt, only {longest.incremental_steps}{' '}
        steps reuse the cache. Once the 128-token window slides, the model recomputes the full
        window to preserve context.
      </p>
      <p>
        {report.environment.gpu ?? `CPU · ${report.environment.threads} threads`} · FP32 · Greedy
        decoding
      </p>
    </section>
  );
}

export default function StudyResults() {
  return (
    <>
      <MatchedStudy />
      <CacheStudy />
    </>
  );
}
