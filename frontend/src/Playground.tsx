import { useState } from 'react';
import { Link } from 'react-router-dom';
import { ArrowRight, CircleHelp, Play, RefreshCw } from 'lucide-react';
import { api, type ModelInfo, type Routing, type Generation } from './api';
import { PageTitle, PanelTitle, Empty } from './Panels';

export default function Playground({
  model,
  onRouting,
}: {
  model: ModelInfo | null;
  onRouting: (r: Routing | null) => void;
}) {
  const [prompt, setPrompt] = useState(
    'Once upon a time, a little fox found a strange door in the forest.',
  );
  const [count, setCount] = useState(64);
  const [temp, setTemp] = useState(0.8);
  const [topK, setTopK] = useState(40);
  const [topP, setTopP] = useState(0.95);
  const [useCache, setUseCache] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [result, setResult] = useState<Generation | null>(null);
  const [elapsed, setElapsed] = useState(0);
  async function run() {
    setBusy(true);
    setError('');
    setResult(null);
    onRouting(null);
    const start = performance.now();
    try {
      const output = await api<Generation>('/generate', {
        prompt,
        max_new_tokens: count,
        temperature: temp,
        top_k: topK || null,
        top_p: topP,
        trace_routing: true,
        use_cache: useCache,
      });
      setResult(output);
      setElapsed((performance.now() - start) / 1000);
      onRouting(output.routing ?? null);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Could not reach the API.');
    } finally {
      setBusy(false);
    }
  }
  return (
    <>
      <PageTitle
        eyebrow="EXPERIMENT / OBSERVE / UNDERSTAND"
        title="MoE Playground"
        description="Continue a story, then inspect routing across the prompt and continuation."
      />
      <div className="grid-two playground">
        <section className="panel padded">
          <PanelTitle title="Start with a story">
            <span className="badge">INPUT</span>
          </PanelTitle>
          <label className="field-label" htmlFor="model">
            Active checkpoint
          </label>
          <select id="model" disabled>
            <option>{model?.name ?? 'No checkpoint connected'}</option>
          </select>
          <div className="flex justify-between field-label">
            <label htmlFor="prompt">Your prompt</label>
            <span>{prompt.length} / 4,096</span>
          </div>
          <textarea
            id="prompt"
            maxLength={4096}
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            rows={6}
          />
          <div className="examples">
            Try a beginning{' '}
            {['Once upon a time', 'The little fox', 'One day, a girl'].map((p) => (
              <button key={p} onClick={() => setPrompt(p)}>
                {p}
              </button>
            ))}
          </div>
          <div className="grid-two settings">
            <label>
              New tokens <output>{count}</output>
              <input
                type="range"
                min="1"
                max="256"
                value={count}
                onChange={(e) => setCount(+e.target.value)}
              />
            </label>
            <label>
              Temperature <output>{temp.toFixed(2)}</output>
              <input
                type="range"
                min="0"
                max="2"
                step="0.05"
                value={temp}
                onChange={(e) => setTemp(+e.target.value)}
              />
            </label>
          </div>
          <label className="field-label">
            KV cache
            <select
              value={useCache ? 'on' : 'off'}
              onChange={(e) => setUseCache(e.target.value === 'on')}
            >
              <option value="on">Reuse keys and values until the context slides</option>
              <option value="off">Recompute every forward pass</option>
            </select>
          </label>
          <details>
            <summary>Sampling settings</summary>
            <p>
              Sampling top-k limits vocabulary candidates; it does not change expert routing. Zero
              disables this filter.
            </p>
            <div className="grid-two">
              <label>
                Sampling top-k
                <input
                  type="number"
                  min="0"
                  max={model?.config.vocab_size ?? 512}
                  value={topK}
                  onChange={(e) => setTopK(+e.target.value)}
                />
              </label>
              <label>
                Top-p
                <input
                  type="number"
                  min="0.05"
                  max="1"
                  step="0.05"
                  value={topP}
                  onChange={(e) => setTopP(+e.target.value)}
                />
              </label>
            </div>
          </details>
          <button
            className="button primary full"
            disabled={
              !model ||
              busy ||
              !prompt.trim() ||
              topK < 0 ||
              topK > (model?.config.vocab_size ?? 512) ||
              !Number.isInteger(topK) ||
              topP <= 0 ||
              topP > 1
            }
            onClick={run}
          >
            {busy ? <RefreshCw className="spin" size={16} /> : <Play size={16} />}{' '}
            {busy ? 'Running model…' : 'Continue story'}
          </button>
          {error && (
            <p role="alert" className="error">
              {error}
            </p>
          )}
        </section>
        <section className="panel output-panel">
          <PanelTitle title="Model output">
            <span className="badge">{result ? 'MEASURED' : 'AWAITING INPUT'}</span>
          </PanelTitle>
          <div aria-live="polite" className="output-content">
            {busy && !result ? (
              <div className="loading">
                <span />
                <span />
                <span />
                <p>Generating on the configured device. This may take a moment.</p>
              </div>
            ) : result ? (
              <>
                <div className="generated-text">{result.text}</div>
                <div className="result-stats">
                  <span>{result.generated_tokens} new tokens</span>
                  <span>{elapsed.toFixed(2)}s round trip</span>
                  <span>Stop: {result.finish_reason}</span>
                </div>
                {!result.routing && (
                  <p>Routing was unavailable. Restart the API to enable generation traces.</p>
                )}
                {result.routing && (
                  <Link className="text-link" to="/routing">
                    View recorded routing <ArrowRight size={14} />
                  </Link>
                )}
              </>
            ) : (
              <Empty title="A story starts here">
                Enter a prompt and run the model. Its actual continuation will appear here.
              </Empty>
            )}
          </div>
          <div className="panel-footer">
            <CircleHelp size={15} />
            <span>
              A small research model, not an instruction-tuned assistant. Outputs may repeat or
              drift.
            </span>
          </div>
        </section>
      </div>
    </>
  );
}
