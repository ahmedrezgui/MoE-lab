import { useState } from 'react';
import {
  Activity,
  ArrowDown,
  Check,
  ChevronRight,
  GitBranch,
  Layers3,
  RefreshCw,
} from 'lucide-react';
import { api, type ModelInfo, type Routing } from './api';
import { PageTitle, PanelTitle, Empty } from './Panels';
import Topology from './Topology';

export default function RoutingPage({
  model,
  routing,
  setRouting,
}: {
  model: ModelInfo | null;
  routing: Routing | null;
  setRouting: (r: Routing) => void;
}) {
  const [prompt, setPrompt] = useState(routing?.text ?? 'The little fox');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [token, setToken] = useState(0);
  const [layer, setLayer] = useState(0);
  const [expert, setExpert] = useState<number | null>(null);
  const data = routing?.layers[layer];
  async function inspect() {
    setBusy(true);
    setError('');
    try {
      setRouting(await api<Routing>('/inspect', { prompt, allow_long_text: true }));
      setToken(0);
      setLayer(0);
      setExpert(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Inspection failed');
    } finally {
      setBusy(false);
    }
  }
  return (
    <>
      <PageTitle
        eyebrow="FOLLOW THE SIGNAL"
        title="Expert Routing"
        description="Follow the same token through every decoder block and its own experts."
      />
      <section className="panel padded">
        <div className="inspect-form">
          <label className="grow">
            Text to inspect
            <textarea
              rows={4}
              value={prompt}
              maxLength={32768}
              onChange={(e) => setPrompt(e.target.value)}
            />
          </label>
          <button
            className="button primary"
            disabled={!model || busy || !prompt.trim()}
            onClick={inspect}
          >
            {busy ? <RefreshCw className="spin" size={16} /> : <GitBranch size={16} />}{' '}
            {busy ? 'Inspecting…' : 'Inspect routing'}
          </button>
        </div>
        {error && (
          <p className="error" role="alert">
            {error}
          </p>
        )}
        <p className="micro">
          Inspecting text runs a new forward pass with causal sliding context. It replaces any
          recorded trace below.
        </p>
        {routing && <p className="micro">{routing.scope}</p>}
      </section>
      {routing && model ? (
        <>
          <section className="panel">
            <PanelTitle title="Token → expert pathways">
              <span className="badge">{routing.layers.length} BLOCKS / SHARED TOKEN</span>
            </PanelTitle>
            <div className="token-strip" aria-label="Inspected text tokens">
              {routing.tokens.map((t, i) => (
                <button
                  aria-pressed={token === i}
                  className={`${token === i ? 'active' : ''} ${expert !== null && data?.selected[i].includes(expert) ? 'assigned' : ''}`}
                  key={i}
                  onClick={() => setToken(i)}
                  title={`Position ${i}; token ID ${t.id}`}
                >
                  {t.text.replaceAll(' ', '␠') || '∅'}
                  <small>{i}</small>
                </button>
              ))}
            </div>
            {routing.layers.length ? (
              <div className="routing-pipeline" aria-label="Routing through all decoder blocks">
                {routing.layers.map((block, index) => (
                  <div key={block.layer} className="routing-stage-group">
                    <section
                      className={`routing-stage-card ${layer === index ? 'is-focused' : ''}`}
                      aria-label={`Decoder block ${block.layer + 1}`}
                    >
                      <header className="routing-stage-header">
                        <div className="routing-stage-identity">
                          <span className="routing-stage-number">
                            {String(block.layer + 1).padStart(2, '0')}
                          </span>
                          <div>
                            <h3>Decoder block {block.layer + 1}</h3>
                            <p>Independent router and expert networks</p>
                          </div>
                        </div>
                        <button
                          type="button"
                          className="routing-detail-button"
                          aria-pressed={layer === index}
                          onClick={() => {
                            setLayer(index);
                            setExpert(null);
                          }}
                        >
                          {layer === index ? <Check size={14} /> : <Activity size={14} />}
                          <span>{layer === index ? 'Showing details' : 'View details'}</span>
                          <ArrowDown size={13} />
                        </button>
                      </header>
                      <div className="routing-stage-context">
                        <span>Attention + residual</span>
                        <ChevronRight size={12} />
                        <span>RMSNorm</span>
                        <ChevronRight size={12} />
                        <span>Expert routing</span>
                        <small>Token {token}</small>
                      </div>
                      <Topology
                        model={model}
                        routing={routing}
                        token={token}
                        layer={index}
                        blockInput={
                          index === 0
                            ? 'Token representation'
                            : `From block ${routing.layers[index - 1].layer + 1}`
                        }
                        onExpert={(n) => {
                          setLayer(index);
                          setExpert(n);
                        }}
                        selectedExpert={layer === index ? expert : null}
                      />
                    </section>
                    {index < routing.layers.length - 1 ? (
                      <div className="routing-stage-connector">
                        <span className="routing-connector-line" />
                        <span className="routing-connector-label">
                          <ArrowDown size={14} />
                          Residual stream to block {routing.layers[index + 1].layer + 1}
                        </span>
                        <span className="routing-connector-line" />
                      </div>
                    ) : (
                      <div className="routing-output-summary">
                        <span className="routing-output-icon">
                          <Layers3 size={16} />
                        </span>
                        <span>Residual addition</span>
                        <ChevronRight size={13} />
                        <span>Final normalization</span>
                        <ChevronRight size={13} />
                        <strong>Vocabulary logits</strong>
                      </div>
                    )}
                  </div>
                ))}
                <p className="routing-details-hint">
                  Select an expert to highlight its tokens. Block {routing.layers[layer]?.layer + 1}{' '}
                  statistics are shown below.
                </p>
              </div>
            ) : (
              <Empty title="This is a dense model">
                There are no expert-routing decisions in this checkpoint.
              </Empty>
            )}
            <div className="panel-footer">
              <span className="legend-dot cyan" />
              Selected path <span className="legend-dot violet" />
              Router{' '}
              <span className="ml-auto">
                {expert === null
                  ? 'Select an expert to highlight its tokens'
                  : `Block ${(data?.layer ?? 0) + 1}, expert ${expert}: ${data?.counts[expert]} token assignments`}
              </span>
            </div>
          </section>
          {data && (
            <div className="grid-two">
              <section className="panel padded">
                <PanelTitle title={`Block ${(data?.layer ?? 0) + 1} / expert utilization`}>
                  <span className="badge">THIS TEXT</span>
                </PanelTitle>
                <p className="micro">
                  Share of hard assignments in this block. A token contributes{' '}
                  {model.config.moe?.top_k} assignments.
                </p>
                <div className="bars">
                  {data.counts.map((n, i) => (
                    <div className="bar-row" key={i}>
                      <span>Expert {i}</span>
                      <div>
                        <span
                          style={{
                            width: `${(100 * n) / data.counts.reduce((a, b) => a + b, 0)}%`,
                          }}
                        />
                      </div>
                      <strong>
                        {((100 * n) / data.counts.reduce((a, b) => a + b, 0)).toFixed(1)}%
                      </strong>
                    </div>
                  ))}
                </div>
                <p className="micro">
                  Activation frequency does not measure expert quality or specialization.
                </p>
              </section>
              <section className="panel padded">
                <PanelTitle title={`Token ${token} · routing details`} />
                <div className="table-scroll">
                  <table>
                    <thead>
                      <tr>
                        <th>Expert</th>
                        <th>Probability</th>
                        <th>Gate weight</th>
                      </tr>
                    </thead>
                    <tbody>
                      {data.probabilities[token].map((p, i) => (
                        <tr key={i}>
                          <td>
                            {data.selected[token].includes(i) && (
                              <span className="legend-dot cyan" />
                            )}
                            Expert {i}
                          </td>
                          <td>{(p * 100).toFixed(2)}%</td>
                          <td>
                            {data.selected[token].includes(i)
                              ? data.weights[token][data.selected[token].indexOf(i)].toFixed(4)
                              : 'Not selected'}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <p className="micro">
                  For top-k &gt; 1, selected probabilities are normalized into gate weights. Top-1
                  retains its probability.
                </p>
              </section>
            </div>
          )}
          <details className="panel padded">
            <summary>Accessible routing table · all tokens</summary>
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th>Position</th>
                    <th>Token ID</th>
                    <th>Text</th>
                    <th>Selected experts (weight)</th>
                  </tr>
                </thead>
                <tbody>
                  {routing.tokens.map((t, i) => (
                    <tr key={i}>
                      <td>{i}</td>
                      <td>{t.id}</td>
                      <td>
                        <code>{JSON.stringify(t.text)}</code>
                      </td>
                      <td>
                        {data?.selected[i]
                          .map((e, j) => `${e} (${data.weights[i][j].toFixed(4)})`)
                          .join(', ') ?? 'Dense'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </details>
        </>
      ) : (
        <section className="panel">
          <Empty title="Make the invisible visible">
            Inspect a prompt to reveal real router probabilities, selected experts, and gate
            weights.
          </Empty>
        </section>
      )}
    </>
  );
}
