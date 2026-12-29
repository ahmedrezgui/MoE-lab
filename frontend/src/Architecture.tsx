import { useState } from 'react';
import { ArrowDown, ChevronRight } from 'lucide-react';
import { type ModelInfo } from './api';
import { PageTitle, Metrics, Empty } from './Panels';

export default function Architecture({ model }: { model: ModelInfo | null }) {
  const [selected, setSelected] = useState(1);
  const nodes = [
    {
      name: 'Token embeddings',
      detail: `Byte-level BPE token IDs map to ${model?.config.d_model ?? '—'}-dimensional vectors. The output projection shares these weights.`,
    },
    {
      name: 'Attention + residual',
      detail: `Pre-norm RMSNorm feeds causal grouped-query attention with ${model?.config.n_heads ?? '—'} query heads and ${model?.config.n_kv_heads ?? '—'} key/value heads. Rotary positions encode sequence order.`,
    },
    {
      name: model?.config.moe ? 'Sparse experts + residual' : 'Dense feed-forward + residual',
      detail: model?.config.moe
        ? `RMSNorm feeds a linear router. Softmax selects ${model.config.moe.top_k} of ${model.config.moe.n_experts} SwiGLU experts. Outputs are weighted and added to the residual. Routing is dropless; there is no capacity limit.`
        : 'RMSNorm feeds a single SwiGLU network, followed by residual addition.',
    },
    {
      name: 'Final norm + output',
      detail:
        'Final RMSNorm and the tied embedding projection produce vocabulary logits. Temperature, sampling top-k, and top-p control generation.',
    },
  ];
  return (
    <>
      <PageTitle
        eyebrow="FROM FIRST PRINCIPLES"
        title="Architecture Explorer"
        description="A decoder-only transformer. Every component has a purpose."
      />
      {model ? (
        <>
          <Metrics model={model} />
          <div className="grid-two">
            <section className="panel padded architecture-nodes">
              {nodes.map((n, i) => (
                <div key={n.name}>
                  <button
                    className={`architecture-node ${i === selected ? 'active' : ''}`}
                    onClick={() => setSelected(i)}
                  >
                    <span>0{i + 1}</span>
                    <strong>{n.name}</strong>
                    <ChevronRight size={18} />
                  </button>
                  {i < nodes.length - 1 && (
                    <div className="block-repeat">
                      <ArrowDown size={16} />
                      {i === 1 && <span>Blocks 1–{model.config.n_layers}: attention + FFN</span>}
                    </div>
                  )}
                </div>
              ))}
            </section>
            <section className="panel padded">
              <span className="eyebrow">COMPONENT {String(selected + 1).padStart(2, '0')}</span>
              <h2>{nodes[selected].name}</h2>
              <p>{nodes[selected].detail}</p>
              <dl className="spec-list">
                <div>
                  <dt>Hidden dimension</dt>
                  <dd>{model.config.d_model}</dd>
                </div>
                <div>
                  <dt>Decoder blocks</dt>
                  <dd>{model.config.n_layers}</dd>
                </div>
                <div>
                  <dt>Vocabulary</dt>
                  <dd>{model.config.vocab_size}</dd>
                </div>
                <div>
                  <dt>Balance coefficient</dt>
                  <dd>{model.config.moe?.load_balance_coef ?? 'Not applicable'}</dd>
                </div>
              </dl>
              <p className="micro">
                Active parameter counts are architectural estimates. They do not predict measured
                speed or memory usage.
              </p>
            </section>
          </div>
        </>
      ) : (
        <section className="panel">
          <Empty title="No model metadata available">
            Connect a checkpoint to inspect its exact configuration.
          </Empty>
        </section>
      )}
    </>
  );
}
