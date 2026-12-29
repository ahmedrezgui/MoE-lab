import { Braces, Check, Cpu, GitBranch, Layers3 } from 'lucide-react';
import { type ModelInfo, type Routing } from './api';

export default function Topology({
  model,
  routing,
  token = 0,
  layer = 0,
  onExpert,
  selectedExpert,
  blockInput,
}: {
  model: ModelInfo;
  blockInput?: string;
  routing?: Routing | null;
  token?: number;
  layer?: number;
  onExpert?: (n: number) => void;
  selectedExpert?: number | null;
}) {
  const count = model.config.moe?.n_experts ?? 1;
  // Cards and SVG endpoints share 64px rows, with each port at the row center.
  const routingHeight = count * 64;
  const data = routing?.layers[layer];
  const picked = data?.selected[token] ?? [];
  return (
    <div className="topology-scroll">
      <div className="topology" style={{ minHeight: Math.max(280, count * 64) }}>
        <div className="flow-node input-node">
          <Braces size={20} />
          <strong>
            {blockInput ?? (routing ? JSON.stringify(routing.tokens[token]?.text) : 'Input tokens')}
          </strong>
          <small>
            {routing
              ? `Position ${token} · ID ${routing.tokens[token]?.id}`
              : 'Embedded representations'}
          </small>
        </div>
        <div className="connector" />
        <div className="flow-node router-node">
          <GitBranch size={23} />
          <strong>{model.config.moe ? 'Top-k router' : 'Dense FFN'}</strong>
          <small>
            {model.config.moe ? `softmax → top ${model.config.moe.top_k}` : 'SwiGLU transformation'}
          </small>
        </div>
        <div className="wires" style={{ height: routingHeight }}>
          <svg viewBox={`0 0 100 ${count * 64}`} preserveAspectRatio="none" aria-hidden="true">
            {Array.from({ length: count }, (_, i) => (
              <path
                key={i}
                d={`M0 ${count * 32} C50 ${count * 32},50 ${i * 64 + 32},100 ${i * 64 + 32}`}
                className={picked.includes(i) ? 'selected-path' : ''}
              />
            ))}
          </svg>
        </div>
        <div className="expert-stack" style={{ height: routingHeight }}>
          {Array.from({ length: count }, (_, i) => (
            <button
              key={i}
              type="button"
              onClick={() => onExpert?.(i)}
              aria-pressed={selectedExpert === i}
              className={`expert ${picked.includes(i) ? 'selected' : ''} ${selectedExpert === i ? 'inspected' : ''}`}
            >
              <Cpu size={17} />
              <span>
                {model.config.moe ? `Expert ${String(i).padStart(2, '0')}` : 'SwiGLU'}
                <small>
                  {data
                    ? `${(data.probabilities[token][i] * 100).toFixed(1)}% router probability`
                    : 'Feed-forward network'}
                </small>
              </span>
              {picked.includes(i) && <Check size={14} />}
            </button>
          ))}
        </div>
        <div className="wires reverse" style={{ height: routingHeight }}>
          <svg viewBox={`0 0 100 ${count * 64}`} preserveAspectRatio="none" aria-hidden="true">
            {Array.from({ length: count }, (_, i) => (
              <path
                key={i}
                d={`M0 ${i * 64 + 32} C50 ${i * 64 + 32},50 ${count * 32},100 ${count * 32}`}
                className={picked.includes(i) ? 'selected-path' : ''}
              />
            ))}
          </svg>
        </div>
        <div className="flow-node output-node">
          <Layers3 size={22} />
          <strong>Combine</strong>
          <small>{model.config.moe ? 'Weighted sum' : 'Residual stream'}</small>
        </div>
      </div>
    </div>
  );
}
