import { Activity, Box, Braces, Cpu, GitBranch } from 'lucide-react';
import { type ModelInfo } from './api';

export const formatNumber = (n?: number) => (n === undefined ? '—' : n.toLocaleString());
export function Empty({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="empty">
      <Box size={28} />
      <h3>{title}</h3>
      <p>{children}</p>
    </div>
  );
}
export function PanelTitle({
  eyebrow,
  title,
  children,
}: {
  eyebrow?: string;
  title: string;
  children?: React.ReactNode;
}) {
  return (
    <div className="panel-title">
      <div>
        {eyebrow && <span className="eyebrow">{eyebrow}</span>}
        <h2>{title}</h2>
      </div>
      {children}
    </div>
  );
}
export function PageTitle({
  eyebrow,
  title,
  description,
}: {
  eyebrow: string;
  title: string;
  description: string;
}) {
  return (
    <div className="page-title">
      <span className="eyebrow">{eyebrow}</span>
      <h1>{title}</h1>
      <p>{description}</p>
    </div>
  );
}
export function Metrics({ model }: { model: ModelInfo | null }) {
  return (
    <div className="metrics">
      {[
        {
          label: 'Total parameters',
          value: formatNumber(model?.total_parameters),
          note: 'All unique model weights',
          icon: Cpu,
        },
        {
          label: 'Active parameters',
          value: formatNumber(model?.active_parameters_estimate),
          note: 'Architectural estimate per token',
          icon: Activity,
        },
        {
          label: 'Expert configuration',
          value: model
            ? model.config.moe
              ? `${model.config.moe.top_k} of ${model.config.moe.n_experts}`
              : 'Dense'
            : '—',
          note: 'Selected experts in each layer',
          icon: GitBranch,
        },
        {
          label: 'Context window',
          value: model ? `${model.config.max_seq_len}` : '—',
          note: 'Tokens per forward pass',
          icon: Braces,
        },
      ].map((m) => (
        <div className="metric" key={m.label}>
          <div className="flex items-center justify-between">
            <span>{m.label}</span>
            <m.icon size={16} />
          </div>
          <strong>{m.value}</strong>
          <small>{m.note}</small>
        </div>
      ))}
    </div>
  );
}
