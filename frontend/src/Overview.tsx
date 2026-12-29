import { Link } from 'react-router-dom';
import { ArrowRight, Cpu, GitBranch } from 'lucide-react';
import { type ModelInfo, type Experiments } from './api';
import { PanelTitle, Metrics, Empty } from './Panels';
import Topology from './Topology';

export default function Overview({
  model,
  experiments,
}: {
  model: ModelInfo | null;
  experiments: Experiments | null;
}) {
  return (
    <>
      <div className="hero">
        <div>
          <span className="eyebrow">A WINDOW INTO SPARSE INTELLIGENCE</span>
          <h1>
            Small model.
            <br />
            <span>Deeper understanding.</span>
          </h1>
          <p>
            Explore the decisions inside a Mixture of Experts.
            <br />
            From a single token to the bigger picture.
          </p>
          <Link className="button primary" to="/playground">
            Open playground <ArrowRight size={16} />
          </Link>
        </div>
        <div className="hero-art" aria-hidden="true">
          <div className="orbit orbit-one" />
          <div className="orbit orbit-two" />
          <div className="art-core">
            <GitBranch size={38} />
          </div>
          {[0, 1, 2, 3].map((i) => (
            <div key={i} className={`art-expert ae-${i}`}>
              <Cpu size={23} />
              <span>E0{i}</span>
            </div>
          ))}
          <span className="art-caption">MIXTURE OF EXPERTS / RESEARCH LAB</span>
        </div>
      </div>
      <Metrics model={model} />
      <section className="panel">
        <PanelTitle eyebrow="INSIDE THE MODEL" title="Many experts. A selective path.">
          <Link className="text-link" to="/routing">
            Explore routing <ArrowRight size={14} />
          </Link>
        </PanelTitle>
        {model ? (
          <>
            <Topology model={model} />
            <div className="panel-footer">
              <span className="legend-dot violet" />
              Loaded model topology · no token selected
              <span className="ml-auto">{model.config.n_layers} decoder blocks</span>
            </div>
          </>
        ) : (
          <Empty title="Connect a model to explore its architecture">
            Start the API with a trained checkpoint. Model statistics and routing will come directly
            from its weights.
          </Empty>
        )}
      </section>
      <div className="grid-two">
        <section className="panel padded">
          <span className="eyebrow">REPRODUCIBLE RESEARCH</span>
          <h2>Evidence, with context.</h2>
          <p>
            Inspect the recorded dense and MoE runs under the same training and evaluation protocol.
          </p>
          <div className="research-count">
            <strong>{experiments?.runs.length ?? '—'}</strong>
            <span>
              archived runs
              <br />
              <small>TinyStories · paired seeds</small>
            </span>
          </div>
          <Link className="text-link" to="/experiments">
            View experiments <ArrowRight size={14} />
          </Link>
        </section>
        <section className="panel padded">
          <span className="eyebrow">BUILT FROM FIRST PRINCIPLES</span>
          <h2>Understand every layer.</h2>
          <p>
            A pre-norm decoder with grouped-query attention, rotary positions, and sparse SwiGLU
            experts.
          </p>
          <div className="tech-tags">
            <span>PyTorch</span>
            <span>Dropless routing</span>
            <span>Tied embeddings</span>
          </div>
          <Link className="text-link" to="/architecture">
            Explore the architecture <ArrowRight size={14} />
          </Link>
        </section>
      </div>
    </>
  );
}
