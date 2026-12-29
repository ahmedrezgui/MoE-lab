import { useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { ChevronDown, Github, GitFork, Layers, Orbit } from 'lucide-react';
import type { Routing } from './api';
import recording from '../../reports/story-5k-20k/samples.json';
import routing from '../../reports/story-5k-20k/routing.json';
import evaluation from '../../reports/story-5k-20k/evaluation.json';
import comparison from '../../reports/tinystories-1k-full-validation/full-validation.json';
import StudyResults from './StudyResults';
import './demo.css';

const { samples, checkpoint } = recording;
const prompts = [...new Set(samples.map((s) => s.prompt))];
const temperatures = [...new Set(samples.map((s) => s.settings.temperature))];
const format = (value: number) => value.toLocaleString('en-US');
const percent = (value: number) => (100 * value).toFixed(1) + '%';
const visible = (text: string) => text.replaceAll(' ', '␣').replaceAll('\n', '↵');

// Fragment links work on the static site without sending token choices to a server.
const fragment = new URLSearchParams(window.location.hash.slice(1));
function initialIndex(key: string, count: number, fallback = 0) {
  const index = Number(fragment.get(key)) - 1;
  return Number.isInteger(index) && index >= 0 && index < count ? index : fallback;
}

function Wires({ gates }: { gates: number[] }) {
  return (
    <svg className="wires" viewBox="0 0 100 240" preserveAspectRatio="none" aria-hidden>
      {gates.map((weight, i) => (
        <path
          key={i}
          d={`M0 120 C50 120 50 ${30 + i * 60} 100 ${30 + i * 60}`}
          stroke={weight ? 'currentColor' : '#414b60'}
          strokeWidth={weight ? 1.5 + 4 * weight : 1}
          fill="none"
          vectorEffect="non-scaling-stroke"
        />
      ))}
    </svg>
  );
}

function Router({
  trace,
  position,
  block,
  setBlock,
}: {
  trace: Routing;
  position: number;
  block: number;
  setBlock: (block: number) => void;
}) {
  const data = trace.layers[block];
  const token = trace.tokens[position];
  const probs = data.probabilities[position];
  const gates = probs.map(
    (_, i) => data.weights[position][data.selected[position].indexOf(i)] ?? 0,
  );
  return (
    <section className="router" aria-label="Router decisions">
      <div className="row">
        <h2>
          <GitFork size={18} /> Expert routing
        </h2>
        <div className="tabs">
          {trace.layers.map((layer, i) => (
            <button key={layer.layer} aria-pressed={i === block} onClick={() => setBlock(i)}>
              Block {i + 1}
            </button>
          ))}
        </div>
      </div>
      <div className="diagram">
        <div className="node" aria-live="polite">
          <strong>{visible(token.text)}</strong>
          <small>Token ID {token.id}</small>
        </div>
        <Wires gates={gates} />
        <div className="experts">
          {probs.map((p, i) => (
            <div className="expert" key={i} data-active={gates[i] > 0}>
              <div>
                Expert {i}
                <small>{percent(p)} probability</small>
              </div>
              <strong>{gates[i] ? percent(gates[i]) : '—'}</strong>
            </div>
          ))}
        </div>
        <Wires gates={gates} />
        <div className="node">
          <Layers size={20} />
          <small>Weighted sum</small>
        </div>
      </div>
      <p>
        The router selects two experts per block. The highlighted percentages show their weights
        after normalization.
      </p>
    </section>
  );
}

function Explorer() {
  const [index, setIndex] = useState(() => initialIndex('sample', samples.length));
  const sample = samples[index];
  const trace = routing.traces[index];
  const [position, setPosition] = useState(() =>
    initialIndex('token', trace.tokens.length, sample.prompt_tokens + 2),
  );
  const [block, setBlock] = useState(() => initialIndex('block', trace.layers.length));
  useEffect(() => {
    // A downloaded HTML file needs no URL state.
    if (window.location.protocol === 'file:') return;
    const hash = `#sample=${index + 1}&token=${position + 1}&block=${block + 1}`;
    window.history.replaceState(null, '', hash);
  }, [index, position, block]);
  const temperature = sample.settings.temperature;

  function choose(prompt: string, temp: number) {
    const next = samples.findIndex((s) => s.prompt === prompt && s.settings.temperature === temp);
    setIndex(next);
    setPosition(samples[next].prompt_tokens);
  }

  return (
    <>
      <div className="controls row">
        <label>
          Prompt
          <span className="prompt-picker">
            <select value={sample.prompt} onChange={(e) => choose(e.target.value, temperature)}>
              {prompts.map((prompt) => (
                <option key={prompt}>{prompt}</option>
              ))}
            </select>
            <ChevronDown size={16} aria-hidden />
          </span>
        </label>
        <div className="tabs">
          {temperatures.map((temp) => (
            <button
              key={temp}
              aria-pressed={temp === temperature}
              onClick={() => choose(sample.prompt, temp)}
            >
              {temp ? `Sampled · T ${temp}` : 'Greedy'}
            </button>
          ))}
        </div>
      </div>
      <div className="explorer">
        <section className="story">
          <div className="row">
            <h2>Story continuation</h2>
            <small>
              {sample.generated_tokens} new tokens ·{' '}
              {sample.finish_reason === 'eos' ? 'EOS' : 'Limit'}
            </small>
          </div>
          <div className="prose" aria-label="Select a token">
            {trace.tokens.map((token, i) => (
              <span
                role="button"
                tabIndex={position === i ? 0 : -1}
                onKeyDown={(event) => {
                  if (event.key === 'Enter' || event.key === ' ') {
                    event.preventDefault();
                    setPosition(i);
                  }
                  const shift = event.key === 'ArrowLeft' ? -1 : event.key === 'ArrowRight' ? 1 : 0;
                  if (shift && trace.tokens[i + shift]) {
                    event.preventDefault();
                    setPosition(i + shift);
                    const sibling =
                      shift > 0
                        ? event.currentTarget.nextElementSibling
                        : event.currentTarget.previousElementSibling;
                    if (sibling instanceof HTMLElement) sibling.focus();
                  }
                }}
                key={i}
                className={i < sample.prompt_tokens ? 'prompt' : ''}
                title={`Position ${i + 1} · ID ${token.id}`}
                aria-label={`Token ${i + 1} · ${visible(token.text)}`}
                aria-pressed={i === position}
                onClick={() => setPosition(i)}
              >
                {token.text}
              </span>
            ))}
            <span title="Last prediction, never fed back">
              {sample.text.slice(trace.text.length)}
            </span>
          </div>
          <div className="stepper row">
            <span>
              Token <b>{position + 1}</b> of {trace.tokens.length}
            </span>
            <div>
              <button
                aria-label="Previous token"
                disabled={!position}
                onClick={() => setPosition(position - 1)}
              >
                Previous
              </button>
              <button
                aria-label="Next token"
                disabled={position === trace.tokens.length - 1}
                onClick={() => setPosition(position + 1)}
              >
                Next
              </button>
            </div>
          </div>
        </section>
        <Router trace={trace} position={position} block={block} setBlock={setBlock} />
      </div>
      <p className="note">
        Bold text marks the prompt. The last prediction has no routing decision because generation
        stopped before the model read it. ␣ marks a space.
      </p>
    </>
  );
}

function Evidence() {
  const { best, last } = evaluation.full_stream;
  const { training } = evaluation;
  return (
    <div className="evidence">
      <StudyResults />
      <section>
        <small>Checkpoint selection</small>
        <h2>More coverage changed the winner</h2>
        <p>Cross-entropy on 100 development stories. Lower is better.</p>
        <table>
          <thead>
            <tr>
              <th>Step</th>
              <th>1,024 targets</th>
              <th>{format(last.scored_targets)} targets</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>{format(best.step)}</td>
              <td>
                <b>{training.best_val_ce.toFixed(4)}</b>
              </td>
              <td>{best.val_ce.toFixed(4)}</td>
            </tr>
            <tr>
              <td>{format(last.step)}</td>
              <td>{training.final_val_ce.toFixed(4)}</td>
              <td>
                <b>{last.val_ce.toFixed(4)}</b>
              </td>
            </tr>
          </tbody>
        </table>
        <p>
          Both checkpoints came from the same run. The full evaluation scores every target once and
          resets context every 128 tokens. The sample uses random blocks.
        </p>
      </section>
      <section>
        <small>Separate baseline study</small>
        <h2>Dense won all three pairs</h2>
        <p>Full development cross-entropy after 200 steps on 1,000 stories.</p>
        <table>
          <thead>
            <tr>
              <th>Seed</th>
              <th>Dense</th>
              <th>MoE</th>
            </tr>
          </thead>
          <tbody>
            {comparison.runs
              .filter((r) => r.model === 'dense')
              .map((dense) => (
                <tr key={dense.seed}>
                  <td>{dense.seed}</td>
                  <td>
                    <b>{dense.val_ce.toFixed(4)}</b>
                  </td>
                  <td>
                    {comparison.runs
                      .find((r) => r.model === 'moe' && r.seed === dense.seed)
                      ?.val_ce.toFixed(4)}
                  </td>
                </tr>
              ))}
          </tbody>
        </table>
        <p>
          Active parameter counts matched within 0.04%. This small budget limits what we can infer
          about larger models.
        </p>
      </section>
    </div>
  );
}

function Demo() {
  return (
    <main>
      <header className="row">
        <div className="brand">
          <Orbit size={27} /> MoE Lab
        </div>
        <div className="row">
          <span className="badge">Recorded demo · {samples.length} samples</span>
          <a
            className="source"
            href="https://github.com/ahmedrezgui/MoE-lab"
            target="_blank"
            rel="noreferrer"
          >
            <Github size={16} /> GitHub
          </a>
        </div>
      </header>
      <h1>How does a token pick its experts?</h1>
      <p>
        Select a token to follow its path through a Mixture of Experts trained from scratch on
        TinyStories.{' '}
        {window.location.protocol !== 'file:' && 'Copy the URL to share your selection.'}
      </p>
      <Explorer />
      <Evidence />
      <details>
        <summary>Model and recording details</summary>
        <p>
          {format(checkpoint.total_parameters)} parameters ·{' '}
          {format(checkpoint.active_parameters_estimate)} estimated active per token ·{' '}
          {format(checkpoint.step)} steps · 5,000 training stories · seed {checkpoint.training_seed}
        </p>
        <p>
          These are recorded CPU outputs. Sampling uses top-k 40, top-p 0.95 and seed 42. Greedy
          decoding takes the highest logit. Both stop at EOS or 64 new tokens. Each router trace
          retains the first pass over each input token.
        </p>
        <p>
          Final checkpoint SHA-256 <code>{checkpoint.checkpoint_sha256}</code>
        </p>
      </details>
    </main>
  );
}

createRoot(document.getElementById('root')!).render(<Demo />);
