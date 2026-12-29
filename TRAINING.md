# Train, evaluate and serve MoE Lab

The [offline demo](README.md#try-the-recorded-demo) runs independently of these steps.
The live dashboard and CLI use the final checkpoint at `checkpoints/moe/last.pt`
and the matching `tokenizer.json`. Git excludes the corpus and weights.

## Prepare a fresh environment

Run commands from the repository root. These examples use PowerShell and Python
3.11 or newer. For a Unix shell, replace `.venv/Scripts/python` with `.venv/bin/python`.
Install a PyTorch build appropriate for your hardware in this environment before
the editable install if you need a specific CUDA build.

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev,serve]"
```

Skip preparation if you already have the matching token files. The download and
preparation commands expect new output directories. The downloader pins a
[TinyStories revision](reports/story-5k-2k/source-manifest.json). Keep the source
card and license notice with downloaded artifacts.

```powershell
.venv/Scripts/python scripts/download_data.py --output data/raw/tinystories-5k --train-documents 5000 --val-documents 100
.venv/Scripts/python scripts/prepare_documents.py --train-input data/raw/tinystories-5k/train.jsonl --val-input data/raw/tinystories-5k/val.jsonl --output data/tinystories-5k-eos --block-size 128 --vocab-size 512 --tokenizer-training-bytes 65536 --add-eos
```

## Train or resume

[moe.yaml](configs/moe.yaml) defines the model. [training.yaml](configs/training.yaml)
sets a 20,000-update horizon, BF16, seed 42, learning rate 0.001, microbatch size
2 and four accumulation steps. The default device is CUDA. For CPU training set
`precision: fp32` in the training config and add `--device cpu` to the training command.

Stop the API before training. For a first run use the following command.

```powershell
.venv/Scripts/python scripts/train.py
```

- To start over, edit `max_steps` if needed and use `scripts/train.py --restart`.
  This moves the existing canonical run under `checkpoints/archive/` before
  initializing fresh weights and a new learning rate schedule.
- To continue an interruption with unchanged configuration and data, use
  `scripts/train.py --resume checkpoints/moe/last.pt`.
- Updates sample blocks with replacement. The terminal prints loss, speed and
  estimated time every 25 updates. The training objective includes a balancing
  term. Validation measures cross-entropy alone on a fixed sample every 250 updates.
- The run directory holds `metrics.jsonl`, `run_summary.json`, `tokenizer.json`,
  `last.pt` and `best.pt`. The lowest sampled validation loss determines `best.pt`.

## Evaluate and record

After a complete run, score both checkpoints on CPU, generate one continuation,
then export all three prompts under both decoding strategies. Choose fresh output
paths. The commands preserve the committed recordings.

```powershell
.venv/Scripts/python scripts/evaluate_run.py --output reports/my-run/evaluation.json
.venv/Scripts/python scripts/generate.py --prompt "The little fox" --device cpu
.venv/Scripts/python scripts/demo_samples.py --output reports/my-run/samples.json --traces reports/my-run/routing.json
```

The evaluator checks the training summary against the checkpoint metadata,
metrics, validation bytes and tokenizer. It scores every development target once,
including the short tail. The exporter defaults to CPU, seed 42, greedy and
temperature 0.8, and 64 new tokens. Omit `--traces` to export only samples.
A fresh training run can produce different weights. Compare hashes and settings
before attributing a difference to decoding.

## Run live inference

Start the API in the first terminal.

```powershell
.venv/Scripts/python scripts/serve.py
```

The launcher selects the canonical final checkpoint even if an old
`MOELAB_CHECKPOINT` variable is set. It uses CUDA when available. Set
`$env:MOELAB_DEVICE = 'cpu'` before launch to force CPU. The process loads weights
once. Restart it and refresh the browser after retraining.

In a second terminal with Node.js 22 installed, start the dashboard.

```powershell
cd frontend
npm ci
npm run dev
```

Open [the dashboard](http://127.0.0.1:5173) or [the API docs](http://127.0.0.1:8000/docs).
The playground requests `trace_routing: true` on `POST /generate`. The optional
trace captures each token on its first forward pass. The final sampled token
has no row because the model never consumes it. Plain generation omits routing
by default. `POST /inspect` performs a separate forward pass over re-tokenized
text. The tokenization and routing may differ.

The Experiments tab refreshes local training metrics every five seconds. The
chart retains all validation points and subsamples training points. The archived
200-step experiment below it uses a separate protocol. Historical reports may
refer to retired configs or older commands.

## KV cache

The playground enables key/value caching by default. Toggle it in the input panel
to compare with full recomputation. The API and CLI remain opt-in for backwards
compatibility. Send `"use_cache": true` to `POST /generate`, or run the CLI.

```sh
python scripts/generate.py --prompt "The little fox" --temperature 0 --use-cache
```

Each request allocates one bounded buffer per layer for the two KV heads.
The first pass fills the prompt. Later passes use the correct rotary position
and project only the newest token. Each new query attends to all stored keys.
At FP32 the two layers use 128 KiB per sequence for KV storage alone.

Once the context slides, the sampler discards the cache and recomputes the
latest 128 tokens on every remaining step. Simply dropping the oldest key and
value would retain that token's influence in deeper layers, changing the
reference model. A full prompt or a one-token request skips allocation.
Floating-point kernels can differ across shapes, so exact sampling equality
is not guaranteed for every runtime and prompt.

### Measure generation speed

Use a quiet machine with the trained MoE checkpoint available. The benchmark
runs one device at a time. Omit the second command on a CPU-only machine.

```sh
python scripts/benchmark_inference.py --device cpu --output reports/my-run/cpu.json
python scripts/benchmark_inference.py --device cuda --output reports/my-run/cuda.json
```

The default matrix uses prompt lengths 8, 64 and 120, batch sizes 1 and 8 and
64 new tokens per sequence. The 120-token case tests the sliding fallback.
Each mode gets three warmups and 20 timed requests per case. Paired trials
alternate order. CUDA synchronizes before and after each timed call.

Times include prompt prefill, generation and any KV allocation. Tokenization,
checkpoint loading, input transfer, routing inspection, the API and network
latency are outside the timer. Greedy decoding ignores EOS so every trial does
the same amount of generation. The report checks token equality, stores every
latency and gives median, nearest-rank p95, aggregate tokens/s and the ratio
of uncached to cached medians. A ratio below one indicates a slowdown.
A short smoke check can use `--lengths 8 --batch-sizes 1 --warmups 1 --repeats 2`.

## Run checks

From the repository root, use the installed Python environment.

```powershell
.venv/Scripts/python -m pytest
.venv/Scripts/python -m ruff check .
.venv/Scripts/python -m ruff format --check .
```

In the frontend directory with dependencies installed, build both entry points
before running the offline browser tests.

```powershell
cd frontend
npm run lint
npm run build
npx playwright install --only-shell chromium
npm test
```
