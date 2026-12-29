# MoE Lab

A **1.21M-parameter Mixture of Experts language model** built from scratch in PyTorch.
Follow a token through two learned routers, inspect how the experts combine their
outputs, and check the experiments behind the model.

[Open the interactive demo](https://moe-lab.woodsyhoopoe3.chatgpt.site) · [Model card](MODEL_CARD.md) · [Train and serve](TRAINING.md) · [Routing code](src/moelab/model/moe.py)

**Did sparse routing beat a matched dense model?** After 20,000 updates the
final checkpoints were nearly tied at **1.8037 CE for MoE vs 1.8050 for dense**.
Selecting checkpoints by sampled validation loss reversed the ranking.
[Inspect the comparison](reports/matched-20k/README.md).

[![Recorded generation showing the token “little” routed to experts 0 and 1 with weights of 22.3% and 77.7%](assets/routing-demo.png)](https://moe-lab.woodsyhoopoe3.chatgpt.site)

## Try the recorded demo

[Explore the token `little`](https://moe-lab.woodsyhoopoe3.chatgpt.site/#sample=1&token=5&block=1)
and switch to **Block 2**. Change prompts or decoding strategies, use the arrow
keys to step through tokens and copy the URL to share your selection. The site
replays six real generations in the browser without sending prompts to a server.

### Offline copy

Get the **moe-lab-offline-demo** artifact from a successful [dashboard CI run](https://github.com/ahmedrezgui/MoE-lab/actions/workflows/ci.yml)
and unzip it, or build the file locally with Node.js 22.

```sh
cd frontend
npm ci
npm run demo
```

Open `frontend/dist/demo.html` from the repository root. The replay needs no
server, weights or GPU. To generate from your own prompt, follow the
[live dashboard setup](TRAINING.md#run-live-inference). The repository excludes
model weights and training data.

## What the experiments showed

Cross-entropy (CE) is measured in nats per next-token target. Lower is better.
Each row is a separate comparison.

| Question | Finding | Evidence |
| --- | --- | --- |
| How close were the longer runs? | With the same 20.48 million training targets, MoE finished 0.00128 nats lower. Dense finished training in 26.4 minutes vs 54.7 for MoE in separate laptop sessions. | [20,000-step comparison](reports/matched-20k/README.md) |
| What happened at a smaller budget? | **Dense won all three paired seeds.** Mean full-development CE was 3.8301 dense vs 3.9415 MoE after 200 steps on 1,000 stories. Active counts differed by 0.037%. | [Paired results](reports/tinystories-1k-full-validation/README.md) |
| Did a stronger balancing penalty help? | On 200 reserved stories, coefficient 0.1 reduced mean CE by 0.0137 against 0.01. Two seeds improved and one effectively tied. | [Ablation](reports/balance-ablation-1k/README.md) · [Confirmation](reports/balance-confirmation/README.md) |
| Did the longer run produce coherent stories? | The 20,000-step model can form sentences but loses track of characters. Only one of six fixed examples predicted the end token within 64 new tokens. | [All outputs](reports/story-5k-20k/samples.json) · [Evaluation](reports/story-5k-20k/evaluation.json) |

The longer comparison used 5,000 stories and one paired seed. Both the training
budget and corpus changed between studies. The results describe these runs only.

## Inference speed

The [request-local KV cache](src/moelab/model/cache.py) reuses grouped keys and
values until the 128-token window slides. With one 64-token prompt and 64 new
tokens, median CPU latency fell from **390 ms to 158 ms (2.48x)**. The same
workload on the laptop GPU saw a 1.14x speedup. With a 120-token prompt the GPU
was slower with caching. [See all 12 workloads and raw timings](reports/inference-cache/README.md).

## Inside the implementation

| Component | What to inspect |
| --- | --- |
| [Tokenizer](src/moelab/tokenizer/bpe.py) and [data preparation](src/moelab/data/prepare.py) | Byte-level BPE with training-only merges, document deduplication and EOS boundaries. |
| [Decoder](src/moelab/model/transformer.py) and [attention](src/moelab/model/attention.py) | Two pre-norm blocks with rotary positions, grouped-query attention and tied embeddings. |
| [Sparse layer](src/moelab/model/moe.py) | Each token visits two of four SwiGLU experts per block. The layer normalizes their gate weights and combines outputs without dropping tokens. |
| [Training loop](src/moelab/training/loop.py) and [resume test](tests/test_training.py) | BF16 training, accumulation, optimizer and RNG recovery, plus a CPU test comparing resumed and uninterrupted weights. |
| [Evaluation](scripts/evaluate_run.py) and [scoring](src/moelab/evals/full_stream.py) | Checkpoint and data checks, target-weighted CE and complete tail coverage. |
| [FastAPI](src/moelab/serving/api.py) and [React](frontend/src/demo.tsx) | Optional routing traces during generation and a replay tested in Chromium without networking. |

See the [reproduction guide](TRAINING.md) for data preparation, checkpoint
management, evaluation, CLI generation, API startup and [test commands](TRAINING.md#run-checks).
