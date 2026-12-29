# MoE Lab

MoE Lab implements a mixture-of-experts language model from scratch in PyTorch.
The model has 1.21 million parameters and was trained on 5,000 stories from
[TinyStories](reports/story-5k-2k/source-manifest.json). In each of two
transformer blocks, a router selects two of four experts for each token.
The dashboard shows the selected experts and their weights.

## Try the recorded demo

[Open the demo](https://moe-lab.woodsyhoopoe3.chatgpt.site) to inspect six recorded
story continuations. Select a word or part of a word, then switch between
**Block 1** and **Block 2** to compare routing decisions. Copy the URL to
share the selected example, token and block.

[![The first block routes “little” to experts 0 and 1 with weights of 22.3% and 77.7%](assets/routing-demo.png)](https://moe-lab.woodsyhoopoe3.chatgpt.site/#sample=1&token=5&block=1)

To build an offline copy, run these commands from the repository root with Node.js 22 installed.

```sh
cd frontend
npm ci
npm run demo
```

Open `dist/demo.html` in a browser. The file includes the recordings and runs without a server.

## Generate from your own prompt

Local inference requires Python 3.11 or newer, PyTorch and a trained checkpoint.
The repository excludes the training data and model weights. Follow the
[setup and training guide](TRAINING.md) to prepare the data and train the model.

Once `checkpoints/moe/last.pt` and `checkpoints/moe/tokenizer.json` exist, run
this command from the repository root with your Python environment active.

```sh
python scripts/generate.py --prompt "The little fox" --device cpu --use-cache
```

To inspect routing for your own text, [start the API and dashboard](TRAINING.md#run-live-inference).

## Evaluation

The MoE model and a dense baseline each trained for 20,000 updates on the
same 20.48 million prediction targets. The table compares their final
checkpoints on 28,667 development targets.
Lower cross-entropy and perplexity indicate better next-token predictions.

| Model | Total parameters | Estimated active parameters per token | Cross-entropy (nats) | Perplexity |
| --- | ---: | ---: | ---: | ---: |
| Dense | 689,024 | 689,024 | 1.8050 | 6.08 |
| MoE | 1,213,056 | 689,280 | 1.8037 | 6.07 |

The final scores were nearly identical. Selecting each model’s checkpoint by
its lowest loss on a 1,024-target sample reversed the ranking. The
[comparison report](reports/matched-20k/README.md) covers both selection methods
and the limits of using one training seed.

## Inference speed

For a 64-token prompt and 64 generated tokens, the [KV cache](src/moelab/model/cache.py)
reduced median latency from 390 ms to 158 ms on CPU and from 741 ms to 647 ms
on GPU. Once the 128-token context window slides, the model recomputes the
full window. With a 120-token prompt, caching increased GPU latency from
711 ms to 762 ms. See the [benchmark results](reports/inference-cache/README.md)
for hardware, batch sizes and raw timings.

## Reference

- [Model architecture, training data and limitations](MODEL_CARD.md)
- [Tokenizer](src/moelab/tokenizer/bpe.py), [decoder](src/moelab/model/transformer.py) and [expert routing](src/moelab/model/moe.py)
- [Training loop](src/moelab/training/loop.py) and [checkpoint evaluation](scripts/evaluate_run.py)
- [Three-seed dense comparison](reports/tinystories-1k-full-validation/README.md) and [load-balancing experiments](reports/balance-confirmation/README.md)
- [Test and build commands](TRAINING.md#run-checks)
