# MoE Lab model card

MoE Lab is a small decoder-only transformer trained from random initialization
on synthetic English stories. It supports story continuation, routing inspection
and experiments with sparse feed-forward layers. It has no instruction tuning,
factuality evaluation or safety evaluation. Generated text can be inconsistent,
fabricated or inappropriate.

## Recorded model

The [offline demo](README.md#try-the-recorded-demo) uses the final checkpoint
at step **20,000**, training seed 42. The live launcher serves the local
`checkpoints/moe/last.pt`, which may change after retraining. The [recorded
run](reports/story-5k-20k/evaluation.json) contains both checkpoint fingerprints,
the resolved configs, data hashes, environment and validation history.

| Property | Value |
| --- | --- |
| Final checkpoint SHA-256 | `cc1334b2e70992419b3648665e3107533b55636e12dda1e9ca6876f94bff5409` |
| Total / estimated active parameters per token | 1,213,056 / 689,280 |
| Decoder | 2 blocks, width 128, RMSNorm, rotary positions, 4 query heads, 2 key/value heads |
| Experts | 4 independent SwiGLU networks per block, hidden width 341, top-2 routing, no token dropping |
| Embeddings | Tied input and output weights, 512 byte-level BPE entries including EOS 511 |
| Context | 128 tokens, sliding window during generation |
| Optimization | AdamW, peak learning rate 0.001, 10 warmup steps, BF16 autocast, FP32 weights |
| Batch | 2 sequences × 128 targets × 4 accumulation steps per update |
| Training | 20,000 updates, 20,480,000 prediction targets sampled with replacement, balancing coefficient 0.1 |

The active parameter count estimates participating weights. It does not measure
FLOPs or latency. The implementation dispatches tokens with a Python loop over
experts. Training took **54.7 minutes** on one GeForce RTX 3050 Ti Laptop GPU
at about 6,235 targets/s including validation, logging and checkpoint writes.
The 45.17 MiB peak allocation covers the PyTorch allocator only.

## Data

The [source manifest](reports/story-5k-2k/source-manifest.json) records the pinned
TinyStories revision `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64` and the source
card's CDLA-Sharing-1.0 notice. Retain the notice and source card with downloads.
The corpus and weights are excluded from Git.

The run reused the [prepared 5k corpus](reports/story-5k-10k/data-metadata.json).
The training, development and tokenizer hashes match the 20,000-step record.
The first 5,000 training stories and 100 validation stories yielded 1,817,852
and 28,668 tokens respectively. Normalized exact duplicate and overlap checks
retained all documents. Near-duplicates remain possible, and the source prefixes
are not random samples.

BPE fitting used the first 65,536 bytes of the filtered training documents.
Merges stayed within documents. The packed stream includes one EOS per document
and allows attention across document boundaries.

## Checkpoint selection

During training a fixed sample of 1,024 targets determined which snapshot to
save as `best.pt`. The default launcher always serves `last.pt`. The
[run evaluator](scripts/evaluate_run.py) scored both saved checkpoints on the
complete development stream without additional training.

| Checkpoint | Update | Sampled CE | Full CE | Full perplexity |
| --- | ---: | ---: | ---: | ---: |
| Lowest sampled CE | 14,750 | **1.8653** | 1.8145 | 6.1378 |
| Final | 20,000 | 1.8880 | **1.8037** | **6.0722** |

The [sampled evaluation](src/moelab/evals/perplexity.py) draws eight 128-token
blocks with seed 123. The [full evaluation](src/moelab/evals/full_stream.py)
scores each target from position 1 to 28,667 once. It resets context every 128
tokens, includes the 123-target tail and counts EOS and cross-document transitions.
Both use FP32 and exclude the auxiliary balancing term. The full score divides
total negative log likelihood by the number of targets, then exponentiates CE
for perplexity.

The ranking changed with coverage and block alignment. This is one seed on
previously inspected development data. Only two checkpoints received full
scoring, so the experiment cannot identify the best step across the entire run.

## Generation and routing

[All six samples](reports/story-5k-20k/samples.json) use the same three prompts
with greedy decoding and temperature 0.8 sampling. The sampled runs use top-k 40,
top-p 0.95 and sampling seed 42. CPU generation stops at EOS or 64 new tokens.
Five outputs hit the cap, sometimes mid-word. The sampled fox story illustrates
how quickly the subject can drift.

> The little fox was very scared. He thanked the kind poison clapping, and the fish came out.

The [routing traces](reports/story-5k-20k/routing.json) record original token IDs,
router probabilities, selected experts, normalized weights and counts.
The capture hook observes logits on the generation forward passes and computes
top-k from them. It keeps the first pass for each position. A sampled token has a
routing row only once it becomes an input. Re-inspecting decoded text can change
token boundaries. Assignment frequency alone cannot establish specialization.

## Matched dense baseline

The [20,000-step comparison](reports/matched-20k/README.md) holds training
targets, seed, backbone, tokenization and optimization settings fixed. The
dense model uses a single width-683 SwiGLU block in each layer. The 256-weight
gap between active estimates is 0.037%. Total capacity and executed operations
differ. At the final step, full CE was 1.80501 dense and 1.80373 MoE. Under
sampled-best selection, full CE was 1.79778 dense and 1.81446 MoE. This single
seed does not establish a reliable ranking.

## Related experiments

- [Dense vs sparse](reports/tinystories-1k-full-validation/README.md) compared
  three paired seeds after 200 steps. Dense had lower CE in every pair.
- The [balancing sweep](reports/balance-ablation-1k/README.md) led to a
  [confirmation on 200 reserved stories](reports/balance-confirmation/README.md).
  Coefficient 0.1 had a modest mean advantage over 0.01. These stories have
  since been inspected. The study evaluated earlier 200-step checkpoints.
- Earlier [2,000-step](reports/story-5k-2k/README.md) and
  [10,000-step](reports/story-5k-10k/full-validation.json) runs used separate
  training schedules. Their scores are independent runs, not points along the
  current training curve.

Follow the [training guide](TRAINING.md) to prepare the corpus, train, score
and export a new recording. Fresh GPU runs may produce different weights.
