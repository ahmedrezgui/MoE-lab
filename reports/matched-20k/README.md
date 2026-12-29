# Dense vs MoE at 20,000 updates

## Protocol

**Primary endpoint** is full-development cross-entropy in nats on the final
step-20,000 checkpoint of each model. Report MoE minus dense, with a negative
value favoring MoE. Compare perplexities computed from those same scores.
Keep the sampled-best checkpoint evaluation as a secondary diagnostic.
The earlier MoE result was already known when this baseline was designed.

- Use the [existing MoE run](../story-5k-20k/evaluation.json) and train the
  dense model from scratch. Use training seed 42, the same token bytes, seed
  for block sampling, tokenizer, optimizer, schedule and BF16 training.
- Each run processes 20,480,000 targets sampled with replacement from 5,000
  training stories. Both use two decoder blocks, width 128 and 128-token context.
- Reuse the dense width 683 from the earlier [paired study](../tinystories-1k-200/README.md).
  The dense model has 689,024 weights. The top-2 MoE uses an estimated 689,280
  per token out of 1,213,056 total. The 256-weight gap is 0.037% of dense.
  This controls estimated active capacity. Compute, total weights and wall time differ.
- Score all 28,667 available targets from the first 100 validation stories on CPU
  in FP32, without balancing loss, in context-reset blocks of 128 plus the short tail.
  These stories were used for development. One paired seed supports a descriptive
  comparison only.

## Reproduce

Follow [data preparation](../../TRAINING.md#prepare-a-fresh-environment)
and [MoE training](../../TRAINING.md#train-or-resume) first. Run from the
repository root with the Python environment active. Choose new output paths.

```sh
python scripts/train.py --model configs/dense.yaml --output-dir checkpoints/dense-5k-20k --device cuda
python scripts/evaluate_run.py --run checkpoints/dense-5k-20k --output reports/my-pair/dense.json
python scripts/evaluate_run.py --run checkpoints/moe --output reports/my-pair/moe.json
python scripts/compare_final.py --dense reports/my-pair/dense.json --moe reports/my-pair/moe.json
```

Training outputs stay in separate directories. The dashboard continues to use
the MoE checkpoint.
