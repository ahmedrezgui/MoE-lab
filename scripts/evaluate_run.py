"""Compare sampled-best and final checkpoints on the same complete development stream."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from moelab.evals.full_stream import evaluate_full_stream
from moelab.training.loop import file_hash, load_checkpoint


def evaluate_run(run: Path, data: Path) -> dict:
    summary = json.loads((run / "run_summary.json").read_text(encoding="utf-8"))
    if summary["final_step"] != summary["training_config"]["max_steps"]:
        raise ValueError("Expected a completed training run")
    for name in ("ids_val.bin", "tokenizer.json"):
        if file_hash(data / name) != summary["data_hashes"][name]:
            raise ValueError(f"Training fingerprint mismatch for {name}")
    if file_hash(run / "tokenizer.json") != summary["data_hashes"]["tokenizer.json"]:
        raise ValueError("Serving tokenizer differs from training")

    curve = []
    with (run / "metrics.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if "val_ce" in row:
                curve.append({k: row[k] for k in ("step", "train_loss", "val_ce") if k in row})
    # The untrained baseline at step zero is never a candidate for best.pt.
    best = min(curve[1:], key=lambda row: row["val_ce"])
    ids = np.memmap(data / "ids_val.bin", dtype="<u2", mode="r")
    scores = {}
    for name, prefix, point in (("best", "best", best), ("last", "final", curve[-1])):
        checkpoint = run / f"{name}.pt"
        digest = file_hash(checkpoint)
        model, saved = load_checkpoint(checkpoint)
        if (
            saved["step"] != summary[f"{prefix}_step"]
            or point["step"] != saved["step"]
            or point["val_ce"] != summary[f"{prefix}_val_ce"]
            or any(
                saved[k] != summary[k]
                for k in (
                    "model_config",
                    "training_config",
                    "data_hashes",
                    "best_step",
                    "best_val_ce",
                )
            )
        ):
            raise ValueError(f"{name}.pt, metrics and training summary disagree")
        scores[name] = {
            "step": saved["step"],
            "checkpoint_sha256": digest,
            **evaluate_full_stream(model, ids),
        }
        if file_hash(checkpoint) != digest:
            raise ValueError("Checkpoint changed during evaluation")
    return {
        "training": summary,
        "validation_curve": curve,
        "evaluation": {
            "device": "cpu",
            "torch": str(torch.__version__),
            "threads": torch.get_num_threads(),
        },
        "full_stream": scores,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("checkpoints/moe"))
    parser.add_argument("--data", type=Path, default=Path("data/tinystories-5k-eos"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    torch.set_num_threads(2)
    report = evaluate_run(args.run, args.data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    for label, score in report["full_stream"].items():
        print(
            f"{label} step {score['step']}: CE {score['val_ce']:.6f}, "
            f"perplexity {score['val_perplexity']:.4f}"
        )
