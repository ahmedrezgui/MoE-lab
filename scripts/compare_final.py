"""Check the paired training and scoring protocol before comparing final CE."""

import argparse
import json
import math
from pathlib import Path

from moelab.config import ModelConfig
from moelab.model.budget import compare_budgets


def compare_final(dense: dict, moe: dict) -> dict:
    left, right = dense["training"], moe["training"]
    for key in ("data_hashes", "training_config", "evaluation"):
        if left[key] != right[key]:
            raise ValueError(f"Training {key} mismatch")
    budgets = compare_budgets(
        ModelConfig.model_validate(left["model_config"]),
        ModelConfig.model_validate(right["model_config"]),
    )
    if not budgets["within_0_1_percent"]:
        raise ValueError("Active parameter budgets differ by more than 0.1%")

    config = left["training_config"]
    context = left["model_config"]["max_seq_len"]
    steps = config["max_steps"]
    targets = steps * config["batch_size"] * config["grad_accum_steps"] * context
    scores = {}
    for name, report in (("dense", dense), ("moe", moe)):
        run = report["training"]
        score = report["full_stream"]["last"]
        if not (run["final_step"] == score["step"] == steps):
            raise ValueError("Expected final checkpoints at the configured horizon")
        if not (
            report["evaluation"]["device"] == "cpu"
            and score["precision"] == "fp32"
            and not score["includes_aux_loss"]
            and score["context_length"] == context
            and score["stream_tokens"] - 1 == score["scored_targets"] > 0
            and score["full_blocks"] * context + score["tail_targets"] == score["scored_targets"]
        ):
            raise ValueError("Expected full CPU fp32 coverage without auxiliary loss")
        ce = score["summed_nll"] / score["scored_targets"]
        if not math.isclose(ce, score["val_ce"]) or not math.isclose(
            math.exp(ce), score["val_perplexity"]
        ):
            raise ValueError("Inconsistent score")
        scores[name] = {
            "checkpoint_sha256": score["checkpoint_sha256"],
            "ce": ce,
            "perplexity": score["val_perplexity"],
        }

    a, b = dense["full_stream"]["last"], moe["full_stream"]["last"]
    for key in ("policy", "scored_targets", "batch_size"):
        if a[key] != b[key]:
            raise ValueError(f"Evaluation {key} mismatch")
    return {
        "seed": config["seed"],
        "steps": steps,
        "training_targets_per_run": targets,
        "active_gap_params": budgets["active_gap_params"],
        "scored_targets_per_run": a["scored_targets"],
        **scores,
        "ce_moe_minus_dense": scores["moe"]["ce"] - scores["dense"]["ce"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense", type=Path, required=True)
    parser.add_argument("--moe", type=Path, required=True)
    args = parser.parse_args()
    pair = [json.loads(p.read_text(encoding="utf-8")) for p in (args.dense, args.moe)]
    print(json.dumps(compare_final(*pair), indent=2, allow_nan=False))
