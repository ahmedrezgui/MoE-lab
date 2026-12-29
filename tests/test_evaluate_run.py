import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from scripts.evaluate_run import evaluate_run

from moelab.config import ModelConfig, TrainingConfig
from moelab.tokenizer.bpe import BPETokenizer
from moelab.training.loop import train


def test_evaluate_completed_run(tmp_path):
    torch.set_num_threads(2)
    run = tmp_path / "run"
    BPETokenizer().save(tmp_path / "tokenizer.json")
    for split in ("train", "val"):
        np.arange(100, dtype="<u2").tofile(tmp_path / f"ids_{split}.bin")
    train(
        ModelConfig(
            vocab_size=256, d_model=64, n_heads=4, n_kv_heads=2, n_layers=1, max_seq_len=32
        ),
        TrainingConfig(
            lr=0.001, batch_size=1, max_steps=2, warmup_steps=0, precision="fp32", eval_every=1
        ),
        data_dir=tmp_path,
        output_dir=run,
    )
    report = evaluate_run(run, tmp_path)
    assert [p["step"] for p in report["validation_curve"]] == [0, 1, 2]
    assert report["full_stream"]["last"]["step"] == 2
    assert report["full_stream"]["best"]["scored_targets"] == 99
    summary = run / "run_summary.json"
    original = summary.read_text()
    summary.write_text(json.dumps(json.loads(original) | {"best_step": 99}))
    with pytest.raises(ValueError, match="disagree"):
        evaluate_run(run, tmp_path)
    summary.write_text(original)
    (tmp_path / "ids_val.bin").write_bytes(b"changed")
    with pytest.raises(ValueError, match="fingerprint"):
        evaluate_run(run, tmp_path)


def test_published_run_is_internally_consistent():
    root = Path("reports/story-5k-20k")
    report = json.loads((root / "evaluation.json").read_text())
    samples = json.loads((root / "samples.json").read_text(encoding="utf-8"))
    final = report["full_stream"]["last"]
    assert final["checkpoint_sha256"] == samples["checkpoint"]["checkpoint_sha256"]
    assert final["step"] == samples["checkpoint"]["step"] == 20_000
    assert len(samples["samples"]) == 6
    for score in report["full_stream"].values():
        assert score["scored_targets"] == 28_667
        ce = score["summed_nll"] / score["scored_targets"]
        assert score["val_ce"] == pytest.approx(ce)
        assert score["val_perplexity"] == pytest.approx(math.exp(ce))
    best = min(report["validation_curve"][1:], key=lambda p: p["val_ce"])
    assert best["step"] == report["full_stream"]["best"]["step"]
    assert best["val_ce"] < report["validation_curve"][-1]["val_ce"]
    assert final["val_ce"] < report["full_stream"]["best"]["val_ce"]


def test_recorded_traces_match_sample_order_and_top_k_gates():
    root = Path("reports/story-5k-20k")
    samples = json.loads((root / "samples.json").read_text(encoding="utf-8"))
    routing = json.loads((root / "routing.json").read_text(encoding="utf-8"))
    assert routing["checkpoint_sha256"] == samples["checkpoint"]["checkpoint_sha256"]
    for trace, sample in zip(routing["traces"], samples["samples"], strict=True):
        assert sample["text"].startswith(trace["text"])
        assert len(trace["tokens"]) == sample["prompt_tokens"] + sample["generated_tokens"] - 1
        assert len(trace["layers"]) == 2
        for layer in trace["layers"]:
            assert len(layer["probabilities"]) == len(trace["tokens"])
            probs = torch.tensor(layer["probabilities"])
            weights, selected = probs.topk(2, dim=-1)
            assert selected.tolist() == layer["selected"]
            assert torch.allclose(
                weights / weights.sum(-1, keepdim=True), torch.tensor(layer["weights"])
            )
            assert torch.bincount(selected.flatten(), minlength=4).tolist() == layer["counts"]
