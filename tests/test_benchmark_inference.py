import json
from pathlib import Path

import pytest
import torch
from scripts.benchmark_inference import benchmark_case, summarize

from moelab.config import ModelConfig
from moelab.model.transformer import Transformer


def test_latency_percentiles_and_batched_throughput():
    result = summarize(list(range(20, 0, -1)), tokens=42)
    assert result["median_ms"] == 10.5
    assert result["p95_ms"] == 19
    assert result["tokens_per_second"] == 4000


def test_benchmark_pairs_and_fixed_work():
    torch.set_num_threads(2)
    model = Transformer(
        ModelConfig(vocab_size=256, d_model=64, n_layers=1, n_heads=4, n_kv_heads=2, max_seq_len=32)
    )
    sizes = []
    handle = model.register_forward_pre_hook(lambda _, args: sizes.append(args[0].size(1)))
    prompt = torch.zeros((2, 30), dtype=torch.long)
    result = benchmark_case(model, prompt, new_tokens=5, warmups=1, repeats=2)
    handle.remove()
    reference = [30, 31, 32, 32, 32]
    cached = [30, 1, 1, 32, 32]
    assert sizes == reference + cached + cached + reference + reference + cached
    assert result["greedy_ids_match"] and model.training
    assert result["incremental_steps"] == result["sliding_recomputations"] == 2
    for key in ("reference", "cached"):
        assert len(result[key]["request_ms"]) == 2
        assert result[key]["tokens_per_second"] == pytest.approx(10000 / result[key]["median_ms"])
    with pytest.raises(ValueError):
        benchmark_case(model, prompt, new_tokens=5, warmups=0, repeats=2)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_published_benchmark_records(device):
    report = json.loads(Path(f"reports/inference-cache/{device}.json").read_text())
    checkpoint = json.loads(Path("reports/story-5k-20k/evaluation.json").read_text())
    assert (
        report["checkpoint"]["checkpoint_sha256"]
        == checkpoint["full_stream"]["last"]["checkpoint_sha256"]
    )
    assert report["checkpoint"]["device"].split(":")[0] == device
    assert report["protocol"]["repeats_per_mode"] == 20
    assert len(report["cases"]) == 6
    assert {(c["batch_size"], c["prompt_tokens_per_sequence"]) for c in report["cases"]} == {
        (batch, length) for batch in (1, 8) for length in (8, 64, 120)
    }
    for case in report["cases"]:
        assert case["greedy_ids_match"]
        assert case["incremental_steps"] + case["sliding_recomputations"] == 63
        assert case["new_tokens_per_sequence"] == 64
        for key in ("cached", "reference"):
            times = case[key]["request_ms"]
            assert len(times) == 20 and min(times) > 0
            assert summarize(times, 64 * case["batch_size"]) == case[key]
        assert case["speedup"] == pytest.approx(
            case["reference"]["median_ms"] / case["cached"]["median_ms"]
        )
