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
