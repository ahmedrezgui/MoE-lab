import pytest
import torch

from moelab.config import ModelConfig
from moelab.inference.generate import generate
from moelab.inference.routing import capture_routing
from moelab.model.transformer import Transformer


def build_model(moe=True, kv_heads=2):
    torch.manual_seed(31)
    torch.set_num_threads(2)
    cfg = ModelConfig(
        vocab_size=256,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=kv_heads,
        max_seq_len=32,
        moe={"n_experts": 4, "top_k": 2} if moe else None,
    )
    return Transformer(cfg)


@pytest.mark.parametrize("moe", [False, True])
@pytest.mark.parametrize("kv_heads", [1, 2, 4])
@torch.no_grad()
def test_prefill_and_decode_match_full_forward(moe, kv_heads):
    model = build_model(moe, kv_heads).eval()
    ids = torch.randint(256, (2, 32))
    expected, _ = model(ids)
    cache = model.new_cache()
    parts = [model(ids[:, :12], cache=cache)[0]]
    for i in range(12, ids.size(1)):
        logits, _ = model(ids[:, i : i + 1], cache=cache)
        parts.append(logits)
    torch.testing.assert_close(torch.cat(parts, dim=1), expected, atol=2e-6, rtol=1e-5)
    for layer in cache:
        assert layer.length == 32
        assert layer.allocated_bytes == 2 * ids.size(0) * kv_heads * 32 * model.cfg.head_dim * 4
    with pytest.raises(ValueError, match="capacity"):
        model(ids[:, :1], cache=cache)


def test_request_local_caches_and_invalid_usage():
    model = build_model()
    ids = torch.tensor([[1, 2, 3]])
    first, second = model.new_cache(), model.new_cache()
    with pytest.raises(ValueError, match="evaluation mode"):
        model(ids, cache=first)
    model.eval()
    with pytest.raises(ValueError, match="gradients"):
        model(ids, cache=first)
    with torch.no_grad():
        with pytest.raises(ValueError, match="targets"):
            model(ids, ids, cache=first)
        model(ids, cache=first)
        model(ids.flip(1), cache=second)
        with pytest.raises(ValueError, match="one token"):
            model(ids, cache=first)
        with pytest.raises(ValueError, match="batch"):
            model(torch.tensor([[1], [2]]), cache=first)
        with pytest.raises(ValueError, match="synchronized"):
            model(ids, cache=[])
        logits, _ = model(ids[:, :1], cache=first)
        expected, _ = model(torch.tensor([[1, 2, 3, 1]]))
        torch.testing.assert_close(logits, expected[:, -1:])
        assert first[0].length == 4 and second[0].length == 3
        assert all("cache" not in key for key in model.state_dict())


@pytest.mark.parametrize("prompt_size", [1, 29, 32, 34])
@pytest.mark.parametrize("temperature", [0, 0.8])
def test_sampler_sliding_context_and_seeded_parity(prompt_size, temperature):
    model = build_model()
    ids = torch.randint(256, (2, prompt_size))
    kwargs = dict(max_new_tokens=7, temperature=temperature, top_p=0.9, top_k=30)
    reference = generate(model, ids, generator=torch.Generator().manual_seed(42), **kwargs)
    sizes = []
    handle = model.register_forward_pre_hook(lambda _, args: sizes.append(args[0].size(1)))
    result = generate(
        model, ids, generator=torch.Generator().manual_seed(42), use_cache=True, **kwargs
    )
    handle.remove()
    assert torch.equal(reference, result)
    assert sizes == [min(prompt_size, 32)] + [
        1 if prompt_size + step <= 32 else 32 for step in range(1, 7)
    ]
    assert model.training


def test_cache_preserves_routing_and_early_eos():
    model = build_model()
    prompt = torch.tensor([[1, 2, 3]])
    with capture_routing(model) as baseline:
        expected = generate(model, prompt, 8, temperature=0)
    with capture_routing(model) as cached:
        actual = generate(model, prompt, 8, temperature=0, use_cache=True)
    assert torch.equal(actual, expected)
    for a, b in zip(baseline, cached, strict=True):
        assert a["selected"] == b["selected"]
        torch.testing.assert_close(torch.tensor(a["weights"]), torch.tensor(b["weights"]))
    early = generate(
        model, prompt, 8, temperature=0, use_cache=True, eos_token_id=expected[0, 3].item()
    )
    assert torch.equal(early, expected[:, :4])
    assert generate(model, prompt, 0, use_cache=True) is prompt
