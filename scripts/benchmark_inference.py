"""Paired, fixed-work greedy generation benchmark for one resident checkpoint."""

import argparse
import json
import math
import platform
import statistics
import time
from pathlib import Path

import torch

from moelab.inference.demo import DEFAULT_CHECKPOINT, DemoModel
from moelab.inference.generate import generate
from moelab.training.loop import file_hash

PROMPT = (
    "Once upon a time, a little fox found a strange door in the forest. "
    "The fox knocked twice, but nobody answered. "
)


def summarize(milliseconds, tokens):
    median = statistics.median(milliseconds)
    return {
        "request_ms": milliseconds,
        "median_ms": median,
        "p95_ms": sorted(milliseconds)[math.ceil(0.95 * len(milliseconds)) - 1],
        "tokens_per_second": 1000 * tokens / median,
    }


@torch.inference_mode()
def benchmark_case(model, prompt, new_tokens, warmups, repeats):
    """Alternate execution order, timing prompt prefill through the last prediction."""
    if new_tokens < 1 or warmups < 1 or repeats < 2:
        raise ValueError("Need positive new_tokens and warmups, and at least two repeats")
    batch, length = prompt.shape
    context = model.cfg.max_seq_len
    if not 0 < length <= context or not batch:
        raise ValueError("Expected a nonempty prompt within the context")
    times = {False: [], True: []}
    outputs = {}
    matches = True

    def synchronize():
        if prompt.is_cuda:
            torch.cuda.synchronize(prompt.device)

    for trial in range(warmups + repeats):
        for cached in (False, True) if trial % 2 == 0 else (True, False):
            synchronize()
            start = time.perf_counter()
            result = generate(model, prompt, new_tokens, temperature=0, use_cache=cached)
            synchronize()
            elapsed = 1000 * (time.perf_counter() - start)
            if trial >= warmups:
                times[cached].append(elapsed)
            outputs[cached] = result
        matches &= torch.equal(outputs[False], outputs[True])

    reference, optimized = [summarize(times[key], batch * new_tokens) for key in (False, True)]
    cached_steps = min(context - length, new_tokens - 1)
    return {
        "batch_size": batch,
        "prompt_tokens_per_sequence": length,
        "new_tokens_per_sequence": new_tokens,
        "incremental_steps": cached_steps,
        "sliding_recomputations": new_tokens - 1 - cached_steps,
        "greedy_ids_match": matches,
        "reference": reference,
        "cached": optimized,
        "speedup": reference["median_ms"] / optimized["median_ms"],
    }


def benchmark(engine, lengths, batch_sizes, new_tokens=64, warmups=3, repeats=20):
    device = engine.device
    seed_ids = engine.tokenizer.encode(PROMPT)
    report = {
        "checkpoint": {k: v for k, v in engine.info.items() if k != "checkpoint"},
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "threads": torch.get_num_threads(),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "cuda_runtime": torch.version.cuda,
        },
        "benchmark_sha256": file_hash(Path(__file__)),
        "protocol": {
            "warmups_per_mode": warmups,
            "repeats_per_mode": repeats,
            "prompt": PROMPT,
            "input_policy": "cycle prompt IDs, shift start by one ID per batch row",
            "decoding": "greedy fp32, fixed length, no EOS stopping or routing hooks",
            "scope": "wall clock including prefill, cache allocation and generation, "
            "excluding checkpoint loading, tokenization, transfers and output validation",
            "order": "alternating paired trials, synchronized at both boundaries on CUDA",
            "summary": "median request latency, nearest-rank p95, total generated tokens "
            "divided by median seconds, reference median divided by cached median",
        },
        "cases": [],
    }
    for batch in batch_sizes:
        for length in lengths:
            if not 1 <= length <= engine.model.cfg.max_seq_len or batch < 1:
                raise ValueError("Invalid prompt length or batch size")
            ids = seed_ids * math.ceil((length + batch - 1) / len(seed_ids))
            prompt = torch.tensor([ids[i : i + length] for i in range(batch)], device=device)
            case = benchmark_case(engine.model, prompt, new_tokens, warmups, repeats)
            report["cases"].append(case)
            print(
                f"batch {batch}, prompt {length}: {case['speedup']:.2f}x, "
                f"greedy IDs match: {case['greedy_ids_match']}",
                flush=True,
            )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--lengths", type=int, nargs="+", default=[8, 64, 120])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--new-tokens", type=int, default=64)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    report = benchmark(
        DemoModel(args.checkpoint, args.device),
        args.lengths,
        args.batch_sizes,
        args.new_tokens,
        args.warmups,
        args.repeats,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
