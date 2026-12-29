# KV cache benchmark

On a single 64-token prompt, caching reduced median CPU latency from **390.4 ms
to 157.5 ms** for 64 new tokens. The same workload on CUDA went from 740.9 ms
to 647.3 ms. Benefits depended on prompt length, batch size and device. All
12 comparisons produced identical greedy token IDs across both execution paths.

## Measured results

Latency is in milliseconds per request. Throughput counts all newly generated
tokens in the batch per second. **Ratio** divides uncached median latency by
cached median latency. Values below 1 mean caching took longer.

| Device | Batch | Prompt tokens | Median | Cached median | p95 | Cached p95 | Tokens/s | Cached tokens/s | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | 1 | 8 | 276.0 | 151.6 | 394.6 | 218.8 | 232 | 422 | 1.821 |
| CPU | 1 | 64 | 390.4 | 157.5 | 519.2 | 244.8 | 164 | 406 | 2.479 |
| CPU | 1 | 120 | 422.5 | 372.0 | 572.3 | 475.1 | 151 | 172 | 1.136 |
| CPU | 8 | 8 | 670.8 | 217.9 | 973.0 | 320.7 | 763 | 2350 | 3.078 |
| CPU | 8 | 64 | 1295.2 | 251.1 | 1488.6 | 270.9 | 395 | 2039 | 5.159 |
| CPU | 8 | 120 | 1644.7 | 1456.9 | 1795.5 | 1701.4 | 311 | 351 | 1.129 |
| CUDA | 1 | 8 | 715.6 | 616.8 | 762.7 | 699.5 | 89 | 104 | 1.160 |
| CUDA | 1 | 64 | 740.9 | 647.3 | 960.4 | 691.9 | 86 | 99 | 1.145 |
| CUDA | 1 | 120 | 710.6 | 762.1 | 895.2 | 975.6 | 90 | 84 | 0.932 |
| CUDA | 8 | 8 | 643.9 | 622.3 | 724.9 | 705.6 | 795 | 823 | 1.035 |
| CUDA | 8 | 64 | 634.3 | 636.9 | 725.4 | 706.6 | 807 | 804 | 0.996 |
| CUDA | 8 | 120 | 625.8 | 644.1 | 709.6 | 776.2 | 818 | 795 | 0.972 |

[CPU measurements](cpu.json) and [CUDA measurements](cuda.json) include raw
request timings, device, software versions, model fingerprint and benchmark
source hash. [Reproduction commands](../../TRAINING.md#measure-generation-speed)
use the same defaults.

## Protocol

The [benchmark](../../scripts/benchmark_inference.py) used the final step-20,000
MoE checkpoint on an Intel Core i7-11370H with two PyTorch threads and an
NVIDIA GeForce RTX 3050 Ti Laptop GPU. The devices ran sequentially after dense
training finished. Both used FP32, batch sizes 1 and 8, three warmups per mode
and 20 measured requests per mode for each case. Each pair alternated execution
order. CUDA synchronized on both sides of the timer.

Prompt IDs come from cycling a fixed tokenized story prefix, with different
starting positions across batch rows. Greedy decoding continued for 64 tokens
per sequence even if EOS appeared. Each request started with an empty cache.
Timing includes prefill, allocation, decoding and token selection. It excludes
model loading, tokenization, input transfer, routing hooks and HTTP overhead.

## Interpreting the results

- At prompt lengths 8 and 64, all 63 passes after prefill reused cached keys and
  values. The largest CPU gain (5.16x) occurred for batch 8 with a 64-token prompt.
- At 120 prompt tokens, only 8 steps reused the cache. The other 55 recomputed
  the full sliding window to preserve the reference context. The cached CUDA
  path was slower at both batch sizes in this case.
- At batch 8 and prompt length 64, the CUDA difference was under one percent.
  Treat that as a tie. The measurements include all model and dispatch costs,
  so they cannot isolate the time spent in attention.
- The p95 is the 19th ordered observation out of 20 and is sensitive to system
  noise. These measurements describe one laptop, checkpoint and fixed-work
  protocol. Sampling, different kernels, live tracing and concurrent requests can
  change results. Matching IDs here does not guarantee identical output on
  every platform.
