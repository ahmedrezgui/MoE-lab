"""Record all fixed prompts/settings for the portfolio demo without cherry-picking."""

import argparse
import json
from pathlib import Path

import torch

from moelab.inference.demo import DEFAULT_CHECKPOINT, EXAMPLE_PROMPTS, DemoModel

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    p.add_argument("--device", default="cpu")
    p.add_argument("--traces", type=Path, help="Save generation routing alongside samples")
    p.add_argument("--output", required=True)
    a = p.parse_args()
    output = Path(a.output)
    if a.traces and (a.traces.exists() or output.resolve() == a.traces.resolve()):
        p.error("Choose a separate new file for routing traces.")
    if output.exists():
        p.error("Output exists; choose a new file.")
    torch.set_num_threads(2)
    engine = DemoModel(a.checkpoint, a.device)
    samples, traces = [], []
    for prompt in EXAMPLE_PROMPTS:
        for temperature in (0.0, 0.8):
            sample = engine.complete(
                prompt, 64, temperature, 40, 0.95, 42, trace_routing=bool(a.traces)
            )
            if a.traces:
                traces.append(sample.pop("routing"))
            samples.append({"prompt": prompt, **sample})
    if a.traces:
        a.traces.parent.mkdir(parents=True, exist_ok=True)
        with a.traces.open("x", encoding="utf-8") as stream:
            json.dump(
                {"checkpoint_sha256": engine.info["checkpoint_sha256"], "traces": traces},
                stream,
                separators=(",", ":"),
                ensure_ascii=False,
            )
            stream.write("\n")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps({"checkpoint": engine.info, "samples": samples}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Saved all {len(samples)} fixed samples to {output}")
