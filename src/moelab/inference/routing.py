"""Record a single sequence during autoregressive generation or inspection."""

from contextlib import ExitStack, contextmanager

GENERATION_SCOPE = (
    "Recorded during generation. Each position appears on its first forward pass. "
    "The last sampled token was never fed back to the model and has no routing row."
)


@contextmanager
def capture_routing(model, enabled=True):
    """Caller holds the model lock. Each subsequent forward adds one new position."""
    layers = []
    if not enabled or model.cfg.moe is None:
        yield layers
        return

    def capture(layer):
        def hook(module, args, logits):
            # Mirror MoELayer on the same device, before transferring rows to CPU.
            probs = logits.detach().float().softmax(-1)
            weights, selected = probs.topk(model.cfg.moe.top_k, dim=-1)
            if model.cfg.moe.top_k > 1:
                weights = weights / weights.sum(-1, keepdim=True)
            start = -1 if layer["selected"] else 0
            layer["probabilities"].extend(probs[start:].tolist())
            layer["weights"].extend(weights[start:].tolist())
            for row in selected[start:].tolist():
                layer["selected"].append(row)
                for expert in row:
                    layer["counts"][expert] += 1

        return hook

    with ExitStack() as stack:
        for index, block in enumerate(model.blocks):
            layer = {
                "layer": index,
                "probabilities": [],
                "selected": [],
                "weights": [],
                "counts": [0] * model.cfg.moe.n_experts,
            }
            layers.append(layer)
            handle = block.ffn.router.register_forward_hook(capture(layer))
            stack.callback(handle.remove)
        yield layers


def routing_result(tokenizer, ids, layers, scope):
    return {
        "scope": scope,
        "text": tokenizer.decode(ids),
        "tokens": [{"id": token, "text": tokenizer.decode([token])} for token in ids],
        "layers": layers,
    }
