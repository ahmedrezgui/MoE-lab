import json
from copy import deepcopy
from pathlib import Path

import pytest
from scripts.compare_final import compare_final

from moelab.config import load_model_config


@pytest.fixture
def pair():
    moe = json.loads(Path("reports/story-5k-20k/evaluation.json").read_text())
    dense = deepcopy(moe)
    dense["training"]["model_config"] = load_model_config("configs/dense.yaml").model_dump()
    return dense, moe


def test_configured_dense_budget(pair):
    result = compare_final(*pair)
    assert result["active_gap_params"] == 256
    assert result["training_targets_per_run"] == 20_480_000
    assert result["scored_targets_per_run"] == 28_667
    assert result["ce_moe_minus_dense"] == 0


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        ("training_config", "seed", 43),
        ("data_hashes", "ids_train.bin", "different"),
        ("model_config", "ffn_hidden_dim", 341),
        ("last", "step", 14750),
        ("last", "policy", "different"),
        ("last", "scored_targets", 1024),
        ("last", "includes_aux_loss", True),
        ("last", "val_perplexity", 99),
    ],
)
def test_reject_incompatible_runs(pair, section, field, value):
    dense, moe = pair
    root = dense["full_stream" if section == "last" else "training"]
    root[section][field] = value
    with pytest.raises(ValueError):
        compare_final(dense, moe)
