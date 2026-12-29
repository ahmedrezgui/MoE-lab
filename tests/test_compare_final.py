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


def test_recorded_pair_matches_protocol_and_selection_sensitivity():
    dense = json.loads(Path("reports/matched-20k/dense.json").read_text())
    moe = json.loads(Path("reports/story-5k-20k/evaluation.json").read_text())
    pair = compare_final(dense, moe)
    assert pair["steps"] == 20_000 and pair["seed"] == 42
    assert pair["ce_moe_minus_dense"] == pytest.approx(-0.0012823126082950331)
    assert dense["full_stream"]["best"]["val_ce"] < moe["full_stream"]["best"]["val_ce"]
    for report in (dense, moe):
        assert report["training"]["session_training_tokens"] == pair["training_targets_per_run"]
        assert report["training"]["start_step"] == 0
        assert len(report["validation_curve"]) == 81
