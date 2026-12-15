from pathlib import Path

import pytest

from oralcls.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def test_baseline_inherits_data_config():
    cfg = load_config(ROOT / "configs/train/baseline.yaml")
    assert cfg["data"]["n_folds"] == 5
    assert cfg["model"]["name"] == "efficientnet_b4"
    assert "_base_" not in cfg


def test_dotted_overrides_are_typed():
    cfg = load_config(
        ROOT / "configs/train/baseline.yaml",
        overrides=["train.epochs=3", "model.pretrained=true", "data.root=/tmp/x"],
    )
    assert cfg["train"]["epochs"] == 3
    assert cfg["model"]["pretrained"] is True
    assert cfg["data"]["root"] == "/tmp/x"


def test_bad_override_raises():
    with pytest.raises(ValueError):
        load_config(ROOT / "configs/data.yaml", overrides=["no_equals_sign"])
