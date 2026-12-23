from pathlib import Path

import pytest

from oralcls.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def test_baseline_inherits_data_config():
    cfg = load_config(ROOT / "configs/train/baseline.yaml")
    assert cfg["data"]["n_folds"] == 5
    assert cfg["model"]["widths"] == [32, 64, 128, 256]
    assert "_base_" not in cfg


def test_the_random_label_run_repeats_the_recipe_of_the_real_one():
    runs = load_config(ROOT / "configs/train/models.yaml")["runs"]
    real, random = runs["dinov2_small_tuned"], runs["dinov2_small_tuned_shuffled"]
    assert random == {**real, "shuffle_labels": True, "repeats": 1}


def test_dotted_overrides_are_typed():
    cfg = load_config(
        ROOT / "configs/train/baseline.yaml",
        overrides=["train.images=3", "runs.new_recipe.balanced=false", "data.root=/tmp/x"],
    )
    assert cfg["train"]["images"] == 3
    assert cfg["runs"]["new_recipe"]["balanced"] is False
    assert cfg["data"]["root"] == "/tmp/x"


def test_bad_override_raises():
    with pytest.raises(ValueError):
        load_config(ROOT / "configs/data.yaml", overrides=["no_equals_sign"])
