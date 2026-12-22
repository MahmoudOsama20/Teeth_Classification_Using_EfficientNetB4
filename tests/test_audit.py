from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("cv2")
pytest.importorskip("sklearn")

from oralcls.config import load_config  # noqa: E402
from oralcls.data.audit import (  # noqa: E402
    MostSimilarImage,
    balanced_accuracy,
    cross_validate,
    location_check,
)

ROOT = Path(__file__).parents[1]


def test_balanced_accuracy_weights_classes_equally():
    true = ["a"] * 8 + ["b"] * 2
    assert balanced_accuracy(true, ["a"] * 10) == 0.5
    assert balanced_accuracy(true, true) == 1.0


def test_cross_validate_scores_each_fold_with_a_model_that_never_saw_it():
    rng = np.random.default_rng(0)
    labels = np.repeat(["x", "y"], 40)
    features = rng.normal(size=(80, 3)) + (labels == "y")[:, None] * 4
    folds = np.stack([np.arange(80) % 5, (np.arange(80) // 2) % 5], axis=1)
    assert min(cross_validate(features, labels, folds)) > 0.95
    # Every item is its own duplicate in another fold, so copying a neighbour is always right.
    twice = np.concatenate([features, features])
    both = np.concatenate([labels, labels])
    leaky = np.concatenate([folds, (folds + 1) % 5])
    noise = np.random.default_rng(1).permutation(both[:80])
    noisy = np.concatenate([noise, noise])
    assert cross_validate(twice, noisy, leaky, MostSimilarImage) == [1.0, 1.0]


def test_body_location_alone_almost_separates_the_two_cancer_classes():
    """Documents the main shortcut in the data: MC and OC differ mostly in where they are."""
    data = load_config(ROOT / "configs/data.yaml")["data"]
    splits = pd.read_csv(ROOT / data["splits_csv"], keep_default_na=False)
    tags = pd.read_csv(ROOT / data["photo_tags_csv"], keep_default_na=False)
    assert min(location_check(splits, tags).values()) > 0.9
