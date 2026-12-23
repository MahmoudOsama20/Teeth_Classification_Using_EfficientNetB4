import numpy as np
import pandas as pd
import pytest

pytest.importorskip("cv2")
pytest.importorskip("sklearn")

from oralcls.constants import CLASS_NAMES, NUM_CLASSES  # noqa: E402
from oralcls.metrics import PROBABILITY_COLUMNS  # noqa: E402
from oralcls.probe import nested_probabilities, probe  # noqa: E402

GRID = [0.001, 0.1]


def made_up(per_class: int = 20, signal: float = 3.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Features in which every class has its own direction, with labels and 5 folds."""
    y = np.repeat(np.arange(NUM_CLASSES), per_class)
    x = np.random.default_rng(0).normal(size=(len(y), 12))
    x[np.arange(len(y)), y] += signal
    return x, y, np.arange(len(y)) % 5


def test_learns_clear_classes_and_guesses_without_a_signal():
    x, y, folds = made_up()
    chances, chosen = nested_probabilities(x, y, folds, GRID)
    np.testing.assert_allclose(chances.sum(axis=1), 1)
    assert (chances.argmax(axis=1) == y).mean() > 0.8
    assert len(chosen) == 5
    x, y, folds = made_up(signal=0)
    chances, _ = nested_probabilities(x, y, folds, GRID)
    assert (chances.argmax(axis=1) == y).mean() < 0.3


def test_the_labels_of_a_fold_never_reach_its_own_predictions():
    x, y, folds = made_up(signal=1.0)
    before, _ = nested_probabilities(x, y, folds, GRID)
    changed = y.copy()
    changed[folds == 2] = np.random.default_rng(1).permutation(changed[folds == 2])
    after, _ = nested_probabilities(x, changed, folds, GRID)
    np.testing.assert_array_equal(before[folds == 2], after[folds == 2])
    assert not np.array_equal(before[folds != 2], after[folds != 2])


def test_the_classifier_setting_is_chosen_without_the_scored_fold(monkeypatch):
    x, y, folds = made_up()
    used = []

    def spy(features, labels, folds, make_model):
        used.append(set(folds.ravel()))
        assert len(features) == len(labels) == len(folds)
        return [0.0]

    monkeypatch.setattr("oralcls.probe.cross_validate", spy)
    nested_probabilities(x, y, folds, GRID)
    assert used == [set(range(5)) - {fold} for fold in range(5) for _ in GRID]


def test_every_photo_is_scored_once_per_repeat_and_shared_people_are_refused():
    x, y, folds = made_up()
    photos = pd.DataFrame({"label": np.array(CLASS_NAMES)[y], "fold_r0": folds})
    photos["fold_r1"] = (folds + 1) % 5
    photos["path"] = photos["group_id"] = [f"{i:03d}" for i in range(len(y))]
    table, chosen = probe("made_up", photos, x, GRID)
    assert table.groupby("repeat")["path"].nunique().tolist() == [len(y), len(y)]
    assert sum(chosen.values()) == 10
    np.testing.assert_allclose(table[list(PROBABILITY_COLUMNS)].sum(axis=1), 1)

    photos.loc[1, "group_id"] = photos.loc[0, "group_id"]  # one person in folds 0 and 1
    with pytest.raises(ValueError, match="both training and scoring"):
        probe("made_up", photos, x, GRID)
