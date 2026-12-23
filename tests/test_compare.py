"""Tests the rule that picks the model for the app, with made-up models on the real folds."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from oralcls import compare
from oralcls.compare import CURRENT, SIZES, average, gain_table, pick, pick_for_every_fold
from oralcls.constants import CODE_TO_INDEX, NUM_CLASSES
from oralcls.metrics import PROBABILITY_COLUMNS, score_draws
from oralcls.report import MODELS, RANDOM_LABELS

ROOT = Path(__file__).parents[1]
SMALL, BIG = "efficientnet_b0_tuned", "dinov2_base"


@pytest.fixture(scope="module")
def photos() -> pd.DataFrame:
    splits = pd.read_csv(ROOT / "splits/splits.csv", keep_default_na=False)
    return splits[splits["use_for_scoring"]].reset_index(drop=True)


def made_up(photos: pd.DataFrame, share: float, seed: int = 0) -> pd.DataFrame:
    """A model that is right about this share of every class and takes the rest for the next one.

    Models with the same seed are right about the same photos first, so that the better one of two
    is right wherever the other is.
    """
    order = pd.Series(np.random.default_rng(seed).permutation(len(photos)))
    rank = order.groupby(photos["label"]).rank(method="first", pct=True).to_numpy()
    true = photos["label"].map(CODE_TO_INDEX).to_numpy()
    guess = np.where(rank <= share, true, (true + 1) % NUM_CLASSES)
    chances = np.full((len(photos), NUM_CLASSES), 0.05)
    chances[np.arange(len(photos)), guess] = 0.7
    repeats = []
    for repeat in range(2):
        table = photos[["path", "group_id", "label"]].assign(repeat=repeat)
        table["fold"] = photos[f"fold_r{repeat}"]
        table[list(PROBABILITY_COLUMNS)] = chances
        repeats.append(table)
    return pd.concat(repeats, ignore_index=True)


def test_the_current_model_stays_if_nothing_beats_it_clearly(photos):
    current = made_up(photos, 0.60)
    assert pick({CURRENT: current}, 200) == CURRENT
    assert pick({CURRENT: current, SMALL: made_up(photos, 0.50)}, 200) == CURRENT
    # Three points better, but on other photos: that can be luck.
    lucky = made_up(photos, 0.63, seed=1)
    assert score_draws(lucky, 1)["macro_f1"][0] > score_draws(current, 1)["macro_f1"][0]
    assert pick({CURRENT: current, SMALL: lucky}, 200) == CURRENT


def test_the_best_of_the_better_models_wins(photos):
    runs = {CURRENT: made_up(photos, 0.60), SMALL: made_up(photos, 0.70)}
    assert pick(runs, 200) == SMALL
    assert pick({**runs, BIG: made_up(photos, 0.80)}, 200) == BIG
    assert SIZES[SMALL] < SIZES[BIG]


def test_the_smaller_model_wins_if_they_are_within_two_points(photos):
    runs = {CURRENT: made_up(photos, 0.60), BIG: made_up(photos, 0.80)}
    big = score_draws(runs[BIG], 1)["macro_f1"][0]
    for share, winner in ((0.79, SMALL), (0.75, BIG)):
        runs[SMALL] = made_up(photos, share)
        behind = big - score_draws(runs[SMALL], 1)["macro_f1"][0]
        assert (0 < behind <= 0.02) == (winner == SMALL)
        assert pick(runs, 200) == winner


def test_a_fold_never_helps_to_pick_its_own_model(photos, monkeypatch):
    runs = {CURRENT: made_up(photos, 0.60), SMALL: made_up(photos, 0.70)}
    used = []

    def spy(rest, n_draws):
        used.append({name: set(run["path"]) for name, run in rest.items()})
        return SMALL if len(used) % 2 else CURRENT

    monkeypatch.setattr(compare, "pick", spy)
    table, picked = pick_for_every_fold(runs)
    assert picked == {SMALL: 5, CURRENT: 5}
    folds = [set(part["path"]) for _, part in runs[CURRENT].groupby(["repeat", "fold"])]
    for paths, fold in zip(used, folds, strict=True):
        assert paths == {name: set(photos["path"]) - fold for name in runs}
    # Every photo is scored once per repeat, by the model that was picked for its fold.
    assert table.groupby("repeat")["path"].nunique().tolist() == [len(photos)] * 2
    first = table[(table["repeat"] == 0) & (table["fold"] == 0)]
    expected = runs[SMALL][(runs[SMALL]["repeat"] == 0) & (runs[SMALL]["fold"] == 0)]
    pd.testing.assert_frame_equal(first, expected)


def test_the_average_is_taken_photo_by_photo(photos):
    first, second = made_up(photos, 0.6), made_up(photos, 0.8, seed=1)
    mixed = average(first, second.sample(frac=1, random_state=0))
    joined = mixed.merge(first, on=["repeat", "path"], suffixes=("", "_1"))
    joined = joined.merge(second, on=["repeat", "path"], suffixes=("", "_2"))
    assert len(joined) == len(first)
    for name in PROBABILITY_COLUMNS:
        expected = (joined[f"{name}_1"] + joined[f"{name}_2"]) / 2
        np.testing.assert_allclose(joined[name], expected)
    with pytest.raises(ValueError, match="same photos"):
        average(first, second.iloc[1:])
    with pytest.raises(ValueError, match="same folds"):
        average(first, second.assign(fold=(second["fold"] + 1) % 5))


def test_the_table_shows_the_difference_on_the_same_photos(photos):
    runs = {CURRENT: made_up(photos, 0.60), SMALL: made_up(photos, 0.70)}
    table = gain_table(runs, 200)
    assert len(table) == 3
    assert table[2].startswith(f"| {MODELS[SMALL]} | 4 | +")
    assert table[2].endswith("| yes |")
    gain = score_draws(runs[SMALL], 1)["macro_f1"][0] - score_draws(runs[CURRENT], 1)["macro_f1"][0]
    assert f"{100 * gain:+.1f} points" in table[2]


def test_every_model_has_a_size_and_a_title():
    assert set(SIZES) == set(MODELS) - set(RANDOM_LABELS)
