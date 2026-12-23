import numpy as np
import pandas as pd
import pytest

from oralcls.constants import CLASS_NAMES, CODE_TO_INDEX, NUM_CLASSES
from oralcls.metrics import (
    PROBABILITY_COLUMNS,
    auc,
    balanced_accuracy,
    confusion,
    draw_people,
    macro_f1,
    recall_at_false_alarms,
    score_draws,
    share,
    with_range,
)


def predictions(labels: list[str], predicted: list[str], repeat: int = 0) -> pd.DataFrame:
    """One run in which every photo shows another person and gets 0.7 for its predicted class."""
    table = pd.DataFrame({"repeat": repeat, "path": [f"{i:04d}" for i in range(len(labels))]})
    table["group_id"], table["label"] = table["path"], labels
    chances = np.full((len(labels), NUM_CLASSES), 0.05)
    chances[np.arange(len(labels)), [CODE_TO_INDEX[p] for p in predicted]] = 0.7
    table[list(PROBABILITY_COLUMNS)] = chances
    return table


def test_scores_of_a_case_worked_out_by_hand():
    # Class 0: 3 of 4 right. Class 1: 1 of 2 right. One photo of each class goes to the other.
    true, predicted = np.array([0, 0, 0, 0, 1, 1]), np.array([0, 0, 0, 1, 1, 0])
    matrices = confusion(true, predicted, np.ones((1, 6)))
    assert matrices[0, :2, :2].tolist() == [[3, 1], [1, 1]]
    assert balanced_accuracy(matrices)[0] == pytest.approx((3 / 4 + 1 / 2) / 2)
    assert macro_f1(matrices)[0] == pytest.approx((6 / 8 + 2 / 4) / 2)


def test_weights_act_like_repeated_photos():
    rng = np.random.default_rng(0)
    true, predicted = rng.integers(0, NUM_CLASSES, (2, 60))
    counts = rng.integers(0, 4, 60)
    weighted = confusion(true, predicted, counts[None, :])
    repeated = confusion(
        np.repeat(true, counts), np.repeat(predicted, counts), np.ones((1, counts.sum()))
    )
    np.testing.assert_allclose(weighted, repeated)


def test_scores_agree_with_scikit_learn():
    sklearn = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(1)
    true = rng.integers(0, NUM_CLASSES, 300)
    predicted = np.where(rng.random(300) < 0.5, true, rng.integers(0, NUM_CLASSES, 300))
    matrices = confusion(true, predicted, np.ones((1, 300)))
    assert macro_f1(matrices)[0] == pytest.approx(
        sklearn.f1_score(true, predicted, average="macro")
    )
    assert balanced_accuracy(matrices)[0] == pytest.approx(
        sklearn.balanced_accuracy_score(true, predicted)
    )
    score, positive = rng.normal(size=300) + (true == 3), true == 3
    alarms, recall, _ = sklearn.roc_curve(positive, score, drop_intermediate=False)
    assert recall_at_false_alarms(score, positive, np.ones((1, 300)))[0] == pytest.approx(
        recall[alarms <= 0.10].max()
    )


def test_cancer_recall_allows_one_false_alarm_in_ten():
    positive = np.array([True] * 4 + [False] * 10)
    # One other photo scores 0.9, the next one 0.5. Cancer photos have to beat the 0.5.
    score = np.array([0.95, 0.8, 0.5, 0.1] + [0.9, 0.5] + [0.2] * 8)
    assert recall_at_false_alarms(score, positive, np.ones((1, 14)))[0] == 0.5
    # If every photo gets the same score, nothing can be told apart.
    assert recall_at_false_alarms(np.ones(14), positive, np.ones((1, 14)))[0] == 0


def test_mixing_up_the_two_cancer_classes_only_hurts_the_seven_class_score():
    labels = [name for name in CLASS_NAMES for _ in range(10)]
    swap = {"MC": "OC", "OC": "MC"}
    run = predictions(labels, [swap.get(name, name) for name in labels])
    scores = score_draws(run, n_draws=10).iloc[0]
    assert scores["macro_f1"] == pytest.approx(5 / 7)
    assert scores["accuracy"] == pytest.approx(5 / 7)
    assert scores["macro_f1_merged"] == 1.0
    assert scores["cancer_recall"] == 1.0


def test_scores_are_averaged_over_the_repeats():
    labels = [name for name in CLASS_NAMES for _ in range(10)]
    wrong = labels[10:] + labels[:10]
    run = pd.concat([predictions(labels, labels), predictions(labels, wrong, repeat=1)])
    assert score_draws(run, n_draws=10).iloc[0]["accuracy"] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="same photos"):
        score_draws(run.iloc[:-1], n_draws=10)


def test_people_are_drawn_whole_and_make_the_range_wider():
    weights = draw_people(np.array(["a", "a", "b", "c"]), n_draws=50, seed=0)
    assert (weights[0] == 1).all()
    assert (weights[:, 0] == weights[:, 1]).all()
    assert (weights[1:, 1:].sum(axis=1) == 3).all()

    rng = np.random.default_rng(2)
    labels = rng.choice(CLASS_NAMES, 200).tolist()
    guesses = [name if rng.random() < 0.5 else CLASS_NAMES[0] for name in labels]
    alone = predictions(labels, guesses)
    # The same photos four times under one person: no new information, so no smaller range.
    copies = [alone.assign(path=alone["path"] + f"_{i}") for i in range(4)]
    grouped = with_range(score_draws(pd.concat(copies))).loc["accuracy"]
    single = with_range(score_draws(alone)).loc["accuracy"]
    assert single["low"] < single["value"] < single["high"]
    assert grouped["value"] == pytest.approx(single["value"])
    assert grouped["high"] - grouped["low"] == pytest.approx(single["high"] - single["low"])


def test_auc_is_the_share_of_pairs_in_the_right_order():
    positive = np.array([True, True, False, False])
    # Of the four pairs, two are in the right order, one is a tie and one is wrong.
    score = np.array([0.9, 0.5, 0.5, 0.7])
    assert auc(score, positive, np.ones((1, 4)))[0] == pytest.approx((2 + 0.5) / 4)
    assert auc(-score, positive, np.ones((1, 4)))[0] == pytest.approx(1 - 2.5 / 4)


def test_auc_agrees_with_scikit_learn_for_every_draw():
    sklearn = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(3)
    positive = rng.random(200) < 0.3
    score = (rng.normal(size=200) + positive).round(1)  # rounded, so that there are ties
    weights = rng.integers(0, 4, (5, 200)).astype(float)
    expected = [sklearn.roc_auc_score(positive, score, sample_weight=w) for w in weights]
    np.testing.assert_allclose(auc(score, positive, weights), expected)


def test_share_counts_a_photo_as_often_as_it_was_drawn():
    hit = np.array([True, False, True])
    assert share(hit, np.array([[1, 1, 1], [3, 1, 0], [0, 2, 0]])).tolist() == [2 / 3, 3 / 4, 0]
