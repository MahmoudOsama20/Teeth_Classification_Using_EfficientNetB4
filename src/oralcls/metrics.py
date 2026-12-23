"""Scores for saved predictions, with a 95% range. Only NumPy and pandas.

The range comes from drawing people with replacement, many times, and scoring every draw. People are
drawn, not photos, because two photos of one person are not two independent tests. All repeats
of a run hold the same photos, so a draw takes the same people from each and averages the scores.

- `macro_f1`: the mean F1 of the classes. The main score.
- `balanced_accuracy`: the mean recall of the classes. Guessing gives 1/7.
- `accuracy`: the share of right photos, to compare with the v1 numbers.
- `macro_f1_merged`: macro-F1 with mouth cancer and oral cancer as one class.
- `cancer_recall`: the share of cancer photos caught at the threshold where 10% of the other photos
  raise a false alarm. The threshold is read off the same photos, so it describes the model and is
  not a setting that has been tested.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from oralcls.constants import CLASS_NAMES, CODE_TO_INDEX, MALIGNANT_INDICES, NUM_CLASSES

PROBABILITY_COLUMNS = tuple(f"p_{name}" for name in CLASS_NAMES)
FALSE_ALARMS = 0.10


# --- one score per row of weights -------------------------------------------------------------
# `weights` has one row per draw and one column per photo: how often the photo counts.


def confusion(
    true: np.ndarray, predicted: np.ndarray, weights: np.ndarray, n_classes: int = NUM_CLASSES
) -> np.ndarray:
    """Confusion matrices, shape (draws, true class, predicted class)."""
    cells = np.zeros((len(true), n_classes * n_classes))
    cells[np.arange(len(true)), true * n_classes + predicted] = 1
    return (weights @ cells).reshape(-1, n_classes, n_classes)


def macro_f1(matrices: np.ndarray) -> np.ndarray:
    """Mean F1 over the classes that occur as a label or as a prediction."""
    right = np.diagonal(matrices, axis1=1, axis2=2)
    seen = matrices.sum(axis=1) + matrices.sum(axis=2)
    f1 = np.divide(2 * right, seen, out=np.full(right.shape, np.nan), where=seen > 0)
    return np.nanmean(f1, axis=1)


def balanced_accuracy(matrices: np.ndarray) -> np.ndarray:
    """Mean recall over the classes that occur as a label."""
    right, total = np.diagonal(matrices, axis1=1, axis2=2), matrices.sum(axis=2)
    recall = np.divide(right, total, out=np.full(right.shape, np.nan), where=total > 0)
    return np.nanmean(recall, axis=1)


def recall_at_false_alarms(
    score: np.ndarray, positive: np.ndarray, weights: np.ndarray, rate: float = FALSE_ALARMS
) -> np.ndarray:
    """Share of positives above the lowest threshold that keeps false alarms within `rate`."""
    order = np.argsort(-score[~positive], kind="stable")
    negatives, count = score[~positive][order], weights[:, ~positive][:, order]
    alarms = np.cumsum(count, axis=1)
    # The first negative that would be one false alarm too many. Only higher scores are caught.
    limit = np.argmax(alarms > rate * alarms[:, -1:] + 1e-9, axis=1)
    caught = score[positive][None, :] > negatives[limit][:, None]
    return (weights[:, positive] * caught).sum(axis=1) / weights[:, positive].sum(axis=1)


def auc(score: np.ndarray, positive: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Chance that a positive gets a higher score than a negative. A tie counts as half."""
    _, place = np.unique(score, return_inverse=True)
    at = np.zeros((len(score), place.max() + 1))
    at[np.arange(len(score)), place] = 1
    positives, negatives = (weights * positive) @ at, (weights * ~positive) @ at
    below = np.cumsum(negatives, axis=1) - negatives / 2
    pairs = positives.sum(axis=1) * negatives.sum(axis=1)
    return (positives * below).sum(axis=1) / pairs


def share(hit: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Share of the photos where `hit` is true."""
    return weights @ hit / weights.sum(axis=1)


# --- a whole run ------------------------------------------------------------------------------


def draw_people(groups: np.ndarray, n_draws: int, seed: int) -> np.ndarray:
    """How often every photo counts in each draw. The first row is the data as it is."""
    names, position = np.unique(groups, return_inverse=True)
    chance = np.full(len(names), 1 / len(names))
    counts = np.random.default_rng(seed).multinomial(len(names), chance, size=n_draws)
    return np.concatenate([np.ones((1, len(groups))), counts[:, position]])


def score_draws(run: pd.DataFrame, n_draws: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Every score (columns) for the data as it is (row 0) and for each draw of people.

    `run` holds one run: `repeat`, `path`, `group_id`, `label` and the class probabilities.
    """
    run = run.sort_values(["repeat", "path"])
    repeats = [part for _, part in run.groupby("repeat")]
    if any(part["path"].tolist() != repeats[0]["path"].tolist() for part in repeats):
        raise ValueError("Every repeat has to score the same photos once")
    weights = draw_people(repeats[0]["group_id"].to_numpy(), n_draws, seed)
    results = []
    for part in repeats:
        true = part["label"].map(CODE_TO_INDEX).to_numpy()
        chances = part[list(PROBABILITY_COLUMNS)].to_numpy()
        matrices = confusion(true, chances.argmax(axis=1), weights)
        # One cancer class: add up its probabilities, so that they compete as one.
        keep, extra = MALIGNANT_INDICES[0], list(MALIGNANT_INDICES[1:])
        merged = chances.copy()
        merged[:, keep] += merged[:, extra].sum(axis=1)
        merged[:, extra] = -1
        cancer = np.isin(true, MALIGNANT_INDICES)
        merged_true = np.where(cancer, keep, true)
        results.append(
            {
                "macro_f1": macro_f1(matrices),
                "balanced_accuracy": balanced_accuracy(matrices),
                "accuracy": np.trace(matrices, axis1=1, axis2=2) / weights.sum(axis=1),
                "macro_f1_merged": macro_f1(confusion(merged_true, merged.argmax(axis=1), weights)),
                "cancer_recall": recall_at_false_alarms(merged[:, keep], cancer, weights),
            }
        )
    return pd.DataFrame({name: np.mean([r[name] for r in results], axis=0) for name in results[0]})


def with_range(draws: pd.DataFrame) -> pd.DataFrame:
    """One row per score: its value and the 95% range over the draws."""
    low, high = draws.iloc[1:].quantile(0.025), draws.iloc[1:].quantile(0.975)
    return pd.DataFrame({"value": draws.iloc[0], "low": low, "high": high})
