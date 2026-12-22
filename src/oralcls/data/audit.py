"""Measure how far simple shortcuts get, so a real model has a bar to beat.

    python -m oralcls.data.audit --data-root local_assets/Teeth_Dataset

Every check uses the folds in `splits.csv` and scores each photo once per repeat:

1. Mouth cancer or oral cancer, from the body location alone (`splits/photo_tags.csv`).
2. All seven classes from a blurred 16x16 thumbnail, which keeps only colour and rough framing.
3. The same thumbnails on the original Training and Testing folders. There, copying the label of the
   most similar training image is enough, because the same photos are in both folders.

Needs scikit-learn (the `data` extra).
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from oralcls.config import load_config
from oralcls.constants import CLASS_NAMES
from oralcls.data.dedup import read_rgb


def fold_columns(splits: pd.DataFrame) -> list[str]:
    return [c for c in splits.columns if c.startswith("fold_r")]


def linear_model():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    # Strong regularisation: hundreds of features, a few hundred photos.
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.01, max_iter=2000, class_weight="balanced"),
    )


class MostSimilarImage:
    """Copies the label of the training image with the smallest pixel difference."""

    def fit(self, x: np.ndarray, y: np.ndarray) -> MostSimilarImage:
        self.x, self.y = x, np.asarray(y)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        distance = (x**2).sum(axis=1)[:, None] + (self.x**2).sum(axis=1) - 2 * x @ self.x.T
        return self.y[distance.argmin(axis=1)]


def balanced_accuracy(true: Sequence[str], predicted: Sequence[str]) -> float:
    """Mean recall over the classes that occur, so big classes don't dominate."""
    true, predicted = np.asarray(true), np.asarray(predicted)
    return float(np.mean([(predicted[true == c] == c).mean() for c in np.unique(true)]))


def cross_validate(
    features: np.ndarray,
    labels: np.ndarray,
    folds: np.ndarray,
    make_model: Callable = linear_model,
) -> list[float]:
    """Balanced accuracy per repeat; `folds` has one column per repeat."""
    results = []
    for r in range(folds.shape[1]):
        predicted = np.empty(len(labels), dtype=object)
        for fold in np.unique(folds[:, r]):
            test = folds[:, r] == fold
            model = make_model().fit(features[~test], labels[~test])
            predicted[test] = model.predict(features[test])
        results.append(balanced_accuracy(labels, predicted))
    return results


def thumbnails(root: Path, paths: Sequence[str], size: int = 16, workers: int = 8) -> np.ndarray:
    """Flattened RGB thumbnails in 0-1, shape (n, size * size * 3)."""

    def shrink(path: str) -> np.ndarray:
        small = cv2.resize(read_rgb(root / path), (size, size), interpolation=cv2.INTER_AREA)
        return small.reshape(-1).astype(np.float32) / 255

    with ThreadPoolExecutor(workers) as pool:
        return np.stack(list(pool.map(shrink, paths)))


def location_check(splits: pd.DataFrame, tags: pd.DataFrame) -> dict[str, float]:
    """How well the body location alone separates mouth cancer (MC) from oral cancer (OC)."""
    photos = splits[splits["use_for_scoring"] & splits["label"].isin(["MC", "OC"])]
    photos = photos.merge(tags[["photo_id", "location"]], on="photo_id", how="left")
    if (photos["location"].fillna("") == "").any():
        raise ValueError("Some MC or OC photos have no location tag")
    one_hot = pd.get_dummies(photos["location"]).to_numpy(dtype=float)
    folds = photos[fold_columns(splits)].to_numpy()
    tongue = photos["location"].isin(["tongue", "floor_of_mouth"])
    rule = np.where(tongue, "OC", "MC")
    return {
        "logistic regression, balanced accuracy": float(
            np.mean(cross_validate(one_hot, photos["label"].to_numpy(), folds))
        ),
        "rule 'tongue or floor of mouth means OC', accuracy": float(
            (rule == photos["label"].to_numpy()).mean()
        ),
    }


def thumbnail_check(splits: pd.DataFrame, root: Path, seed: int) -> dict[str, float]:
    """Seven classes from 16x16 thumbnails: grouped folds, shuffled labels, original folders."""
    photos = splits[splits["use_for_scoring"]].reset_index(drop=True)
    labels, folds = photos["label"].to_numpy(), photos[fold_columns(splits)].to_numpy()
    features = thumbnails(root, photos["path"])
    # Shuffle whole groups, so matching photos keep the same (random) label.
    groups = photos.drop_duplicates("group_id").set_index("group_id")["label"]
    shuffled = pd.Series(
        np.random.RandomState(seed).permutation(groups.to_numpy()), index=groups.index
    )
    cancer = np.isin(labels, ["MC", "OC"])

    files = splits[["path"]].copy()
    files[["folder", "original_label"]] = files["path"].str.split("/", expand=True)[[0, 1]]
    train, test = files[files["folder"] == "Training"], files[files["folder"] == "Testing"]
    x_train, x_test = thumbnails(root, train["path"]), thumbnails(root, test["path"])

    def original_folders(make_model: Callable) -> float:
        model = make_model().fit(x_train, train["original_label"].to_numpy())
        return balanced_accuracy(test["original_label"], model.predict(x_test))

    def new_folds(x: np.ndarray, y: np.ndarray, f: np.ndarray, make_model=linear_model) -> float:
        return float(np.mean(cross_validate(x, y, f, make_model)))

    brightness = features.reshape(len(features), -1, 3).mean(axis=2)
    random_labels = photos["group_id"].map(shuffled).to_numpy()
    return {
        "new folds, linear model": new_folds(features, labels, folds),
        "new folds, linear model on brightness only": new_folds(brightness, labels, folds),
        "new folds, linear model on shuffled labels": new_folds(features, random_labels, folds),
        "new folds, linear model, MC or OC only (chance 0.5)": new_folds(
            features[cancer], labels[cancer], folds[cancer]
        ),
        "new folds, most similar image": new_folds(features, labels, folds, MostSimilarImage),
        "original folders, linear model": original_folders(linear_model),
        "original folders, most similar image": original_folders(MostSimilarImage),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score simple shortcuts on the new folds.")
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--data-root", default=None, help="overrides data.root in the config")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    data = config["data"]
    splits = pd.read_csv(data["splits_csv"], keep_default_na=False)
    tags = pd.read_csv(data["photo_tags_csv"], keep_default_na=False)

    print("MC or OC from the body location (chance 0.5):")
    for name, value in location_check(splits, tags).items():
        print(f"  {name}: {value:.3f}")
    print(f"\n{len(CLASS_NAMES)} classes from 16x16 thumbnails, balanced accuracy (chance 0.143):")
    root = Path(args.data_root or data["root"])
    for name, value in thumbnail_check(splits, root, config["seed"]).items():
        print(f"  {name}: {value:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
