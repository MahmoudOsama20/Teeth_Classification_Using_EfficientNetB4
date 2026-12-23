"""Score the features of a pretrained network with a simple classifier. Works on a CPU.

    python -m oralcls.probe --data-root local_assets/Teeth_Dataset

The network, such as DINOv2, learned to describe images from millions of other photos, and nothing
of it is trained here. A logistic regression learns the classes from its numbers for every photo.
How strongly that model is held back is chosen with the other four folds of the same repeat, so the
scored photos play no part in it.

Writes the predictions of two runs: the name in the `probe` section of the config, such as `dinov2`,
and the same name with `_shuffled`, which has random labels and has to score like guessing. Needs
timm (the `train` extra).
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from oralcls.config import load_config
from oralcls.constants import CODE_TO_INDEX, NUM_CLASSES
from oralcls.data.audit import cross_validate, fold_columns, linear_model
from oralcls.data.dedup import read_rgb
from oralcls.data.index import check_files
from oralcls.jobs import check_separate, shuffle_labels
from oralcls.metrics import PROBABILITY_COLUMNS


def photo_features(
    images: Sequence[np.ndarray],
    network: str,
    size: int,
    batch_size: int = 16,
    device: str = "cpu",
) -> np.ndarray:
    """The numbers of every photo, averaged with those of its mirror image."""
    import torch

    from oralcls.data.transforms import eval_transform
    from oralcls.models.pretrained import describe_photos, load_body

    body = load_body(network, size).eval().to(device)
    prepare = eval_transform(size)
    batches = []
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            batch = [prepare(image=im)["image"] for im in images[start : start + batch_size]]
            x = torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).to(device)
            both = describe_photos(body, torch.cat([x, x.flip(3)]))
            batches.append(both.reshape(2, len(x), -1).mean(dim=0).cpu().numpy())
    return np.concatenate(batches)


def nested_probabilities(
    x: np.ndarray, y: np.ndarray, folds: np.ndarray, grid: Sequence[float]
) -> tuple[np.ndarray, list[float]]:
    """Class probabilities of every photo, and the C that was chosen for each fold.

    The photos of a fold get their probabilities from a model that never saw them, and C is chosen
    without them as well.
    """
    chances, chosen = np.empty((len(y), NUM_CLASSES)), []
    for fold in np.unique(folds):
        rest = folds != fold
        inner = {
            C: cross_validate(x[rest], y[rest], folds[rest][:, None], partial(linear_model, C))[0]
            for C in grid
        }
        chosen.append(max(inner, key=inner.get))
        model = linear_model(chosen[-1]).fit(x[rest], y[rest])
        chances[~rest] = model.predict_proba(x[~rest])
    return chances, chosen


def probe(
    name: str, photos: pd.DataFrame, features: np.ndarray, grid: Sequence[float]
) -> tuple[pd.DataFrame, Counter]:
    """Predictions for every photo in every repeat, and how often each C was chosen."""
    tables, chosen = [], Counter()
    y = photos["label"].map(CODE_TO_INDEX).to_numpy()
    for repeat, column in enumerate(fold_columns(photos)):
        folds = photos[column].to_numpy()
        for fold in np.unique(folds):
            check_separate(photos[folds != fold], photos[folds == fold])
        chances, best = nested_probabilities(features, y, folds, grid)
        chosen.update(best)
        table = photos[["path", "label"]].assign(run=name, repeat=repeat, fold=folds)
        table[list(PROBABILITY_COLUMNS)] = chances
        tables.append(table)
    columns = ["run", "repeat", "fold", "path", "label", *PROBABILITY_COLUMNS]
    return pd.concat(tables)[columns], chosen


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score pretrained features on the new folds.")
    parser.add_argument("--config", default="configs/train/baseline.yaml")
    parser.add_argument("--data-root", default=None, help="overrides data.root in the config")
    parser.add_argument("--out", default=None, help="default: reports/predictions/<name>.csv")
    parser.add_argument("--device", default="cpu", help="for the network, e.g. cuda")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    data, options = config["data"], config["probe"]
    splits = pd.read_csv(data["splits_csv"], keep_default_na=False)
    photos = splits[splits["use_for_scoring"]].reset_index(drop=True)
    root = Path(args.data_root or data["root"])
    check_files(root, photos)
    images = [read_rgb(root / path) for path in photos["path"]]
    name = options["name"]
    features = photo_features(images, options["network"], options["image_size"], device=args.device)
    print(f"{name}: {features.shape[1]} features of {len(photos)} photos", flush=True)

    random = photos.assign(label=shuffle_labels(photos, config["seed"]))
    tables = []
    for run, labelled in ((name, photos), (f"{name}_shuffled", random)):
        table, chosen = probe(run, labelled, features, options["C"])
        tables.append(table)
        print(f"{run}: C chosen {dict(sorted(chosen.items()))}", flush=True)
    out = Path(args.out or f"reports/predictions/{name}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(tables).to_csv(out, index=False, float_format="%.5f", lineterminator="\n")
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
