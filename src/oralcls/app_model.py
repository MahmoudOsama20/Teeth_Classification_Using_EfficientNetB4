"""Train the model for the app: the picked recipe on all photos that it may learn from.

    python -m oralcls.app_model                                             (the one in use)
    python -m oralcls.app_model --config configs/train/evaluation.yaml      (until Phase 5)

It writes `model.safetensors` and `model.json` to `outputs/<experiment>/app/`. No photo is left to
score this model on. How good the recipe is comes from the cross-validation, and `oralcls.outside`
tests this very model on photos from other sources.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from oralcls.config import load_config
from oralcls.constants import CODE_TO_INDEX, MALIGNANT_INDICES, NOT_CANCER
from oralcls.data.dataset import PhotoDataset, scoring_loader
from oralcls.data.index import check_files
from oralcls.data.transforms import eval_transform
from oralcls.jobs import Job, add_extra, all_photos, load_extra
from oralcls.models.pretrained import load_classifier, save_classifier
from oralcls.train import describe, predict, run_options, train_model

MUST_KNOW = 0.8  # share of its own training photos that a healthy training gets right


def fingerprint(files: pd.DataFrame, columns: tuple = ("path", "label", "file_hash")) -> str:
    """Changes if any photo or label of the training changes."""
    rows = files.sort_values(columns[0])[list(columns)].to_csv(index=False)
    return hashlib.sha256(rows.replace("\r\n", "\n").encode()).hexdigest()


def is_right(chances: np.ndarray, labels: pd.Series) -> np.ndarray:
    """Whether the first answer fits the label. `NOT_CANCER` fits every class without cancer."""
    best = chances.argmax(axis=1)
    harmless = ~np.isin(best, MALIGNANT_INDICES)
    return np.where(labels == NOT_CANCER, harmless, best == labels.map(CODE_TO_INDEX))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the picked recipe on all photos.")
    parser.add_argument("--config", default="configs/train/ulcers.yaml")
    parser.add_argument("--data-root", default=None, help="overrides data.root in the config")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("overrides", nargs="*", help="settings to change, e.g. train.images=1000")
    args = parser.parse_args(argv)

    config = load_config(args.config, args.overrides)
    config["data"]["root"] = args.data_root or config["data"]["root"]
    options = run_options(Job(config["picked"], 0, 0), config)
    splits = pd.read_csv(config["data"]["splits_csv"], keep_default_na=False)
    files = all_photos(splits)
    check_files(config["data"]["root"], files)
    learned = {"training_files": len(files), "training_fingerprint": fingerprint(files)}
    if options.get("extra"):
        extra = load_extra(config).dropna(subset="label")
        learned["extra_files"] = len(extra)
        learned["extra_fingerprint"] = fingerprint(extra, ("file", "label"))
        files = add_extra(files, extra)
    model, losses, _ = train_model(files, options, config, config["seed"], args.device)

    about = {
        "network": options["network"],
        "image_size": options["image_size"],
        "mirror": options.get("mirror", False),
        **learned,
        "last_loss": round(float(np.mean(losses[-len(losses) // 20 :])), 4),
        **describe(config, [args.device]),
    }
    out = Path(config["output_dir"]) / config["experiment"] / "app"
    save_classifier(model, out, about)

    # The saved file is what the app will use, so check that file and not the model in memory.
    saved, _ = load_classifier(out)
    prepare = eval_transform(options["image_size"], normalize=False)
    photos = PhotoDataset(config["data"]["root"], files, prepare)
    answers = [
        predict(
            m, scoring_loader(photos, batch_size=32), torch.device(args.device), about["mirror"]
        )
        for m in (model, saved.to(args.device))
    ]
    if not np.allclose(*answers, atol=1e-3):
        raise RuntimeError("The saved model gives other answers than the trained one")
    right = is_right(answers[1], files["label"]).mean()
    print(f"Learned from {len(files)} files and gets {right:.0%} of these right.")
    if right < MUST_KNOW:
        raise RuntimeError("That is too low, so something went wrong in the training")
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
