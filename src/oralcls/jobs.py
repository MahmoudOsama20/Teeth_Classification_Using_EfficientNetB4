"""Decide what every model learns from and what it is scored on. Works without torch.

The `runs` section of a config describes the runs. The options of a run:

- `files`: `originals` are the real photos, `with_copies` adds the pre-made augmented copies, and
  `old_folders` uses the original Training and Testing folders, which show the same photos.
- `repeats`: how many of the 5 repeats of the folds to train. For `old_folders` it is the number of
  models, each with another seed.
- `augment`: `live` or `v1`, both in `oralcls.data.transforms`.
- `network`: a pretrained timm network to train further. Without it, the small CNN is trained.
- `balanced`: draw every class equally often, and every photo of a class equally often.
- `shuffle_labels`: give people random labels. Such a run must score like guessing.
- `changes`: also score the held-out photos as bad phone photos, see `oralcls.data.changes`.

A run can also set any option of the `train` section for itself, such as `images` or `lr`. If the
config names a `picked` run, only that one is trained by default.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Job:
    """One model to train."""

    run: str
    repeat: int
    fold: int  # always 0 for `old_folders`


def list_jobs(config: dict, runs: Sequence[str] | None = None) -> list[Job]:
    """Every model of the chosen runs, or else of the picked run, or else of all runs.

    They are ordered by repeat. So if a training is cut off, the repeats that it finished are
    complete for every run, and the runs can still be compared.
    """
    if not runs and "picked" in config:
        runs = [config["picked"]]
    if unknown := set(runs or []) - set(config["runs"]):
        raise ValueError(f"Runs that are not in the config: {sorted(unknown)}")
    jobs = []
    for name in runs or config["runs"]:
        run = config["runs"][name]
        folds = 1 if run["files"] == "old_folders" else config["data"]["n_folds"]
        jobs += [
            Job(name, repeat, fold) for repeat in range(run["repeats"]) for fold in range(folds)
        ]
    return sorted(jobs, key=lambda job: job.repeat)


def check_separate(train: pd.DataFrame, scored: pd.DataFrame) -> None:
    """Stop if a person is in both the training and the scored photos."""
    if both := sorted(set(train["group_id"]) & set(scored["group_id"])):
        raise ValueError(f"{len(both)} people are in both training and scoring, e.g. {both[:5]}")


def shuffle_labels(files: pd.DataFrame, seed: int) -> pd.Series:
    """Random labels. Whole groups are shuffled, so matching photos keep the same label."""
    groups = files.drop_duplicates("group_id").set_index("group_id")["label"]
    shuffled = np.random.RandomState(seed).permutation(groups.to_numpy())
    return files["group_id"].map(pd.Series(shuffled, index=groups.index))


def job_files(job: Job, config: dict, splits: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The files that a model trains on, and the files that it is scored on."""
    run = config["runs"][job.run]
    if run["files"] == "old_folders":
        # The v1 mistake, repeated on purpose: old labels, and no check for shared people.
        folders = splits["path"].str.split("/", expand=True)
        files = splits.assign(label=folders[1])
        return files[folders[0] == "Training"], files[folders[0] == "Testing"]
    if run["files"] not in ("originals", "with_copies"):
        raise ValueError(f"Unknown value for files: {run['files']}")

    files = splits[splits["drop_reason"] == ""]
    if run.get("shuffle_labels"):
        files = files.assign(label=shuffle_labels(files, config["seed"]))
    held_out = files[f"fold_r{job.repeat}"] == job.fold
    train, scored = files[~held_out], files[held_out & files["use_for_scoring"]]
    if run["files"] == "originals":
        train = train[train["is_original"]]
    check_separate(train, scored)
    return train, scored


def all_photos(splits: pd.DataFrame) -> pd.DataFrame:
    """Every real photo with a usable label. The app's model learns from all of them."""
    return splits[(splits["drop_reason"] == "") & splits["is_original"]]


def sampling_weights(files: pd.DataFrame) -> np.ndarray:
    """Chance to draw each file, so that classes count equally, and photos within a class too."""
    versions = files.groupby("photo_id")["path"].transform("count")
    photos = files.groupby("label")["photo_id"].transform("nunique")
    weights = 1 / (versions * photos)
    return (weights / weights.sum()).to_numpy()
