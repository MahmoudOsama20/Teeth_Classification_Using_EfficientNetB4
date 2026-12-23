"""Checks on the real configuration and the real folds: who is trained on and who is scored."""

from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

from oralcls.config import load_config
from oralcls.constants import CLASS_NAMES
from oralcls.jobs import (
    Job,
    all_photos,
    job_files,
    list_jobs,
    sampling_weights,
    shuffle_labels,
)

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="module")
def config() -> dict:
    return load_config(ROOT / "configs/train/baseline.yaml")


@pytest.fixture(scope="module")
def splits(config) -> pd.DataFrame:
    return pd.read_csv(ROOT / config["data"]["splits_csv"], keep_default_na=False)


def new_fold_runs(config: dict) -> list[str]:
    return [name for name, run in config["runs"].items() if run["files"] != "old_folders"]


@pytest.mark.parametrize("name", ["baseline", "models", "evaluation"])
def test_every_photo_is_scored_once_per_repeat_by_a_model_that_never_saw_the_person(name, splits):
    config = load_config(ROOT / f"configs/train/{name}.yaml")
    photos = sorted(splits[splits["use_for_scoring"]]["path"])
    for run in new_fold_runs(config):
        scored = {}
        for job in list_jobs(config, [run]):
            train, test = job_files(job, config, splits)
            assert not set(train["group_id"]) & set(test["group_id"])
            assert set(train["label"]) == set(CLASS_NAMES)
            scored.setdefault(job.repeat, []).extend(test["path"])
        assert len(scored) == config["runs"][run]["repeats"]
        assert all(sorted(paths) == photos for paths in scored.values())


def test_training_does_not_start_if_a_person_is_on_both_sides(config, splits):
    moved = splits.copy()
    first = moved.index[moved["source_id"] == "a_100"][0]
    moved.loc[first, "fold_r0"] = (moved.loc[first, "fold_r0"] + 1) % 5
    with pytest.raises(ValueError, match="both training and scoring"):
        for fold in range(5):
            job_files(Job("leak_removed", 0, fold), config, moved)


def test_old_split_repeats_the_v1_mistake(config, splits):
    train, test = job_files(Job("old_split", 0, 0), config, splits)
    assert (len(train), len(test)) == (3087, 1028)
    assert set(test["photo_id"]) <= set(train["photo_id"])
    assert (test["label"] == test["path"].str.split("/").str[1]).all()


def test_training_files_are_what_the_config_says(config, splits):
    real, _ = job_files(Job("new_recipe", 0, 0), config, splits)
    copies, _ = job_files(Job("leak_removed", 0, 0), config, splits)
    assert real["is_original"].all()
    assert set(real["path"]) < set(copies["path"])
    dropped = splits[splits["drop_reason"] != ""]["path"]
    assert len(dropped)
    assert not set(dropped) & set(copies["path"])


def test_balanced_drawing_treats_classes_and_photos_equally(config, splits):
    train, _ = job_files(Job("new_recipe", 0, 0), config, splits)
    drawn = train.assign(weight=sampling_weights(train))
    assert drawn["photo_id"].duplicated().any()  # some photos have several versions
    per_class = drawn.groupby("label")["weight"].sum()
    assert per_class.to_list() == pytest.approx([1 / len(CLASS_NAMES)] * len(CLASS_NAMES))
    per_photo = drawn.groupby(["label", "photo_id"])["weight"].sum()
    assert (per_photo.groupby("label").max() / per_photo.groupby("label").min()).max() < 1.0001


def test_shuffled_labels_stay_together_per_person(splits):
    files = splits[splits["drop_reason"] == ""]
    shuffled = files.assign(label=shuffle_labels(files, seed=42))
    assert (shuffled.groupby("group_id")["label"].nunique() == 1).all()
    people = [f.drop_duplicates("group_id")["label"] for f in (files, shuffled)]
    assert Counter(people[0]) == Counter(people[1])
    assert (people[0] == people[1]).mean() < 0.3


def test_a_training_that_is_cut_off_leaves_complete_repeats(config):
    jobs = list_jobs(config)
    assert [job.repeat for job in jobs] == sorted(job.repeat for job in jobs)
    assert len(jobs) == len(set(jobs)) == 3 + 5 + 25 + 5
    assert list_jobs(config, ["leak_removed"]) == [Job("leak_removed", 0, f) for f in range(5)]


def test_unknown_runs_and_options_are_refused(config, splits):
    with pytest.raises(ValueError, match="not in the config"):
        list_jobs(config, ["new_recipy"])
    typo = {**config, "runs": {"new_recipe": {"files": "original", "repeats": 1}}}
    with pytest.raises(ValueError, match="Unknown value for files"):
        job_files(Job("new_recipe", 0, 0), typo, splits)


def test_the_evaluation_trains_the_picked_recipe_without_changing_it():
    models = load_config(ROOT / "configs/train/models.yaml")
    evaluation = load_config(ROOT / "configs/train/evaluation.yaml")
    picked = load_config(ROOT / "configs/app.yaml")["app"]["picked"]
    assert evaluation["picked"] == picked == "dinov2_small_tuned"
    assert evaluation["runs"][picked] == {**models["runs"][picked], "changes": True}
    same = ("seed", "data", "train")
    assert {k: evaluation[k] for k in same} == {k: models[k] for k in same}
    jobs = list_jobs(evaluation)
    assert len(jobs) == 25
    assert {job.run for job in jobs} == {picked}
    assert len(list_jobs(models)) > 25  # without a picked run, all runs are trained


def test_the_app_model_learns_from_every_real_photo(splits):
    files = all_photos(splits)
    assert len(files) == 520
    assert files["is_original"].all()
    assert (files["drop_reason"] == "").all()
    scored = splits[splits["use_for_scoring"]]
    assert set(scored["photo_id"]) == set(files["photo_id"])
