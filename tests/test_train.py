"""Trains on small made-up images. Skipped where torch is not installed."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

torch = pytest.importorskip("torch")
cv2 = pytest.importorskip("cv2")

from oralcls import app_model  # noqa: E402
from oralcls.constants import CLASS_NAMES  # noqa: E402
from oralcls.data.dataset import PhotoDataset, to_input, training_loader  # noqa: E402
from oralcls.data.index import file_hash  # noqa: E402
from oralcls.data.transforms import eval_transform, train_transform  # noqa: E402
from oralcls.jobs import Job, all_photos  # noqa: E402
from oralcls.metrics import PROBABILITY_COLUMNS  # noqa: E402
from oralcls.models.pretrained import load_classifier  # noqa: E402
from oralcls.models.small_cnn import SmallCNN  # noqa: E402
from oralcls.train import (  # noqa: E402
    Result,
    check_result,
    learning_rate,
    main,
    run_options,
    train_all,
    train_job,
)

COLORS = [(200, 30, 30), (30, 200, 30), (30, 30, 200), (200, 200, 30), (200, 30, 200)]
COLORS += [(30, 200, 200), (120, 120, 120)]


@pytest.fixture(scope="module")
def made_up(tmp_path_factory) -> Path:
    """Two folds of 8 photos per class. Every class has its own colour."""
    root = tmp_path_factory.mktemp("made_up")
    rng = np.random.default_rng(0)
    rows = []
    for name, color in zip(CLASS_NAMES, COLORS, strict=True):
        for i in range(8):
            path = f"{'Testing' if i < 2 else 'Training'}/{name}/{name}_{i}.png"
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            image = np.clip(rng.normal(color, 25, (32, 32, 3)), 0, 255).astype(np.uint8)
            cv2.imwrite(str(root / path), image[:, :, ::-1])
            row = {"path": path, "label": name, "photo_id": f"{name}_{i}", "fold_r0": i % 2}
            rows.append({**row, "file_hash": file_hash(root / path)})
    splits = pd.DataFrame(rows).assign(is_original=True, use_for_scoring=True, drop_reason="")
    splits["group_id"] = splits["photo_id"]
    splits.to_csv(root / "splits.csv", index=False)
    run = {"files": "originals", "augment": "live", "balanced": True, "repeats": 1}
    config = {
        "experiment": "made_up",
        "seed": 1,
        "output_dir": str(root / "outputs"),
        "data": {"root": str(root), "splits_csv": str(root / "splits.csv"), "n_folds": 2},
        "model": {"widths": [8, 16], "dropout": [0.1, 0.1]},
        "train": {
            "image_size": 32,
            "images": 1600,
            "batch_size": 16,
            "lr": 0.01,
            "weight_decay": 0.01,
            "warmup": 0.05,
            "workers": 0,
            "trial_images": 800,
        },
        "runs": {
            "new_folds": run,
            "random": {**run, "shuffle_labels": True},
            "old_folders": {"files": "old_folders", "augment": "v1", "repeats": 1},
            "further": {  # the recipe for pretrained networks, but from random weights
                **run,
                "network": "test_efficientnet.r160_in1k",
                "pretrained": False,
                "head_lr": 0.01,
                "first_layer": 0.5,
                "dropout": 0.1,
                "drop_path": 0.1,
                "label_smoothing": 0.1,
                "mirror": True,
            },
        },
    }
    (root / "config.yaml").write_text(yaml.safe_dump(config))
    return root


@pytest.fixture(scope="module")
def config(made_up) -> dict:
    return yaml.safe_load((made_up / "config.yaml").read_text())


@pytest.mark.parametrize("run", ["new_folds", "further"])
def test_one_command_trains_scores_and_saves_every_model(made_up, tmp_path, run):
    arguments = ["--config", str(made_up / "config.yaml"), "--run", run, f"output_dir={tmp_path}"]
    assert main(arguments) == 0
    out = tmp_path / "made_up"
    predictions = pd.read_csv(out / "predictions.csv")
    assert predictions["path"].is_unique
    assert len(predictions) == 8 * len(CLASS_NAMES)
    chances = predictions[list(PROBABILITY_COLUMNS)].to_numpy()
    np.testing.assert_allclose(chances.sum(axis=1), 1, atol=1e-3)
    right = np.array(CLASS_NAMES)[chances.argmax(axis=1)] == predictions["label"]
    assert right.mean() > 0.8
    loss = pd.read_csv(out / "loss.csv")
    assert len(loss) == 2 * 20
    assert loss["loss"].iloc[19] < loss["loss"].iloc[0]
    assert json.loads((out / "info.json").read_text())["devices"] == ["cpu"]


def test_held_out_photos_are_also_scored_when_they_look_worse(made_up, tmp_path, monkeypatch):
    changes = {"same_mild": lambda photo: photo, "grey_mild": lambda photo: photo * 0 + 128}
    monkeypatch.setattr("oralcls.train.CHANGES", changes)
    arguments = ["--config", str(made_up / "config.yaml"), "--run", "new_folds"]
    arguments += [f"output_dir={tmp_path}", "runs.new_folds.changes=true", "train.images=160"]
    assert main(arguments) == 0
    out = tmp_path / "made_up"
    before = pd.read_csv(out / "predictions.csv")
    same, grey = (pd.read_csv(out / "changed" / f"{kind}.csv") for kind in ("same", "grey"))
    assert (set(same["run"]), set(grey["run"])) == ({"same_mild"}, {"grey_mild"})
    where, numbers = ["repeat", "fold", "path", "label"], list(PROBABILITY_COLUMNS)
    for table in (same, grey):
        assert table[where].to_numpy().tolist() == before[where].to_numpy().tolist()
    np.testing.assert_allclose(same[numbers], before[numbers], atol=1e-4)
    assert before.groupby("fold")[numbers].std().to_numpy().max() > 0.01
    assert grey.groupby("fold")[numbers].std().to_numpy().max() < 1e-3  # they all look the same


def test_the_app_model_learns_from_all_photos_and_is_saved(made_up, tmp_path, capsys):
    arguments = ["--config", str(made_up / "config.yaml"), "--device", "cpu", "picked=further"]
    assert app_model.main([*arguments, f"output_dir={tmp_path}"]) == 0
    files = all_photos(pd.read_csv(made_up / "splits.csv", keep_default_na=False))
    assert f"Learned from {len(files)} files" in capsys.readouterr().out
    _, about = load_classifier(tmp_path / "made_up" / "app")
    assert about["training_files"] == len(files) == 8 * len(CLASS_NAMES)
    assert about["training_fingerprint"] == app_model.fingerprint(files.sample(frac=1))
    other = files.assign(label=files["label"].replace("OT", "OC"))
    assert about["training_fingerprint"] != app_model.fingerprint(other)
    # A model that learned nothing is not something to go on with.
    with pytest.raises(RuntimeError, match="too low"):
        app_model.main([*arguments, f"output_dir={tmp_path}", "train.images=16"])


def test_trial_checks_every_run_and_respects_the_time_limit(made_up, tmp_path, capsys):
    arguments = ["--config", str(made_up / "config.yaml"), "--trial", f"output_dir={tmp_path}"]
    assert main(arguments) == 0
    printed = capsys.readouterr().out
    assert all(f"{run}: OK" in printed for run in ("new_folds", "random", "old_folders", "further"))
    assert not list(tmp_path.iterdir())  # a trial leaves no results behind
    assert main([*arguments, "--run", "new_folds", "--max-hours", "0"]) == 1


def test_trial_stops_when_training_goes_wrong(config):
    job, broken = Job("new_folds", 0, 0), {**config, "train": {**config["train"], "lr": 1e12}}
    with pytest.raises(RuntimeError, match="not numbers|did not go down"):
        check_result(train_job(job, broken, "cpu"), must_learn=True)
    predictions = pd.DataFrame(np.full((1, 7), 1 / 7), columns=list(PROBABILITY_COLUMNS))
    flat = Result(job, predictions, [2.0] * 50, 1.0, 1.0)
    check_result(flat, must_learn=False)
    with pytest.raises(RuntimeError, match="did not go down"):
        check_result(flat, must_learn=True)


def test_a_run_can_change_the_settings_of_the_training(config):
    job = Job("further", 0, 0)
    options = run_options(job, config)
    assert options["images"] == config["train"]["images"]
    config = {**config, "runs": {"further": {**config["runs"]["further"], "images": 32}}}
    assert run_options(job, config)["images"] == 32
    assert len(train_job(job, config, "cpu").losses) == 32 // config["train"]["batch_size"]


def test_learning_rate_climbs_and_then_falls_to_zero():
    rates = [learning_rate(step, 100, warmup=0.05) for step in range(101)]
    assert rates[4] == rates[5] == max(rates) == 1
    assert rates[0] == pytest.approx(0.2)
    assert rates[5:] == sorted(rates[5:], reverse=True)
    assert rates[100] == pytest.approx(0)
    for steps in range(1, 40):  # very short trainings work too
        assert all(0 <= learning_rate(s, steps, 0.05) <= 1 for s in range(steps + 1))


def test_two_devices_give_the_same_models_as_one(config):
    jobs = [Job("new_folds", 0, 0), Job("new_folds", 0, 1), Job("old_folders", 0, 0)]
    alone = {r.job: r.predictions for r in train_all(jobs, config, ["cpu"])}
    shared = {r.job: r.predictions for r in train_all(jobs, config, ["cpu", "cpu"])}
    assert set(alone) == set(shared) == set(jobs)
    for job in jobs:
        numbers = list(PROBABILITY_COLUMNS)
        assert alone[job]["path"].tolist() == shared[job]["path"].tolist()
        np.testing.assert_allclose(alone[job][numbers], shared[job][numbers], atol=1e-3)


def test_loading_processes_do_not_repeat_each_others_augmentations(made_up, config):
    one = pd.read_csv(made_up / "splits.csv", keep_default_na=False).iloc[:1]
    dataset = PhotoDataset(made_up, one, train_transform(32, normalize=False))
    loader = training_loader(dataset, one, 4, False, seed=0, batch_size=1, num_workers=2)
    images = [x[0] for x, _ in loader]
    assert len(images) == 4
    assert all(not torch.equal(images[i], images[j]) for i in range(4) for j in range(i))


def test_models_see_the_right_photo_label_and_colours(made_up):
    files = pd.read_csv(made_up / "splits.csv", keep_default_na=False)
    dataset = PhotoDataset(made_up, files, eval_transform(32, normalize=False))
    for i in range(0, len(files), 8):
        image, label = dataset[i]
        assert (image.dtype, image.shape) == (torch.uint8, (3, 32, 32))
        assert CLASS_NAMES[label] == files["label"][i]
        color = image.float().mean(dim=(1, 2)).numpy()
        np.testing.assert_allclose(color, COLORS[label], atol=12)  # red, green, blue


def test_normalizing_on_the_device_equals_the_eval_transform(made_up):
    files = pd.read_csv(made_up / "splits.csv", keep_default_na=False).iloc[:3]
    dataset = PhotoDataset(made_up, files, eval_transform(32, normalize=False))
    batch = to_input(torch.stack([dataset[i][0] for i in range(3)]), torch.device("cpu"))
    expected = [eval_transform(32)(image=image)["image"] for image in dataset.images]
    np.testing.assert_allclose(batch.permute(0, 2, 3, 1), np.stack(expected), atol=1e-5)


def test_small_cnn_has_the_size_of_the_v1_model():
    model = SmallCNN()
    assert model(torch.zeros(2, 3, 64, 64)).shape == (2, len(CLASS_NAMES))
    assert sum(p.numel() for p in model.parameters()) == 456_967
