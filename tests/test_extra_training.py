"""Training with photos of another collection, on made-up images. Skipped where torch is missing."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

torch = pytest.importorskip("torch")
cv2 = pytest.importorskip("cv2")

from oralcls import app_model  # noqa: E402
from oralcls.constants import (  # noqa: E402
    CLASS_NAMES,
    CODE_TO_INDEX,
    LABEL_TO_INDEX,
    MALIGNANT_INDICES,
    NOT_CANCER,
    NUM_CLASSES,
)
from oralcls.data.index import file_hash  # noqa: E402
from oralcls.metrics import PROBABILITY_COLUMNS  # noqa: E402
from oralcls.models.pretrained import load_classifier  # noqa: E402
from oralcls.train import loss_with_not_cancer, main  # noqa: E402

COLORS = {"CaS": (200, 30, 30), "CoS": (30, 200, 30), "Gum": (30, 30, 200), "MC": (210, 210, 30)}
COLORS |= {"OC": (200, 30, 200), "OLP": (30, 200, 200), "OT": (120, 120, 120)}
EXTRA_COLORS = {"Ulcers": (150, 150, 20), "Lichen": (20, 150, 150), "Other": (90, 40, 10)}


def test_for_a_known_class_the_loss_is_the_usual_one():
    scores = 3 * torch.randn(70, NUM_CLASSES, generator=torch.Generator().manual_seed(0))
    labels = torch.arange(70) % NUM_CLASSES
    for smoothing in (0.0, 0.1):
        usual = torch.nn.functional.cross_entropy(scores, labels, label_smoothing=smoothing)
        ours = loss_with_not_cancer(scores, labels, label_smoothing=smoothing)
        torch.testing.assert_close(ours, usual)


def test_not_cancer_only_counts_the_probability_of_cancer():
    scores = 3 * torch.randn(50, NUM_CLASSES, generator=torch.Generator().manual_seed(1))
    labels = torch.full((50,), LABEL_TO_INDEX[NOT_CANCER])
    cancer = scores.softmax(dim=1)[:, list(MALIGNANT_INDICES)].sum(dim=1)
    loss = loss_with_not_cancer(scores, labels)
    torch.testing.assert_close(loss, -torch.log(1 - cancer).mean())
    # Which class without cancer gets the probability doesn't matter ...
    swapped = scores[:, [2, 0, 1, *MALIGNANT_INDICES, 6, 5]]
    torch.testing.assert_close(loss_with_not_cancer(swapped, labels), loss)
    # ... unless the smoothing asks for a little of everything. It weighs as much as for a class.
    smooth = loss_with_not_cancer(scores, labels, label_smoothing=0.1)
    everything = -scores.log_softmax(dim=1).mean()
    torch.testing.assert_close(smooth, 0.9 * loss + 0.1 * everything)


def test_the_loss_of_a_mixed_batch_is_the_mean_and_stays_a_number():
    scores = torch.tensor([[0.0, 0, 0, 200, 0, 0, 0], [0, 0, 0, 0, 0, 200, 0]], requires_grad=True)
    labels = torch.tensor([LABEL_TO_INDEX[NOT_CANCER], CODE_TO_INDEX["OLP"]])
    loss = loss_with_not_cancer(scores, labels, label_smoothing=0.1)
    alone = [loss_with_not_cancer(scores[[i]], labels[[i]], label_smoothing=0.1) for i in range(2)]
    torch.testing.assert_close(loss, sum(alone) / 2)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(scores.grad).all()
    # The first photo looks like cancer for sure, but it isn't, so its cancer score has to fall.
    assert scores.grad[0].argmax() == CODE_TO_INDEX["MC"]


def painted(color: tuple, rng: np.random.Generator) -> np.ndarray:
    return np.clip(rng.normal(color, 20, (32, 32, 3)), 0, 255).astype(np.uint8)[:, :, ::-1]


@pytest.fixture(scope="module")
def made_up(tmp_path_factory) -> Path:
    """Two folds of 8 photos per class, and 12 extra photos of three other kinds.

    The extra ulcers have nearly the colour of mouth cancer. The third kind is only for scoring, so
    it has no copies for training.
    """
    root = tmp_path_factory.mktemp("extra")
    rng = np.random.default_rng(0)
    rows = []
    for name, color in COLORS.items():
        for i in range(8):
            cv2.imwrite(str(root / f"{name}_{i}.png"), painted(color, rng))
            row = {"path": f"{name}_{i}.png", "label": name, "fold_r0": i % 2}
            rows.append({**row, "file_hash": file_hash(root / row["path"])})
    splits = pd.DataFrame(rows).assign(is_original=True, use_for_scoring=True, drop_reason="")
    splits["photo_id"] = splits["group_id"] = splits["path"]
    splits.to_csv(root / "splits.csv", index=False)

    rows = []
    for folder in ("training", "scoring"):
        (root / "copies" / folder).mkdir(parents=True)
    for kind, color in EXTRA_COLORS.items():
        for i in range(12):
            image = painted(color, rng)
            if kind != "Other":
                cv2.imwrite(str(root / "copies/training" / f"{kind}-{i}.jpg"), image)
            cv2.imwrite(str(root / "copies/scoring" / f"{kind}-{i}.png"), image)
            rows.append({"file": f"zip/{kind}/{kind}-{i}.jpg", "kind": kind, "fold_r0": i // 2 % 2})
            rows[-1]["group_id"] = f"{kind}-{i // 2}"
    pd.DataFrame(rows).to_csv(root / "extra.csv", index=False)

    run = {"files": "originals", "augment": "live", "balanced": True, "repeats": 1}
    run |= {"network": "test_efficientnet.r160_in1k", "pretrained": False, "mirror": True}
    run |= {"head_lr": 0.01, "first_layer": 0.5, "dropout": 0.1, "drop_path": 0.1}
    config = {
        "experiment": "made_up",
        "seed": 1,
        "output_dir": "",
        "data": {"root": str(root), "splits_csv": str(root / "splits.csv"), "n_folds": 2},
        "extra": {
            "splits_csv": str(root / "extra.csv"),
            "folder": str(root / "copies"),
            "labels": {"Lichen": "OLP", "Ulcers": NOT_CANCER},
        },
        "train": {
            "image_size": 32,
            "images": 1920,
            "batch_size": 16,
            "lr": 0.01,
            "weight_decay": 0.01,
            "warmup": 0.05,
            "label_smoothing": 0.1,
            "workers": 0,
            "trial_images": 960,
        },
        "runs": {"without": run, "with_extra": {**run, "extra": True}},
    }
    (root / "config.yaml").write_text(yaml.safe_dump(config))
    return root


def cancer(table: pd.DataFrame) -> pd.Series:
    return table["p_MC"] + table["p_OC"]


def test_harmless_photos_that_look_like_cancer_are_learned_and_scored(made_up, tmp_path):
    arguments = ["--config", str(made_up / "config.yaml"), f"output_dir={tmp_path}"]
    assert main([*arguments, "--run", "with_extra"]) == 0
    own = pd.read_csv(tmp_path / "made_up/predictions.csv")
    extra = pd.read_csv(tmp_path / "made_up/extra.csv")
    table = pd.read_csv(made_up / "extra.csv")
    # Every extra photo once, by the model that did not learn from its group. Also the third kind.
    assert sorted(extra["file"]) == sorted(table["file"])
    fold = table.set_index("file")["fold_r0"]
    assert extra["fold"].tolist() == fold[extra["file"]].tolist()
    np.testing.assert_allclose(extra[list(PROBABILITY_COLUMNS)].sum(axis=1), 1, atol=1e-3)
    # The models tell the ulcers from cancer, and still know the cancer photos.
    assert cancer(extra[extra["kind"] == "Ulcers"]).max() < 0.5
    assert cancer(own[own["label"].isin(["MC", "OC"])]).min() > 0.5
    lichen = extra[extra["kind"] == "Lichen"]
    assert (lichen[list(PROBABILITY_COLUMNS)].idxmax(axis=1) == "p_OLP").mean() > 0.9


def test_the_app_model_learns_from_both(made_up, tmp_path, capsys):
    arguments = ["--config", str(made_up / "config.yaml"), "--device", "cpu"]
    arguments += [f"output_dir={tmp_path}", "picked=with_extra"]
    assert app_model.main(arguments) == 0
    assert "Learned from 80 files" in capsys.readouterr().out  # 56 of our own, 12 + 12 extra
    _, about = load_classifier(tmp_path / "made_up/app")
    assert (about["training_files"], about["extra_files"]) == (8 * len(CLASS_NAMES), 24)
    extra = pd.read_csv(made_up / "extra.csv").rename(columns={"kind": "label"})
    extra = extra[extra["label"] != "Other"]
    extra["label"] = extra["label"].map({"Lichen": "OLP", "Ulcers": NOT_CANCER})
    expected = app_model.fingerprint(extra.sample(frac=1), ("file", "label"))
    assert about["extra_fingerprint"] == expected
    assert about["extra_fingerprint"] != about["training_fingerprint"]


def test_any_class_without_cancer_is_right_for_a_harmless_photo():
    chances = np.eye(NUM_CLASSES)
    labels = pd.Series([NOT_CANCER] * NUM_CLASSES)
    right = app_model.is_right(chances, labels)
    assert [c for c, ok in zip(CLASS_NAMES, right, strict=True) if not ok] == ["MC", "OC"]
    assert app_model.is_right(chances, pd.Series(CLASS_NAMES)).all()
    assert not app_model.is_right(chances, pd.Series(CLASS_NAMES[::-1])).all()
