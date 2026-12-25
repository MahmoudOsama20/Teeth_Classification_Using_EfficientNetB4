"""Checks how the photos of the test are asked about, with a small random network and made-up
photos."""

import hashlib
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("threadpoolctl")

from oralcls import safety_answers  # noqa: E402
from oralcls.constants import CLASS_NAMES  # noqa: E402
from oralcls.data.changes import CHANGES  # noqa: E402
from oralcls.metrics import PROBABILITY_COLUMNS  # noqa: E402
from oralcls.safety import Knowledge, Screener, describe, sharpness  # noqa: E402
from oralcls.safety_answers import on_the_sore, score_photos  # noqa: E402
from oralcls.safety_rules import load_tests  # noqa: E402

NETWORK, SIZE = "deit_tiny_patch16_224.fb_in1k", 64  # 4 x 4 pieces


def texture(seed: int) -> np.ndarray:
    """A photo with enough corners to be recognised in another one."""
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
    return cv2.resize(small, (256, 256), interpolation=cv2.INTER_CUBIC)


def png(image: np.ndarray) -> bytes:
    return cv2.imencode(".png", image[..., ::-1])[1].tobytes()


def test_the_best_piece_is_looked_up_in_the_drawing_of_the_sore():
    maps = np.array([[0.1, 0.9, 0.2, 0.3], [5.0, 1.0, 1.0, 1.0]])
    sores = np.array([[[0, 1], [0, 0]], [[0, 1], [1, 1]]], dtype=bool)
    found = on_the_sore(maps, sores)
    assert found["on_sore"].tolist() == [1, 0]
    assert found["covered"].tolist() == [0.25, 0.75]


@pytest.fixture(scope="module")
def screener():
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    pytest.importorskip("albumentations")
    from oralcls.models.pretrained import PretrainedClassifier

    torch.manual_seed(0)
    model = PretrainedClassifier(NETWORK, SIZE, pretrained=False)
    torch.nn.init.normal_(model.head.weight, std=0.1)
    model = model.eval().requires_grad_(False)
    known, _ = describe(model.body, [texture(i) for i in range(4)], SIZE, (7, 11))
    sore = np.random.default_rng(0).normal(size=385).astype(np.float32)
    knowledge = Knowledge(NETWORK, SIZE, (7, 11), 3, 0.25, known[:2], known[2:], sore)
    return Screener(model, model.body, knowledge, {"limits": {}, "cancer_limit": 0.4})


def test_many_photos_get_the_same_scores_as_one_after_the_other(screener, monkeypatch):
    monkeypatch.setattr(safety_answers, "BATCH", 2)
    images = [texture(i) for i in range(5)]
    table, maps = score_photos(screener, images)
    assert maps.shape == (5, 16)
    for i, image in enumerate(images):
        scores, pieces = screener.scores([image])
        for name, value in scores.items():
            assert table.loc[i, name] == pytest.approx(value[0], abs=1e-4)
        np.testing.assert_allclose(maps[i], pieces[0], atol=1e-4)
        blurred = sharpness(CHANGES["blur_strong"](image))
        assert table.loc[i, "sharpness_blurred"] == pytest.approx(blurred)


@pytest.fixture()
def project(screener, tmp_path, monkeypatch):
    """A small project with photos of every collection, all made up."""
    from oralcls.models.pretrained import save_classifier

    def write(name: str, image: np.ndarray) -> None:
        file = tmp_path / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(png(image))

    write("own/a_1.png", texture(1))
    write("small/OBU-n1.jpg", texture(2))
    splits = pd.DataFrame({"path": ["a_1.png"], "source_id": "a_1", "file_hash": "1"})
    splits.assign(is_original=True).to_csv(tmp_path / "splits.csv", index=False)
    pd.DataFrame({"file": ["X/OBU-n1.jpg"]}).to_csv(tmp_path / "extra.csv", index=False)
    rows = [
        ("code_1", "code", "Healthy", "A", "learn"),
        ("om_1", "smart_om", "Healthy", "B", "test"),
        ("om_2", "smart_om", "Cancer", "C", "test"),
        ("om_3", "smart_om", "OPMD", "C", "test"),
        ("c_1", "caltech", "Thing", "chair", "test"),
        ("c_2", "caltech", "Thing", "dog", "learn"),  # there is no file, nobody may open it
        ("i_1", "isic", "Skin", "D", "test"),
    ]
    columns = ["photo", "collection", "kind", "person", "use"]
    pd.DataFrame(rows, columns=columns).to_csv(tmp_path / "safety.csv", index=False)
    for seed, name in enumerate(("code_1", "om_1", "om_3", "c_1", "i_1"), start=3):
        write(f"photos/{name}.png", texture(seed))
    write("photos/om_2.png", texture(3))  # the photo of `code_1` again

    (tmp_path / "saved/outside").mkdir(parents=True)
    outside = {}
    for number, name in enumerate(("autooral", "bmiocd")):
        files = [f"{name}/data_1/{i}.png" for i in range(2)]
        archive = tmp_path / f"{name}.zip"
        with zipfile.ZipFile(archive, "w") as target:
            for i, file in enumerate(files):
                target.writestr(file, png(texture(20 + 2 * number + i)))
                sore = np.zeros((40, 40, 3), np.uint8)
                sore[:10, :10] = 255
                target.writestr(file.replace("data_1", "mask_1"), png(sore))
        checksum = "sha256:" + hashlib.sha256(archive.read_bytes()).hexdigest()
        outside[name] = {"title": name, "checksum": checksum}
        table = pd.DataFrame({"collection": name, "file": files, "kind": ["Cancer", "No cancer"]})
        table = table.assign(twin="", group_id=files)
        table[list(PROBABILITY_COLUMNS)] = [[0.4, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]] * 2
        table.to_csv(tmp_path / f"saved/outside/{name}.csv", index=False)
    monkeypatch.setattr("oralcls.outlines.mask_name", lambda p: p.replace("data_1", "mask_1"))

    about = {"network": NETWORK, "image_size": SIZE, "mirror": True}
    save_classifier(screener.model, tmp_path / "model", about)
    screener.knowledge.save(tmp_path / "checks.npz")
    monkeypatch.setattr("oralcls.models.pretrained.load_body", lambda *about: screener.body)

    def vectors(images: list[np.ndarray], *rest, **more) -> np.ndarray:
        return np.stack([image[::32, ::32].ravel() / 255 for image in images])

    monkeypatch.setattr("oralcls.outside.photo_features", vectors)
    config = {
        "data": {"root": "nowhere", "splits_csv": str(tmp_path / "splits.csv")},
        "app": {"predictions": str(tmp_path / "saved"), "limits": {}, "cancer_limit": 0.4},
        "match": {"network": "", "image_size": 0, "look_at": 40, "min_points": 10},
        "outside": outside,
        "safety": {
            "photos": str(tmp_path / "safety.csv"),
            "folder": str(tmp_path / "photos"),
            "oraltrid": {"list": str(tmp_path / "extra.csv"), "photos": str(tmp_path / "small")},
        },
    }
    (tmp_path / "config.yaml").write_text(json.dumps(config), encoding="utf-8")

    def ask(name: str, *options: str) -> pd.DataFrame:
        arguments = [name, "--model", str(tmp_path / "model"), "--data-root", str(tmp_path / "own")]
        arguments += ["--checks", str(tmp_path / "checks.npz"), "--out", str(tmp_path / "out")]
        arguments += ["--config", str(tmp_path / "config.yaml"), *options]
        assert safety_answers.main(arguments) == 0
        return pd.read_csv(tmp_path / "out" / f"{name}.csv", keep_default_na=False)

    ask.folder = tmp_path
    return ask


def test_the_photos_of_the_test_are_asked_and_known_ones_are_marked(project, screener):
    found = project("smart_om")
    assert found["photo"].tolist() == ["om_1", "om_2", "om_3"]
    assert found["twin"].tolist() == ["", "code_1", ""]
    assert found["group_id"].tolist() == ["om_1", "om_2", "om_2"]  # the same person
    images = [texture(seed) for seed in (4, 3, 5)]
    scores, _ = screener.scores(images)
    np.testing.assert_allclose(found["sore"], scores["sore"], atol=1e-4)
    chances = np.stack([screener(image)[1] for image in images])
    np.testing.assert_allclose(found[list(PROBABILITY_COLUMNS)], chances, atol=1e-4)


def test_everything_that_was_learned_or_tried_is_compared(project):
    config = json.loads((project.folder / "config.yaml").read_text(encoding="utf-8"))
    config["data"]["root"] = str(project.folder / "own")
    names, images = safety_answers.known_photos(config)
    assert names == ["a_1", "X/OBU-n1.jpg", "code_1"]
    for image, seed in zip(images, (1, 2, 3), strict=True):
        np.testing.assert_array_equal(image, texture(seed))


def test_photos_without_a_mouth_are_not_compared(project):
    found = project("caltech")
    assert found[["photo", "kind", "group_id", "twin"]].to_numpy().tolist() == [
        ["c_1", "Thing", "chair", ""]
    ]
    assert project("isic")["photo"].tolist() == ["i_1"]


def test_saved_answers_are_used_again(project, screener):
    found = project("autooral", "--zip", str(project.folder / "autooral.zip"))
    assert found["p_CaS"].tolist() == [0.4, 0.4]
    assert found["covered"].tolist() == [1 / 16] * 2
    images = [texture(20), texture(21)]
    scores, maps = screener.scores(images)
    np.testing.assert_allclose(found["mouth"], scores["mouth"], atol=1e-4)
    assert found["on_sore"].tolist() == (maps.argmax(axis=1) == 0).astype(int).tolist()
    assert "on_sore" not in project("bmiocd", "--zip", str(project.folder / "bmiocd.zip"))
    with pytest.raises(SystemExit):
        project("autooral")
    with pytest.raises(ValueError, match="damaged or another version"):
        project("autooral", "--zip", str(project.folder / "bmiocd.zip"))


def test_the_rules_can_read_the_answers(project):
    for name in ("smart_om", "caltech", "isic"):
        project(name)
    for name in ("autooral", "bmiocd"):
        project(name, "--zip", str(project.folder / f"{name}.zip"))
    tests = load_tests(project.folder / "out")
    assert {name: len(table) for name, table in tests.items()} == {
        "smart_om": 2,
        "autooral": 2,
        "bmiocd": 2,
        "caltech": 1,
        "isic": 1,
    }
    assert len(CLASS_NAMES) == 7
