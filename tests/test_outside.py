"""Checks how photos from other sources are read, and that photos we already have are found."""

import hashlib
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("threadpoolctl")

from oralcls import outside  # noqa: E402
from oralcls.config import load_config  # noqa: E402
from oralcls.constants import CLASS_NAMES  # noqa: E402
from oralcls.metrics import PROBABILITY_COLUMNS  # noqa: E402

ROOT = Path(__file__).parents[1]
MATCH = {"network": "none", "image_size": 0, "look_at": 3, "min_points": 10}


def texture(seed: int) -> np.ndarray:
    """A 256x256 image with enough structure for local features."""
    rng = np.random.default_rng(seed)
    image = cv2.resize(rng.integers(0, 255, (24, 24, 3), np.uint8), (256, 256))
    for x, y, r in rng.integers(10, 246, (25, 3)).tolist():
        cv2.circle(image, (x, y), 4 + r % 14, rng.integers(0, 255, 3).tolist(), -1)
    return image


def saved_again(image: np.ndarray, mirror: bool = False) -> np.ndarray:
    """Cropped, squashed back to a square, brightened and maybe mirrored."""
    crop = np.clip(image[15:235, 25:250] * 1.1 + 8, 0, 255).astype(np.uint8)
    return cv2.resize(crop[:, ::-1] if mirror else crop, (256, 256))


@pytest.fixture
def no_network(monkeypatch):
    """Colours in a coarse grid instead of the features of a pretrained network."""

    def features(images, network, size, device):
        small = [cv2.resize(image, (4, 4), interpolation=cv2.INTER_AREA) for image in images]
        both = [(s.astype(float) + s[:, ::-1]).ravel() for s in small]
        return np.stack(both) - np.mean(both)

    monkeypatch.setattr(outside, "photo_features", features)


def zip_with(path: Path, images: dict[str, np.ndarray]) -> str:
    """Write the images to a zip file. Returns its checksum."""
    with zipfile.ZipFile(path, "w") as archive:
        for name, image in images.items():
            archive.writestr(name, cv2.imencode(".png", image[:, :, ::-1])[1].tobytes())
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def test_a_damaged_or_changed_download_is_refused(tmp_path):
    checksum = zip_with(tmp_path / "photos.zip", {"a.png": texture(0)})
    outside.check_zip(tmp_path / "photos.zip", checksum)
    with open(tmp_path / "photos.zip", "ab") as file:
        file.write(b"x")
    with pytest.raises(ValueError, match="damaged or another version"):
        outside.check_zip(tmp_path / "photos.zip", checksum)


def test_every_photo_has_exactly_one_kind():
    kinds = load_config(ROOT / "configs/outside.yaml")["outside"]["oraltrid"]["photos"]
    names = [
        "OralTriD/",
        "OralTriD/OLP/Annotations/OLP-n1.json",
        "OralTriD/OLP/Images/OLP-n1.jpg",
        "OralTriD/OBU/Images/OBU-n2.jpg",
        "OralTriD/OLK/Images/OLK-n3.JPG",
        "__MACOSX/OralTriD/OLK/Images/._OLK-n3.JPG",
    ]
    photos = outside.list_photos(names, kinds)
    assert dict(photos[["file", "kind"]].to_numpy().tolist()) == {
        "OralTriD/OLP/Images/OLP-n1.jpg": "Lichen planus",
        "OralTriD/OBU/Images/OBU-n2.jpg": "Benign ulcers",
        "OralTriD/OLK/Images/OLK-n3.JPG": "Leukoplakia",
    }
    with pytest.raises(ValueError, match="fits 0 kinds"):
        outside.list_photos([*names, "OralTriD/other/x.png"], kinds)
    with pytest.raises(ValueError, match="fits 2 kinds"):
        outside.list_photos(names, {**kinds, "All": "OralTriD/*"})
    with pytest.raises(ValueError, match=r"No photos of these kinds: \['Leukoplakia'\]"):
        outside.list_photos(names[:4], kinds)


def excel(rows: list[dict]) -> bytes:
    data = io.BytesIO()
    pd.DataFrame(rows).to_excel(data, index=False)
    return data.getvalue()


def test_kinds_can_come_from_excel_tables(tmp_path):
    pytest.importorskip("openpyxl")
    kinds = {"Cancer": "Cancerous Ulcers", "Mild": "Mild aphthous ulcers"}
    row = {"Patient ID": "1", "Image Number": "0000", "Cancerous Ulcers": "1"}
    row["Mild aphthous ulcers "] = "0"  # with a space at the end, like in many such files
    other = {**row, "Image Number": "0001", "Cancerous Ulcers": "0", "Mild aphthous ulcers ": "1"}
    files = {
        "set/train.xlsx": excel(
            [row, {**other, "Patient ID": "2"}, {**other, "Image Number": "2"}]
        ),
        "set/test.xlsx": excel([other]),
        "set/Train/": b"",
        "set/Train/0000.png": b"",
        "set/Train/0001.png": b"",
        "set/Train/2.png": b"",
        "set/Test/0001.png": b"",
        "set/masks/0001.png": b"",
    }
    tables = {"set/Train": "set/train.xlsx", "set/Test": "set/test.xlsx"}

    def listed(files: dict[str, bytes]) -> pd.DataFrame:
        with zipfile.ZipFile(tmp_path / "tables.zip", "w") as archive:
            for name, data in files.items():
                archive.writestr(name, data)
        with zipfile.ZipFile(tmp_path / "tables.zip") as archive:
            return outside.list_from_tables(archive, tables, kinds)

    assert listed(files).to_numpy().tolist() == [
        ["set/Test/0001.png", "Mild", "set/Test/1"],  # person 1 of another table is somebody else
        ["set/Train/0000.png", "Cancer", "set/Train/1"],
        ["set/Train/0001.png", "Mild", "set/Train/2"],
        ["set/Train/2.png", "Mild", "set/Train/1"],
    ]
    with pytest.raises(ValueError, match="exactly the photos"):
        listed({**files, "set/Train/0003.png": b""})
    both = excel([{**row, "Mild aphthous ulcers ": "1"}])
    with pytest.raises(ValueError, match="exactly one kind"):
        listed({**files, "set/test.xlsx": both})


def test_autooral_is_not_opened_before_its_file_is_known(tmp_path):
    collection = load_config(ROOT / "configs/outside.yaml")["outside"]["autooral"]
    if collection["checksum"] is None:
        zip_with(tmp_path / "photos.zip", {"a.png": texture(0)})
        with pytest.raises(ValueError, match="no checksum"):
            outside.check_zip(tmp_path / "photos.zip", collection["checksum"])
    assert "Cancer" in collection["photos"]
    assert len(collection["tables"]) == 3


def test_photos_become_squares_like_those_of_the_dataset(tmp_path):
    wide = np.zeros((300, 900, 3), np.uint8)
    wide[:, :300] = (200, 30, 60)
    tiny = np.full((60, 40, 3), 90, np.uint8)
    zip_with(tmp_path / "photos.zip", {"wide.png": wide, "tiny.png": tiny})
    with zipfile.ZipFile(tmp_path / "photos.zip", "a") as archive:
        archive.writestr("broken.jpg", b"not a photo")
        archive.writestr("empty.jpg", b"")
    names = ["wide.png", "broken.jpg", "tiny.png", "empty.jpg"]
    read = outside.read_photos(tmp_path / "photos.zip", names)
    assert [image is None for image in read] == [False, True, False, True]
    assert read[0].shape == read[2].shape == (256, 256, 3)
    assert read[0][128, 40].tolist() == [200, 30, 60]  # red, green, blue
    assert (read[0][:, :80] > 20).all()  # nothing was cut off, the left third is still a third
    assert (read[0][:, 90:] == 0).all()
    assert (read[2] == 90).all()


def test_threads_do_not_disturb_each_other_in_the_zip_file(tmp_path):
    with zipfile.ZipFile(tmp_path / "photos.zip", "w") as archive:
        for i in range(250):
            entry = zipfile.ZipInfo(f"{i}.png")
            entry.extra = b"\x99\x99\x04\x00abcd"  # many programs write such extra fields
            image = np.full((8, 8, 3), i, np.uint8)
            archive.writestr(entry, cv2.imencode(".png", image)[1].tobytes())
    names = [f"{i}.png" for i in range(250)]
    read = outside.read_photos(tmp_path / "photos.zip", names, workers=8)
    assert [int(image[0, 0, 0]) for image in read] == list(range(250))


def test_photos_that_we_already_have_are_found(no_network):
    own = [texture(seed) for seed in range(6)]
    images = [saved_again(own[4]), texture(20), saved_again(own[1], mirror=True), texture(21)]
    images += [saved_again(images[1], mirror=True)]
    photos = pd.DataFrame({"file": list("abcde"), "kind": "any"})
    marked = outside.mark_matches(photos, images, [f"mc_{i}" for i in range(6)], own, MATCH, "cpu")
    assert marked["twin"].tolist() == ["mc_4", "", "mc_1", "", ""]
    # The second and the last outside photo show the same, so they count as one person.
    assert marked["group_id"].tolist() == ["a", "b", "c", "d", "b"]
    # Photos of the same person belong together too, also if they show something else.
    known = photos.assign(person=["1", "2", "1", "3", "3"])
    marked = outside.mark_matches(known, images, [f"mc_{i}" for i in range(6)], own, MATCH, "cpu")
    assert marked["group_id"].tolist() == ["a", "b", "a", "b", "b"]
    assert "person" not in marked


def test_one_command_saves_the_answers(no_network, tmp_path, monkeypatch, capsys):
    import yaml

    pytest.importorskip("torch")
    pytest.importorskip("timm")
    from oralcls.data.index import file_hash
    from oralcls.models.pretrained import PretrainedClassifier, save_classifier

    own = [texture(seed) for seed in range(3)]
    for i, image in enumerate(own):
        cv2.imwrite(str(tmp_path / f"a_{i}.png"), image[:, :, ::-1])
    splits = pd.DataFrame({"path": [f"a_{i}.png" for i in range(3)], "is_original": True})
    splits["source_id"] = splits["path"].str.removesuffix(".png")
    splits["file_hash"] = [file_hash(tmp_path / path) for path in splits["path"]]
    splits.to_csv(tmp_path / "splits.csv", index=False)
    images = {"yes/1.png": saved_again(own[2]), "yes/2.png": texture(9), "no/3.png": texture(10)}
    checksum = zip_with(tmp_path / "photos.zip", images)
    config = {
        "data": {"root": str(tmp_path), "splits_csv": str(tmp_path / "splits.csv")},
        "match": MATCH,
        "outside": {
            "made_up": {
                "title": "Made up",
                "checksum": checksum,
                "photos": {"Cancer": "yes/*", "No cancer": "no/*"},
            }
        },
    }
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config))
    network = "test_efficientnet.r160_in1k"
    model = PretrainedClassifier(network, 32, pretrained=False)
    about = {"network": network, "image_size": 32, "mirror": True}
    save_classifier(model, tmp_path / "model", about)

    arguments = ["made_up", "--zip", str(tmp_path / "photos.zip"), "--out", str(tmp_path / "out")]
    arguments += ["--model", str(tmp_path / "model"), "--config", str(tmp_path / "config.yaml")]
    assert outside.main(arguments) == 0
    assert "1 of 3 photos are also among the 3 to learn from" in capsys.readouterr().out
    saved = pd.read_csv(tmp_path / "out" / "made_up.csv", keep_default_na=False)
    assert saved["file"].tolist() == sorted(images)
    assert saved["kind"].tolist() == ["No cancer", "Cancer", "Cancer"]
    assert saved["twin"].tolist() == ["", "a_2", ""]
    chances = saved[list(PROBABILITY_COLUMNS)].to_numpy()
    np.testing.assert_allclose(chances, 1 / len(CLASS_NAMES), atol=1e-4)  # it learned nothing yet

    # The photos of another collection that the model learned from don't count either.
    (tmp_path / "learned").mkdir()
    with pytest.raises(ValueError, match="No JPEG files"):
        outside.main([*arguments, "--learned", str(tmp_path / "learned")])
    cv2.imwrite(str(tmp_path / "learned" / "OBU-n7.jpg"), texture(10)[:, :, ::-1])
    assert outside.main([*arguments, "--learned", str(tmp_path / "learned")]) == 0
    assert "2 of 3 photos are also among the 4 to learn from" in capsys.readouterr().out
    saved = pd.read_csv(tmp_path / "out" / "made_up.csv", keep_default_na=False)
    assert saved["twin"].tolist() == ["OBU-n7", "a_2", ""]
