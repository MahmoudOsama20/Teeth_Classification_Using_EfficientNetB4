"""Checks the small copies of the photos of OralTriD and their folds."""

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image

cv2 = pytest.importorskip("cv2")
pytest.importorskip("threadpoolctl")

from oralcls.data import extra  # noqa: E402
from oralcls.data.dedup import read_rgb  # noqa: E402
from oralcls.outside import read_photos  # noqa: E402

ROOT = Path(__file__).parents[1]


def photo(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return cv2.resize(rng.integers(0, 255, (20, 30, 3), np.uint8), (450, 300))


@pytest.fixture
def made_up(tmp_path) -> Path:
    """Three photos in a zip file, and a config that asks for them."""
    import hashlib

    files = ["set/A/Images/A-n1.jpg", "set/A/Images/A-n2.jpg", "set/B/Images/B-n1.jpg"]
    with zipfile.ZipFile(tmp_path / "photos.zip", "w") as archive:
        for i, file in enumerate(files):
            data = cv2.imencode(".jpg", photo(i), [cv2.IMWRITE_JPEG_QUALITY, 95])[1]
            archive.writestr(file, data.tobytes())
    pd.DataFrame({"file": files}).to_csv(tmp_path / "folds.csv", index=False)
    checksum = "md5:" + hashlib.md5((tmp_path / "photos.zip").read_bytes()).hexdigest()
    folder = str(tmp_path / "copies")
    config = {
        "extra": {"splits_csv": str(tmp_path / "folds.csv"), "folder": folder},
        "outside": {"oraltrid": {"title": "Made up", "checksum": checksum}},
    }
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config))
    return tmp_path


def run(folder: Path, *more: str) -> int:
    config = str(folder / "config.yaml")
    zip_file = str(folder / "photos.zip")
    return extra.main(["--zip", zip_file, "--config", config, "--outside", config, *more])


def test_the_copy_for_scoring_is_exactly_what_the_app_sees(made_up):
    assert run(made_up) == 0
    files = pd.read_csv(made_up / "folds.csv")["file"].tolist()
    seen = read_photos(made_up / "photos.zip", files)
    for name, image in zip(("A-n1", "A-n2", "B-n1"), seen, strict=True):
        copy = read_rgb(made_up / "copies/scoring" / f"{name}.png")
        assert image.shape == (256, 256, 3)
        assert (copy == image).all()


def test_the_copy_for_training_has_the_traces_of_our_own_files(made_up):
    assert run(made_up) == 0
    expected = io.BytesIO()
    Image.new("RGB", (64, 64)).save(expected, "JPEG", quality=75)
    with Image.open(made_up / "copies/training/A-n1.jpg") as copy, Image.open(expected) as own:
        assert copy.size == (256, 256)
        assert copy.quantization == own.quantization
        assert copy.layer == own.layer  # the colours have half the resolution
    clean = read_rgb(made_up / "copies/scoring/A-n1.png").astype(int)
    saved = read_rgb(made_up / "copies/training/A-n1.jpg").astype(int)
    assert 0 < abs(clean - saved).mean() < 6


def test_nothing_is_made_from_a_wrong_or_broken_file(made_up):
    with zipfile.ZipFile(made_up / "photos.zip", "a") as archive:
        archive.writestr("more.txt", "x")
    with pytest.raises(ValueError, match="damaged or another version"):
        run(made_up)
    assert not (made_up / "copies").exists()


def test_two_photos_can_not_overwrite_each_other(tmp_path):
    with pytest.raises(ValueError, match="same name"):
        extra.save_copies(["a/1.jpg", "b/1.jpg"], [photo(0), photo(1)], tmp_path)
