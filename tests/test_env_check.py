from pathlib import Path

from PIL import Image

from oralcls.constants import CLASS_NAMES
from oralcls.env_check import check_dataset, main


def _make_fake_dataset(root: Path, per_class: int = 2) -> None:
    for split in ("Training", "Validation", "Testing"):
        for cls in CLASS_NAMES:
            d = root / split / cls
            d.mkdir(parents=True)
            for i in range(per_class):
                Image.new("RGB", (8, 8)).save(d / f"{cls.lower()}_{i}.jpg")


def test_check_dataset_counts(tmp_path):
    _make_fake_dataset(tmp_path)
    lines, ok = check_dataset(tmp_path)
    assert ok
    assert lines[-1].split()[1:] == ["14", "14", "14"]


def test_check_dataset_flags_missing_class(tmp_path):
    _make_fake_dataset(tmp_path)
    for f in (tmp_path / "Testing" / "OT").iterdir():
        f.unlink()
    (tmp_path / "Testing" / "OT").rmdir()
    _, ok = check_dataset(tmp_path)
    assert not ok


def test_main_returns_nonzero_on_missing_root(tmp_path):
    assert main(["--data-root", str(tmp_path / "nope")]) == 1
