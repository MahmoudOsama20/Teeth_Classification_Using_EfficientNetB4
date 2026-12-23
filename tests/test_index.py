from pathlib import Path

import pytest
from PIL import Image

from oralcls.data.index import build_index, check_files, parse_name, source_key


@pytest.mark.parametrize(
    ("name", "source_id", "label", "suffix", "is_original"),
    [
        ("a_100.jpg", "a_100", "CaS", "", True),
        ("p_1208_0_4501.jpg", "p_1208", "OLP", "", False),
        ("b_95 - Copy.jpg", "b_95", "CoS", " - Copy", True),
        ("p_1208(1).jpg", "p_1208", "OLP", "(1)", True),
        ("b_95 - Copy_0_12.jpg", "b_95", "CoS", " - Copy", False),
        ("mc_1201.jpg", "mc_1201", "MC", "", True),
    ],
)
def test_parse_name(name, source_id, label, suffix, is_original):
    parsed = parse_name(name)
    assert (parsed.source_id, parsed.label) == (source_id, label)
    assert (parsed.suffix, parsed.is_original) == (suffix, is_original)


@pytest.mark.parametrize("name", ["x_12.jpg", "a_12.png", "a_12_1_3.jpg", "12.jpg", "a_12 (2).jpg"])
def test_unknown_names_stop_the_run(name):
    with pytest.raises(ValueError, match="Unknown file name"):
        parse_name(name)


def test_source_key_sorts_by_number():
    ids = ["ot_9", "a_100", "a_99", "mc_1"]
    assert sorted(ids, key=source_key) == ["a_99", "a_100", "mc_1", "ot_9"]


def _save(root: Path, relative: str, color: tuple[int, int, int]) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 6), color).save(path, quality=95)


def test_build_index_lists_every_file(tmp_path):
    _save(tmp_path, "Training/CaS/a_100.jpg", (200, 10, 10))
    _save(tmp_path, "Training/CaS/a_100_0_7.jpg", (10, 200, 10))
    _save(tmp_path, "Testing/OLP/p_1208(1).jpg", (200, 10, 10))
    index = build_index(tmp_path)
    assert index["path"].tolist() == [
        "Testing/OLP/p_1208(1).jpg",
        "Training/CaS/a_100.jpg",
        "Training/CaS/a_100_0_7.jpg",
    ]
    assert index["original_split"].tolist() == ["Testing", "Training", "Training"]
    assert index["is_original"].tolist() == [True, True, False]
    assert set(zip(index["width"], index["height"], strict=True)) == {(8, 6)}
    same_pixels = index["pixel_hash"].duplicated(keep=False)
    assert same_pixels.tolist() == [True, True, False]


def test_check_files_stops_for_a_missing_or_different_photo(tmp_path):
    _save(tmp_path, "Training/CaS/a_1.jpg", (255, 0, 0))
    _save(tmp_path, "Testing/CoS/b_2.jpg", (0, 255, 0))
    index = build_index(tmp_path)
    check_files(tmp_path, index)
    _save(tmp_path, "Testing/CoS/b_2.jpg", (0, 0, 255))
    with pytest.raises(ValueError, match="1 files .*b_2.jpg"):
        check_files(tmp_path, index)
    (tmp_path / "Training/CaS/a_1.jpg").unlink()
    with pytest.raises(ValueError, match="2 files"):
        check_files(tmp_path, index)


def test_build_index_rejects_a_file_in_the_wrong_class_folder(tmp_path):
    _save(tmp_path, "Training/CoS/a_100.jpg", (0, 0, 0))
    with pytest.raises(ValueError, match="prefix means CaS"):
        build_index(tmp_path)


def test_build_index_needs_images(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_index(tmp_path)
