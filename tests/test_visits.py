"""Checks how the photos of OralTriD are kept together and spread over the folds."""

import io
import json
import zipfile
from pathlib import Path

import pandas as pd
import pytest
from PIL import ExifTags, Image

pytest.importorskip("cv2")
pytest.importorskip("threadpoolctl")

from oralcls.data.visits import number_clue, plan_folds, read_clues  # noqa: E402

ROOT = Path(__file__).parents[1]
FOLDS = [f"fold_r{r}" for r in range(5)]


def photo(taken: str | None = None, changed: str | None = None) -> bytes:
    """A small JPEG file, with the time it was taken and the time it was changed."""
    exif = Image.Exif()
    if taken:
        exif[ExifTags.IFD.Exif] = {ExifTags.Base.DateTimeOriginal: taken}
    if changed:
        exif[ExifTags.Base.DateTime] = changed
    data = io.BytesIO()
    Image.new("RGB", (8, 8)).save(data, "JPEG", exif=exif)
    return data.getvalue()


def test_the_clues_come_from_the_photo_and_its_annotation(tmp_path):
    photos = {
        "taken": photo("2005:03:01 10:15:00", "2024:01:01 00:00:00"),
        "changed": photo(None, "2005:03:02 08:00:00"),
        "neither": photo(),
    }
    with zipfile.ZipFile(tmp_path / "photos.zip", "w") as archive:
        for i, (name, data) in enumerate(photos.items()):
            archive.writestr(f"set/Images/{name}.jpg", data)
            note = {"imageData": "x" * 50_000, "imagePath": f"A1-{i}.JPG"}
            archive.writestr(f"set/Annotations/{name}.json", json.dumps(note))
    clues = read_clues(tmp_path / "photos.zip", [f"set/Images/{name}.jpg" for name in photos])
    assert clues["day"].tolist() == ["2005:03:01", "2005:03:02", ""]
    assert clues["original"].tolist() == ["A1-0.JPG", "A1-1.JPG", "A1-2.JPG"]


def table(rows: list[tuple]) -> pd.DataFrame:
    photos = pd.DataFrame(rows, columns=["kind", "original", "day"])
    letters = [chr(ord("a") + i) for i in range(len(photos))]
    return photos.assign(file=letters, group_id=letters)


def test_close_numbers_link_photos_without_a_date():
    photos = table(
        [
            ("ulcer", "DSC_0100.JPG", ""),  # a
            ("plaque", "DSC_0110.JPG", ""),  # b: the same camera, whatever it shows
            ("ulcer", "2011-DSC_0121.JPG", ""),  # c: too far from b
            ("ulcer", "A1-7.JPG", "day 1"),  # d
            ("ulcer", "A1-8.jpg", ""),  # e
            ("ulcer", "A1-9.jpg", "day 2"),  # f
            ("ulcer", "A1-10.jpg", "day 3"),  # g: f and g both have a date, so that decides
            ("ulcer", "A1-12.jpg", ""),  # h: 11 is missing
            ("ulcer", "A1-n1.jpg", ""),  # i: a list without an order
            ("ulcer", "A1-n2.jpg", ""),  # j
            ("ulcer", "01.JPG", ""),  # k
            ("ulcer", "02.bmp", ""),  # l
            ("plaque", "03.JPG", ""),  # m: a list of another kind of photo
        ]
    )
    pairs, useful = number_clue(photos)
    assert sorted(pairs) == [("a", "b"), ("d", "e"), ("e", "f"), ("k", "l")]
    assert photos["file"][~useful].tolist() == ["i", "j"]


def test_photos_stay_together_if_any_clue_links_them():
    days = ["", "day 1", "day 1", "day 2", "", "", "", "day 2", ""]
    photos = table([("ulcer", f"A1-n{i}.jpg", day) for i, day in enumerate(days)])
    photos["group_id"] = list("aacddfghi")  # b matches a, and e matches d
    photos.loc[7:, "original"] = ["DSC_0001.JPG", "DSC_0003.JPG"]
    planned = plan_folds(photos, n_folds=2, n_repeats=2, seed=0)
    # a, b and c belong together, although a has no date and c matches nothing. The photos without
    # any clue are not one big group.
    assert planned["group_id"].tolist() == list("aaaddfgdd")
    assert planned["visit_known"].tolist() == [day != "" for day in days[:8]] + [True]
    for fold in ("fold_r0", "fold_r1"):
        assert (planned.groupby("group_id")[fold].nunique() == 1).all()
    assert planned.equals(plan_folds(photos, n_folds=2, n_repeats=2, seed=0))


# --- the committed folds ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def planned() -> pd.DataFrame:
    return pd.read_csv(ROOT / "splits/oraltrid.csv", keep_default_na=False)


@pytest.fixture(scope="module")
def matches() -> pd.DataFrame:
    return pd.read_csv(ROOT / "reports/predictions/outside/oraltrid.csv", keep_default_na=False)


def test_every_photo_has_a_fold_in_every_repeat(planned, matches):
    assert planned[["file", "kind"]].equals(matches[["file", "kind"]])
    assert list(planned) == ["file", "kind", "group_id", "visit_known", *FOLDS]  # and no dates
    assert planned[FOLDS].isin(range(5)).all(axis=None)
    # Every fold gets about a fifth of every kind.
    for fold in FOLDS:
        shares = pd.crosstab(planned["kind"], planned[fold], normalize="index")
        assert shares.min(axis=None) > 0.17
        assert shares.max(axis=None) < 0.23


def test_no_group_is_split(planned, matches):
    for groups in (planned["group_id"], matches["group_id"]):
        assert (planned.groupby(groups)[FOLDS].nunique() == 1).all(axis=None)
    # Matches alone would make more than twice as many groups. The article about the collection says
    # that there are 126 people with ulcers and 118 with lichen planus.
    assert planned["group_id"].nunique() < 0.5 * matches["group_id"].nunique()
    groups = planned.groupby("kind")["group_id"].nunique()
    assert groups["Benign ulcers"] <= 126
    assert groups["Lichen planus"] <= 118


def test_the_photos_without_a_clue_are_few(planned):
    unknown = planned[~planned["visit_known"]]["kind"].value_counts()
    assert unknown.to_dict() == {"Benign ulcers": 40, "Lichen planus": 5, "Leukoplakia": 1}
