"""Give the photos of OralTriD folds, so that no model is asked about people it learned from.

    python -m oralcls.data.visits --zip OralTriD.zip

The collection does not say which photos show the same person. There are three clues, and photos
that are linked by any of them stay together:

1. Their local features match (Phase 4, `reports/predictions/outside/oraltrid.csv`).
2. The camera dates them to the same day.
3. If one of them has no date: the numbers in their original names are close.

People who came on the same day are then together too, which does no harm. The third clue was
checked on photos that match or have a date:

- `DSC_0042` is the count of a camera. All 23 matching pairs are at most 2 numbers apart.
- `A2-17` is a place in a list. Half of the direct neighbours are from the same day.
- `A2-n17` is a place in a list without an order. Only 8% of the neighbours are from the same day.

So the last kind of name tells nothing. Photos with such a name and without a date have
`visit_known` False: other photos of the same person may be in another fold. The dates and names
themselves are not written to `splits/oraltrid.csv`.
"""

from __future__ import annotations

import argparse
import json
import zipfile
from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path

import pandas as pd
from PIL import ExifTags, Image

from oralcls.config import load_config
from oralcls.data.splits import connected_ids, stratified_group_folds
from oralcls.outside import check_zip, list_photos

CAMERA = "DSC_"
CLOSE_ON_CAMERA, CLOSE_IN_LIST = 10, 1  # numbers apart; a camera also takes other photos


def read_clues(path: str | Path, files: Sequence[str]) -> pd.DataFrame:
    """The day on which each photo was taken (empty if unknown), and its original name."""
    rows = []
    with zipfile.ZipFile(path) as archive:
        for name in files:
            with archive.open(name) as file, Image.open(file) as photo:
                about = photo.getexif()
            taken = about.get_ifd(ExifTags.IFD.Exif).get(ExifTags.Base.DateTimeOriginal)
            day = str(taken or about.get(ExifTags.Base.DateTime) or "")[:10]
            annotation = Path(name.replace("/Images/", "/Annotations/")).with_suffix(".json")
            original = json.loads(archive.read(annotation.as_posix()))["imagePath"]
            rows.append({"file": name, "day": day, "original": original})
    return pd.DataFrame(rows)


def number_clue(photos: pd.DataFrame) -> tuple[list[tuple[str, str]], pd.Series]:
    """Pairs of photos with close numbers, and for every photo whether its number tells anything."""
    parts = photos["original"].str.extract(r"^(.*?)(\d+)\.\w+$")
    prefix, number = parts[0].fillna("n"), parts[1].fillna(0).astype(int)
    # Names that are only a number belong to the folder of their kind of photo.
    series = prefix.mask(prefix.str.endswith(CAMERA), CAMERA).mask(prefix == "", photos["kind"])
    useful = ~prefix.str.endswith("n")
    pairs = []
    ordered = photos.assign(number=number)[useful].sort_values(["number", "file"])
    for name, group in ordered.groupby(series[useful]):
        close = CLOSE_ON_CAMERA if name == CAMERA else CLOSE_IN_LIST
        for a, b in pairwise(group.itertuples()):
            if b.number - a.number <= close and not (a.day and b.day):
                pairs.append((a.file, b.file))
    return pairs, useful


def plan_folds(photos: pd.DataFrame, n_folds: int, n_repeats: int, seed: int) -> pd.DataFrame:
    """The final groups and folds.

    `photos` has the columns `file`, `kind`, `group_id` (the same if they match), `day` and
    `original`.
    """
    links, useful = number_clue(photos)
    dated = photos["day"] != ""
    for clue in (photos["group_id"], photos["day"][dated]):
        for _, group in photos["file"].groupby(clue):
            links += [(group.iloc[0], file) for file in group.iloc[1:]]
    planned = photos[["file", "kind"]].assign(
        group_id=photos["file"].map(connected_ids(photos["file"], links, key=str)),
        visit_known=dated | useful,
    )
    kinds = sorted(set(planned["kind"]))
    for r in range(n_repeats):
        planned[f"fold_r{r}"] = stratified_group_folds(
            planned["kind"], planned["group_id"], n_folds, seed + r, classes=kinds, key=str
        )
    return planned


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write the folds for the photos of OralTriD.")
    parser.add_argument("--zip", required=True, help="the downloaded file")
    parser.add_argument("--config", default="configs/train/ulcers.yaml")
    parser.add_argument("--outside", default="configs/outside.yaml")
    parser.add_argument("--matches", default="reports/predictions/outside/oraltrid.csv")
    parser.add_argument("--out", default=None, help="overrides extra.splits_csv in the config")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    collection = load_config(args.outside)["outside"]["oraltrid"]
    check_zip(args.zip, collection["checksum"])
    with zipfile.ZipFile(args.zip) as archive:
        photos = list_photos(archive.namelist(), collection["photos"])
    matches = pd.read_csv(args.matches, keep_default_na=False)[["file", "group_id"]]
    photos = photos.merge(matches, on="file", validate="one_to_one")
    photos = photos.merge(read_clues(args.zip, photos["file"]), on="file")

    data = config["data"]
    planned = plan_folds(photos, data["n_folds"], data["n_repeats"], config["seed"])
    out = Path(args.out or config["extra"]["splits_csv"])
    out.parent.mkdir(parents=True, exist_ok=True)
    planned.to_csv(out, index=False, lineterminator="\n")

    table = planned.groupby("kind").agg(
        photos=("file", "size"), visit_known=("visit_known", "sum"), groups=("group_id", "nunique")
    )
    print(table.to_string())
    print("\nphotos per kind and fold in the first repeat:")
    print(pd.crosstab(planned["kind"], planned["fold_r0"]).to_string())
    print(f"\nwritten to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
