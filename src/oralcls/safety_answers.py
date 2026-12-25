"""Ask the checks and the model of the app about the photos of the test.

    python -m oralcls.safety_answers smart_om --data-root local_assets/Teeth_Dataset

There are five collections. No check has learned from any of them.

- `smart_om`: healthy and sick mouths from India, photographed with phones.
- `autooral`: ulcers from China. It also has a drawing of every sore. Needs `--zip`.
- `bmiocd`: cancer and other photos from Bangladesh. Needs `--zip`.
- `caltech` and `isic`: photos without a mouth. The first has things, animals and faces, the second
  close-ups of skin.

Each writes one file to `reports/predictions/safety/`, with one row per photo: its scores in the
checks, the sharpness of a very blurry copy, and the probabilities of the 7 classes. For `autooral`
and `bmiocd` these are the answers that were saved in Phase 5. If a photo of a mouth shows the same
as one that the model or a check has learned from, the column `twin` names it, so that it doesn't
count. `oralcls.safety_rules` turns the files into scores.

Needs torch and timm (the `train` extra).
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

from oralcls.config import load_config
from oralcls.data.changes import CHANGES
from oralcls.data.dedup import images_to_compare, read_rgb
from oralcls.evaluation import load_outside
from oralcls.metrics import PROBABILITY_COLUMNS
from oralcls.outlines import read_masks
from oralcls.outside import ask_model, check_zip, mark_matches, read_photos
from oralcls.safety import Screener, sharpness

BATCH = 16
SAVED = ("autooral", "bmiocd")  # the model was asked about these before
MOUTHS = ("smart_om", *SAVED)


def score_photos(
    screener: Screener, images: Sequence[np.ndarray], title: str = ""
) -> tuple[pd.DataFrame, np.ndarray]:
    """The scores of any number of squashed photos, and how much their pieces look like a sore."""
    tables, maps, begin = [], [], time.perf_counter()
    for start in range(0, len(images), BATCH):
        scores, pieces = screener.scores(images[start : start + BATCH])
        tables.append(pd.DataFrame(scores))
        maps.append(pieces)
        if title and (start // BATCH) % 10 == 9:
            minutes = (time.perf_counter() - begin) / 60
            print(f"{title}: {start + BATCH} of {len(images)}, {minutes:.1f} minutes", flush=True)
    table = pd.concat(tables, ignore_index=True)
    blurred = [sharpness(CHANGES["blur_strong"](image)) for image in images]
    table.insert(2, "sharpness_blurred", blurred)
    return table, np.concatenate(maps)


def on_the_sore(maps: np.ndarray, sores: np.ndarray) -> pd.DataFrame:
    """Whether the piece that looks most like a sore is on one, and how much of a photo sores are.

    The second number says how often a piece that is picked blindly would be on the sore.
    """
    flat = sores.reshape(len(sores), -1)
    best = maps.argmax(axis=1)
    return pd.DataFrame(
        {"on_sore": flat[np.arange(len(flat)), best].astype(int), "covered": flat.mean(axis=1)}
    )


def known_photos(config: dict) -> tuple[list[str], list[np.ndarray]]:
    """The names and the photos of all mouths that the model or a check has seen before."""
    options, root = config["safety"], Path(config["data"]["root"])
    own = images_to_compare(pd.read_csv(config["data"]["splits_csv"], keep_default_na=False))
    extra = pd.read_csv(options["oraltrid"]["list"], keep_default_na=False)["file"]
    other = pd.read_csv(options["photos"], dtype=str, keep_default_na=False)
    other = other["photo"][other["collection"] == "code"]
    files = [root / path for path in own["path"]]
    small = Path(options["oraltrid"]["photos"])
    files += [small / f"{PurePosixPath(file).stem}.jpg" for file in extra]
    files += [Path(options["folder"]) / f"{name}.png" for name in other]
    return [*own["source_id"], *extra, *other], [read_rgb(file) for file in files]


def load_photos(name: str, path: str | None, config: dict) -> tuple[pd.DataFrame, list[np.ndarray]]:
    """What is known about the photos of a collection, and the photos. `path` is its zip file."""
    if name in SAVED:
        check_zip(path, config["outside"][name]["checksum"])
        photos = load_outside(Path(config["app"]["predictions"]) / f"outside/{name}.csv")
        photos = photos.rename(columns={"path": "photo", "group_id": "person"})
        return photos.drop(columns="twin"), read_photos(path, photos["photo"].tolist())
    photos = pd.read_csv(config["safety"]["photos"], dtype=str, keep_default_na=False)
    photos = photos[(photos["collection"] == name) & (photos["use"] == "test")]
    folder = Path(config["safety"]["folder"])
    return photos.reset_index(drop=True), [read_rgb(folder / f"{p}.png") for p in photos["photo"]]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ask about the photos of the test.")
    parser.add_argument("collection", choices=(*MOUTHS, "caltech", "isic"))
    parser.add_argument("--zip", default=None, help="the downloaded file of autooral or bmiocd")
    parser.add_argument("--model", default="outputs/ulcers/app", help="folder with the model")
    parser.add_argument("--checks", default="outputs/safety/checks.npz", help="what they learned")
    parser.add_argument("--config", default="configs/safety.yaml")
    parser.add_argument("--data-root", default=None, help="overrides data.root in the config")
    parser.add_argument("--out", default="reports/predictions/safety")
    args = parser.parse_args(argv)

    config, name = load_config(args.config), args.collection
    config["data"]["root"] = args.data_root or config["data"]["root"]
    if name in SAVED and args.zip is None:
        parser.error(f"{name} needs --zip")
    photos, images = load_photos(name, args.zip, config)
    table = photos[["photo", "kind"]].assign(group_id=photos["person"], twin="")
    if name in MOUTHS:
        people = photos[["photo", "person"]].rename(columns={"photo": "file"})
        found = mark_matches(people, images, *known_photos(config), config["match"], "cpu")
        table = table.assign(group_id=found["group_id"], twin=found["twin"])
        print(f"{name}: {(table['twin'] != '').sum()} of {len(table)} photos are known", flush=True)

    screener = Screener.load(args.model, args.checks, config["app"])
    scores, maps = score_photos(screener, images, name)
    table = table.join(scores)
    if name == "autooral":
        grid = screener.body.patch_embed.grid_size
        table = table.join(on_the_sore(maps, read_masks(args.zip, photos["photo"], *grid)))
    chances = list(PROBABILITY_COLUMNS)
    known = name in SAVED
    table[chances] = photos[chances] if known else ask_model(images, args.model, "cpu")
    file = Path(args.out) / f"{name}.csv"
    file.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(file, index=False, float_format="%.5f", lineterminator="\n")
    print(
        f"{len(table)} photos of {table['group_id'].nunique()} people or things written to {file}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
