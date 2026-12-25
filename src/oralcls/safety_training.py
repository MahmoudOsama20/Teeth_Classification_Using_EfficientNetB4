"""Learn the checks of `oralcls.safety`, and set their limits.

    python -m oralcls.safety_training --data-root local_assets/Teeth_Dataset

It needs three collections on this computer: our own photos, the small copies of OralTriD with
their outlines (`oralcls.data.extra`, `oralcls.outlines`) and those of `oralcls.safety_photos`.

- The check for a sore learns from OralTriD, where every sore has an outline, and from the healthy
  mouths of CODE. Some of these get a sore of OralTriD, see `oralcls.transplant`. It never learns
  from our own photos, so they show how good it is with photos from elsewhere.
- The check for a mouth remembers all these photos of mouths and our own. It also remembers photos
  without a mouth: the things of Caltech-101 and the skin of ISIC.
- The check for sharpness has nothing to learn.

Every photo gets its scores from checks that didn't learn from the same person. They are saved in
`reports/predictions/safety/learned.csv`, and the limits come from them:

- mouth: 99% of our own photos reach it.
- sharpness: halfway between very blurry photos and the same photos as they are.
- sore: at least 90% of our own photos of every disease reach it.
- sure: the lowest one with which 80% of the first answers for our own photos are right.

No photo of the test is used here. Needs torch and timm (the `train` extra).
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Iterable, Sequence
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from oralcls.confidence import top_answers
from oralcls.config import load_config
from oralcls.safety import (
    Knowledge,
    describe,
    like_a_mouth,
    like_a_sore,
    mean_of_hottest,
    sharpness,
)

if TYPE_CHECKING:
    from torch import nn

BATCH = 16
MOUTHS, OTHERS = ("own", "oraltrid", "code"), ("caltech", "isic")
FOLDS = 5


# --- the limits -------------------------------------------------------------------------------


def highest_limit(groups: Iterable[np.ndarray], share: float, step: float) -> float:
    """The highest limit that this share of every group reaches, rounded down to a `step`."""
    lowest = min(np.quantile(group, 1 - share, method="lower") for group in groups)
    return round(float(np.floor(lowest / step + 1e-9) * step), 6)


def halfway(low: np.ndarray, high: np.ndarray) -> float:
    """Between two groups that hardly overlap: the middle of the 1% of each that are the closest."""
    return round(float(np.quantile(low, 0.99) + np.quantile(high, 0.01)) / 2, 2)


def sure_enough(run: pd.DataFrame, right: float) -> float:
    """The lowest limit for the first answer of the model with which this share of them is right."""
    answers = top_answers(run)
    for limit in np.round(np.arange(0, 1, 0.001), 3):
        if answers["right"][answers["sure"] >= limit].mean() >= right:
            return float(limit)
    raise ValueError(f"The model is never sure enough to be right in {right:.0%} of the cases")


def set_limits(learned: pd.DataFrame, run: pd.DataFrame, share: dict) -> dict[str, float]:
    """The limits of all checks. `run` has the answers of the app's model for our own photos."""
    own = learned[learned["collection"] == "own"]
    mouths = learned[learned["collection"].isin(MOUTHS)]
    return {
        "mouth": highest_limit([own["mouth"]], share["mouth"], 0.001),
        "sharpness": halfway(mouths["sharpness_blurred"], mouths["sharpness"]),
        "sore": highest_limit(
            [part["sore"] for _, part in own.groupby("kind")], share["sore"], 0.01
        ),
        "sure": sure_enough(run, share["sure"]),
    }


# --- learning ---------------------------------------------------------------------------------


def sample(
    pieces: np.ndarray, sores: np.ndarray, count: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Up to `count` pieces with a sore and as many without one from every photo.

    `sores` marks the pieces with a sore, shape (photos, pieces). Also gives the photo of each.
    """
    photo, place = [], []
    for number, marked in enumerate(sores):
        for some in (np.flatnonzero(marked), np.flatnonzero(~marked)):
            chosen = rng.permutation(some)[:count]
            place.append(chosen)
            photo.append(np.full(len(chosen), number))
    photo, place = np.concatenate(photo), np.concatenate(place)
    return pieces[photo, place], sores[photo, place], photo


def learn_sores(pieces: np.ndarray, sores: np.ndarray, C: float) -> np.ndarray:
    """The row of weights for `oralcls.safety.like_a_sore`, by a logistic regression."""
    from oralcls.data.audit import linear_model

    scaler, model = linear_model(C).fit(pieces, sores)
    weights = model.coef_[0] / scaler.scale_
    return np.r_[weights, model.intercept_[0] - weights @ scaler.mean_].astype(np.float32)


def mouth_scores(
    photos: dict[str, np.ndarray], tables: dict[str, pd.DataFrame], against: float
) -> None:
    """Add the scores of the check for a mouth to every table.

    `mouth` is without the photos of the same fold, and `mouth_elsewhere` without all photos of the
    same collection. The second one says how good the check is with photos from a new place.
    """
    learned = {name: (table["use"] != "try").to_numpy() for name, table in tables.items()}

    def known(names: Sequence[str], fold: int = -1, collection: str = "") -> np.ndarray:
        rows = [learned[name] & (tables[name]["fold"] != fold).to_numpy() for name in names]
        parts = zip(names, rows, strict=True)
        return np.concatenate([photos[name][some] for name, some in parts if name != collection])

    for name, table in tables.items():
        scores = np.empty(len(table))
        for fold in range(FOLDS):
            here = (table["fold"] == fold).to_numpy()
            rows = known(MOUTHS, fold), known(OTHERS, fold)
            scores[here] = like_a_mouth(photos[name][here], *rows, against)
        rows = known(MOUTHS, collection=name), known(OTHERS, collection=name)
        elsewhere = like_a_mouth(photos[name], *rows, against)
        tables[name] = table.assign(mouth=scores, mouth_elsewhere=elsewhere)


# --- the photos -------------------------------------------------------------------------------


def load_photos(config: dict) -> tuple[dict[str, pd.DataFrame], dict[str, list[np.ndarray]]]:
    """A table and the squashed photos of every collection.

    The column `use` says whether a check learns from a photo: `learn`, or `mouth` if only the
    check for a mouth does, or `try` if none does.
    """
    from oralcls.data.dedup import read_rgb

    options, seed = config["safety"], config["seed"]
    splits = pd.read_csv(config["data"]["splits_csv"], keep_default_na=False)
    own = splits[splits["use_for_scoring"]]
    extra = pd.read_csv(options["oraltrid"]["list"], keep_default_na=False)
    others = pd.read_csv(options["photos"], dtype=str, keep_default_na=False)
    others = others[others["use"] != "test"]
    people = others["person"].unique()  # or kinds of things
    folds = pd.Series(np.random.default_rng(seed).integers(0, FOLDS, len(people)), people)
    tables = {
        "own": pd.DataFrame({"photo": own["path"], "kind": own["label"], "fold": own["fold_r0"]}),
        "oraltrid": extra.rename(columns={"file": "photo", "fold_r0": "fold"}),
        **dict(list(others.assign(fold=others["person"].map(folds)).groupby("collection"))),
    }
    tables["own"]["use"], tables["oraltrid"]["use"] = "mouth", "learn"
    root, folder = Path(config["data"]["root"]), Path(options["folder"])
    small = Path(options["oraltrid"]["photos"])
    files = {name: [folder / f"{p}.png" for p in table["photo"]] for name, table in tables.items()}
    files["own"] = [root / path for path in tables["own"]["photo"]]
    files["oraltrid"] = [
        small / f"{PurePosixPath(p).stem}.jpg" for p in tables["oraltrid"]["photo"]
    ]
    columns = ["photo", "kind", "use", "fold"]
    tables = {name: table[columns].reset_index(drop=True) for name, table in tables.items()}
    return tables, {name: [read_rgb(file) for file in some] for name, some in files.items()}


def make_twins(
    healthy: list[np.ndarray],
    healthy_folds: np.ndarray,
    photos: list[np.ndarray],
    folds: np.ndarray,
    sores: list[np.ndarray],
    times: int,
    seed: int,
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    """The twins of all healthy photos, their sores and their folds. See `oralcls.transplant`.

    The sore of a twin comes from a photo of the same fold, so both are left out together.
    """
    from oralcls.transplant import twins

    rng, result = np.random.default_rng(seed), []
    for _ in range(times):
        for image, fold in zip(healthy, healthy_folds, strict=True):
            some = np.flatnonzero(folds == fold)
            pair = twins(image, [photos[i] for i in some], [sores[i] for i in some], rng)
            result += [(twin, sore, fold) for twin, sore in pair]
    images, places, places_folds = zip(*result, strict=True)
    return list(images), list(places), np.array(places_folds)


def numbers_of(
    body: nn.Module, images: Sequence[np.ndarray], options: dict, title: str
) -> tuple[np.ndarray, np.ndarray]:
    """The numbers of any number of photos and of their pieces. Half precision saves memory."""
    photos, pieces, begin = [], [], time.perf_counter()
    for start in range(0, len(images), BATCH):
        some = images[start : start + BATCH]
        photo, piece = describe(body, some, options["image_size"], options["blocks"])
        photos.append(photo)
        pieces.append(piece.astype(np.float16))
    print(f"{title}: {len(images)} photos, {time.perf_counter() - begin:.0f} s", flush=True)
    return np.concatenate(photos), np.concatenate(pieces)


def pieces_to_learn(
    body: nn.Module,
    tables: dict[str, pd.DataFrame],
    images: dict[str, list[np.ndarray]],
    options: dict,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pieces of OralTriD, of the healthy mouths and of their twins: their numbers, whether they
    show a sore, and their folds."""
    from oralcls.data.changes import compress
    from oralcls.outlines import touched
    from oralcls.transplant import sore_of

    outlines = json.loads(Path(options["oraltrid"]["outlines"]).read_text(encoding="utf-8"))
    sores = [sore_of(outlines[photo]["outlines"]) for photo in tables["oraltrid"]["photo"]]
    folds = tables["oraltrid"]["fold"].to_numpy()
    healthy = np.flatnonzero(tables["code"]["use"] == "learn")
    mouths, mouth_folds = (
        [images["code"][i] for i in healthy],
        tables["code"]["fold"].to_numpy()[healthy],
    )
    twins, twin_sores, twin_folds = make_twins(
        mouths, mouth_folds, images["oraltrid"], folds, sores, options["twins"], seed
    )
    # The photos of OralTriD were JPEG files. The check must not learn the traces of that.
    twins, mouths = ([compress(image, 75) for image in some] for some in (twins, mouths))
    photos = [*images["oraltrid"], *mouths, *twins]
    places = [*sores, *([np.zeros_like(sores[0])] * len(mouths)), *twin_sores]
    folds = np.concatenate([folds, mouth_folds, twin_folds])

    rng, parts, grid = np.random.default_rng(seed), [], body.patch_embed.grid_size
    for start in range(0, len(photos), 200):  # all pieces of all photos would need 2 GB
        some = slice(start, start + 200)
        _, numbers = numbers_of(body, photos[some], options, f"to learn from, from {start}")
        marked = np.stack([touched(place, *grid).ravel() for place in places[some]])
        numbers, is_sore, photo = sample(numbers, marked, options["pieces_per_photo"], rng)
        parts.append((numbers.astype(np.float32), is_sore, folds[some][photo]))
    return tuple(np.concatenate(part) for part in zip(*parts, strict=True))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Learn the checks of the app, set their limits.")
    parser.add_argument("--config", default="configs/safety.yaml")
    parser.add_argument("--data-root", default=None, help="overrides data.root in the config")
    parser.add_argument("--out", default="outputs/safety/checks.npz")
    parser.add_argument("--scores", default="reports/predictions/safety/learned.csv")
    args = parser.parse_args(argv)

    from oralcls.data.changes import CHANGES
    from oralcls.models.pretrained import load_body
    from oralcls.report import load_picked

    config = load_config(args.config)
    config["data"]["root"] = args.data_root or config["data"]["root"]
    options = config["safety"]
    body = load_body(options["network"], options["image_size"]).eval().requires_grad_(False)
    tables, images = load_photos(config)

    photos, pieces = {}, {}
    for name, some in images.items():
        photos[name], pieces[name] = numbers_of(body, some, options, name)
    mouth_scores(photos, tables, options["against"])

    numbers, is_sore, folds = pieces_to_learn(body, tables, images, options, config["seed"])
    print(f"{len(numbers)} pieces to learn from, {is_sore.mean():.0%} with a sore", flush=True)
    row = learn_sores(numbers, is_sore, options["C"])
    without = [
        learn_sores(numbers[folds != fold], is_sore[folds != fold], options["C"])
        for fold in range(FOLDS)
    ]
    for name in MOUTHS:
        blurred = [CHANGES["blur_strong"](image) for image in images[name]]
        table = tables[name].assign(
            sharpness=[sharpness(image) for image in images[name]],
            sharpness_blurred=[sharpness(image) for image in blurred],
        )
        for fold in range(FOLDS):
            here = np.flatnonzero(table["fold"] == fold)
            learned = row if name == "own" else without[fold]  # it knows nothing of our own photos
            maps = like_a_sore(pieces[name][here].astype(np.float32), learned)
            table.loc[here, "sore"] = mean_of_hottest(maps, options["hottest"])
        tables[name] = table

    table = pd.concat([part.assign(collection=name) for name, part in tables.items()])
    columns = ["collection", *(c for c in table if c != "collection")]
    file = Path(args.scores)
    file.parent.mkdir(parents=True, exist_ok=True)
    table[columns].to_csv(file, index=False, float_format="%.4f", lineterminator="\n")
    print(f"{len(table)} photos written to {file}")

    def known(names: Sequence[str]) -> np.ndarray:
        return np.concatenate([photos[n][(tables[n]["use"] != "try").to_numpy()] for n in names])

    Knowledge(
        network=options["network"],
        image_size=options["image_size"],
        blocks=tuple(options["blocks"]),
        hottest=options["hottest"],
        against=options["against"],
        mouths=known(MOUTHS),
        others=known(OTHERS),
        sore=row,
    ).save(args.out)
    print(f"what the checks learned is in {args.out}")

    splits = pd.read_csv(config["data"]["splits_csv"], keep_default_na=False)
    run = load_picked(config["app"], splits)
    print("the limits for configs/app.yaml:")
    for name, limit in set_limits(pd.read_csv(file), run, options["share"]).items():
        print(f"    {name}: {limit:g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
