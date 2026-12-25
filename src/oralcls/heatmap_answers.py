"""Ask the models what the tests of the heatmaps need to know.

    python -m oralcls.heatmap_answers fifths --bmiocd "Dataset 1.zip"

There are seven parts. Each writes one file to `reports/predictions/heatmaps/`, and
`oralcls.heatmap_rules` turns them into scores. `configs/heatmap.yaml` has the settings.

- `fifths`: how sure the model still is of its answer without the hottest fifth of a photo. To
  compare: without the hottest fifth of the heatmaps of other people, and without a random fifth.
- `shuffled`: how much a heatmap agrees with that of a network whose numbers were shuffled.
- `places`: how much the answers change if the place of a sore is left out, in the photo with the
  sore and in a photo of somebody else who has no sore there.
- `points`: whether the hottest piece of a heatmap is on the sore.
- `autooral` and `oraltrid`: the answers with and without the sore. The app's model learned from
  many photos of OralTriD, so there it is only asked about the others.
- `bmiocd`: whether the app's model uses the place where the earlier one sees cancer.

The answer is the one that the app gives: cancer if its alarm goes off, else the likeliest class.
The first two parts use one photo of every person of Autooral and BMIOCD. `places`, `points` and
`autooral` use all photos of Autooral.

Needs torch and timm (the `train` extra).
"""

from __future__ import annotations

import argparse
import copy
import time
from collections.abc import Callable, Sequence
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
import torch

from oralcls.config import load_config
from oralcls.constants import MALIGNANT_INDICES, NUM_CLASSES
from oralcls.data.dedup import read_rgb
from oralcls.evaluation import load_outside
from oralcls.heatmap import (
    FAST,
    WAYS,
    answer_of,
    answers,
    grid_of,
    heatmaps,
    hottest,
    prepare,
)
from oralcls.heatmap_rules import cancer_mouths
from oralcls.metrics import PROBABILITY_COLUMNS
from oralcls.models.pretrained import PretrainedClassifier, load_classifier
from oralcls.outlines import load_outlines, read_masks
from oralcls.outside import check_zip, read_photos

Photos = Sequence[np.ndarray]  # squashed RGB
Classes = Sequence[Sequence[int]]  # one or more classes for every photo
BATCH = 32


def ask(
    model: PretrainedClassifier, photos: Photos, hidden: np.ndarray | None = None, title: str = ""
) -> np.ndarray:
    """The answers for any number of photos, maybe without the `hidden` pieces of each.

    Only photos that hide equally many pieces can be asked about together.
    """
    size = model.body.patch_embed.img_size[0]
    count = np.zeros(len(photos), int) if hidden is None else hidden.sum(axis=(1, 2))
    batches = []
    for number in np.unique(count):
        rows = np.flatnonzero(count == number)
        batches += [rows[start : start + BATCH] for start in range(0, len(rows), BATCH)]
    chances, begin = np.zeros((len(photos), NUM_CLASSES)), time.perf_counter()
    for done, rows in enumerate(batches, start=1):
        part = None if hidden is None else torch.from_numpy(hidden[rows])
        chances[rows] = answers(model, prepare([photos[i] for i in rows], size), part).numpy()
        if title and (done % 25 == 0 or done == len(batches)):
            minutes = (time.perf_counter() - begin) / 60
            print(f"{title}: {done} of {len(batches)} batches, {minutes:.1f} minutes", flush=True)
    return chances


def draw_maps(
    model: PretrainedClassifier, photos: Photos, classes: Classes, way: str
) -> torch.Tensor:
    """The heatmaps for any number of photos."""
    size, maps = model.body.patch_embed.img_size[0], []
    for start in range(0, len(photos), BATCH):
        some = slice(start, start + BATCH)
        maps.append(heatmaps(model, prepare(photos[some], size), classes[some], way))
        if way == "hiding":
            print(f"{way}: {min(start + BATCH, len(photos))} of {len(photos)}", flush=True)
    return torch.cat(maps)


def sure_of(chances: np.ndarray, classes: Classes) -> np.ndarray:
    """How likely the model finds the classes of every photo together."""
    return np.array([row[list(c)].sum() for row, c in zip(chances, classes, strict=True)])


def draw_others(people: np.ndarray, number: int, rng: np.random.Generator) -> np.ndarray:
    """For every photo, the positions of `number` photos of other people."""
    return np.stack(
        [rng.choice(np.flatnonzero(people != p), number, replace=False) for p in people]
    )


# --- can the heatmap be trusted ---------------------------------------------------------------


def fifths(
    model: PretrainedClassifier,
    photos: Photos,
    people: np.ndarray,
    limit: float,
    options: dict,
    seed: int,
) -> pd.DataFrame:
    """One row per photo and way: how sure the model is of its answer, as it is and without parts.

    The photos stand for people, so nobody may be there twice. `limit` is that of the cancer alarm.
    """
    rng, share, n = np.random.default_rng(seed), options["hottest"], options["others"]
    chances = ask(model, photos)
    classes = [answer_of(row, limit) for row in chances]
    others = draw_others(people, n, rng)
    random = hottest(torch.from_numpy(rng.random((len(photos) * n, *grid_of(model)))), share)

    def left(hidden: np.ndarray, title: str) -> np.ndarray:
        """How sure the model still is, for the same number of hidden parts of every photo."""
        times = len(hidden) // len(photos)
        rows = np.repeat(np.arange(len(photos)), times)
        after = ask(model, [photos[i] for i in rows], hidden, title)
        return sure_of(after, [classes[i] for i in rows]).reshape(len(photos), times)

    without_random = left(random.numpy(), "random fifths").mean(axis=1)
    parts = []
    for way in WAYS:
        hot = hottest(draw_maps(model, photos, classes, way), share).numpy()
        hidden = np.concatenate([hot[:, None], hot[others]], axis=1).reshape(-1, *grid_of(model))
        after = left(hidden, way)
        parts.append(
            pd.DataFrame(
                {
                    "photo": np.arange(len(photos)),
                    "way": way,
                    "sure": sure_of(chances, classes),
                    "own": after[:, 0],
                    "others": after[:, 1:].mean(axis=1),
                    "random": without_random,
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def shuffled(model: PretrainedClassifier, seed: int) -> PretrainedClassifier:
    """The same network, with the numbers of every layer in a random order."""
    order, copied = torch.Generator().manual_seed(seed), copy.deepcopy(model)
    with torch.no_grad():
        for weights in copied.parameters():
            flat = weights.flatten()
            weights.copy_(flat[torch.randperm(len(flat), generator=order)].view_as(weights))
    return copied


def rank_correlation(a: torch.Tensor, b: torch.Tensor) -> np.ndarray:
    """Whether two maps put the pieces in the same order (1), the opposite one (-1) or neither."""
    ranks = [m.flatten(1).argsort(dim=1).argsort(dim=1).double() for m in (a, b)]
    return torch.stack(
        [torch.corrcoef(torch.stack(pair))[0, 1] for pair in zip(*ranks, strict=True)]
    ).numpy()


def agreement(
    model: PretrainedClassifier, photos: Photos, limit: float, options: dict, seed: int
) -> pd.DataFrame:
    """One row per photo, way and network: how much its heatmap agrees with that of the model.

    `second answer` is no other network. It is the heatmap of the model for the likeliest class that
    is not in its answer.
    """
    chances = ask(model, photos)
    classes = [answer_of(row, limit) for row in chances]
    order = (-chances).argsort(axis=1).tolist()
    second = [
        next((c,) for c in row if c not in first) for row, first in zip(order, classes, strict=True)
    ]
    parts = []
    for way in FAST:
        maps = draw_maps(model, photos, classes, way)
        compared = {"second answer": draw_maps(model, photos, second, way)}
        for i in range(options["shuffled"]):
            other = shuffled(model, seed + i)
            compared[f"shuffled {i}"] = draw_maps(other, photos, classes, way)
        for name, other_maps in compared.items():
            table = {"photo": np.arange(len(photos)), "way": way, "compared": name}
            parts.append(pd.DataFrame({**table, "agreement": rank_correlation(maps, other_maps)}))
    return pd.concat(parts, ignore_index=True)


# --- does the sore count ----------------------------------------------------------------------


def draw_pairs(
    sores: np.ndarray, people: np.ndarray, partners: int, seed: int
) -> list[tuple[int, int]]:
    """Pairs of photos of two people whose sores don't touch the same piece.

    Every photo picks up to `partners` others. A pair that both picked is there once.
    """
    rng, flat = np.random.default_rng(seed), sores.reshape(len(sores), -1).astype(int)
    apart = flat @ flat.T == 0
    pairs = set()
    for i, person in enumerate(people):
        fits = np.flatnonzero(apart[i] & (people != person))
        for j in rng.choice(fits, min(partners, len(fits)), replace=False):
            pairs.add((min(i, int(j)), max(i, int(j))))
    return sorted(pairs)


def places(
    model: PretrainedClassifier, photos: Photos, sores: np.ndarray, pairs: list[tuple[int, int]]
) -> pd.DataFrame:
    """One row per pair: how much the answers of both photos change without the place of a sore.

    A change is half the sum of the seven differences, so 1 is the most. In `a_with` and `b_with`
    the place is that of the sore of the photo itself. In `a_free` it is the place of the sore of
    `b`, where `a` has none, and the other way round in `b_free`.
    """
    jobs = sorted({job for a, b in pairs for job in ((a, a), (b, b), (a, b), (b, a))})
    photo, place = np.array(jobs).T
    before = ask(model, photos)
    after = ask(model, [photos[i] for i in photo], sores[place], "places")
    change = dict(zip(jobs, np.abs(after - before[photo]).sum(axis=1) / 2, strict=True))
    rows = [
        {
            "a": a,
            "b": b,
            "a_with": change[a, a],
            "b_with": change[b, b],
            "a_free": change[a, b],
            "b_free": change[b, a],
        }
        for a, b in pairs
    ]
    return pd.DataFrame(rows)


def points(
    model: PretrainedClassifier,
    photos: Photos,
    sores: np.ndarray,
    people: np.ndarray,
    limit: float,
    options: dict,
    seed: int,
) -> pd.DataFrame:
    """One row per photo and way: is the hottest piece on the sore, and how often are the hottest
    pieces of other people's photos?"""
    others = draw_others(people, options["others"], np.random.default_rng(seed))
    classes = [answer_of(row, limit) for row in ask(model, photos)]
    flat, parts = sores.reshape(len(sores), -1), []
    for way in FAST:
        best = draw_maps(model, photos, classes, way).flatten(1).argmax(dim=1).numpy()
        rows = np.arange(len(photos))
        parts.append(
            pd.DataFrame(
                {
                    "photo": rows,
                    "way": way,
                    "own": flat[rows, best].astype(int),
                    "others": flat[rows[:, None], best[others]].mean(axis=1),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def same_place(
    earlier: PretrainedClassifier,
    model: PretrainedClassifier,
    photos: Photos,
    mouths: np.ndarray,
    classes: Classes,
    way: str,
    options: dict,
    seed: int,
) -> pd.DataFrame:
    """Whether the model uses the place where the earlier one sees cancer, one row per photo.

    `classes` is what the model says about every photo. `same_place` is the share of the hottest
    fifth that both heatmaps have in common. By chance that is a fifth. `sure` is how sure the model
    is of what it says. Then without the place where the earlier model sees cancer in this photo,
    and without the place where it does in other mouths.
    """
    size, cancer = options["hottest"], [tuple(MALIGNANT_INDICES)] * len(photos)
    there = hottest(draw_maps(earlier, photos, cancer, way), size).numpy()
    here = hottest(draw_maps(model, photos, classes, way), size).numpy()
    others = draw_others(mouths, options["others"], np.random.default_rng(seed))

    def sure(hidden: np.ndarray | None) -> np.ndarray:
        return sure_of(ask(model, photos, hidden), classes)

    return pd.DataFrame(
        {
            "photo": np.arange(len(photos)),
            "same_place": (there & here).sum(axis=(1, 2)) / here.sum(axis=(1, 2)),
            "sure": sure(None),
            "without": sure(there),
            "without_others": np.mean([sure(there[column]) for column in others.T], axis=0),
        }
    )


def with_and_without(
    model: PretrainedClassifier, photos: Photos, sores: np.ndarray, files: pd.DataFrame, title: str
) -> pd.DataFrame:
    """Two rows per photo: what the model says about it, and without the sore."""
    tables = []
    for sore, hidden in (("there", None), ("left out", sores)):
        chances = ask(model, photos, hidden, f"{title}, {sore}")
        chances = pd.DataFrame(chances, columns=PROBABILITY_COLUMNS, index=files.index)
        tables.append(pd.concat([files.assign(sore=sore), chances], axis=1))
    return pd.concat(tables)


# --- all together -----------------------------------------------------------------------------


def named(table: pd.DataFrame, files: Sequence[str], columns: Sequence[str]) -> pd.DataFrame:
    """The names of the photos instead of their positions."""
    names = np.asarray(files, dtype=object)
    return table.assign(**{column: names[table[column]] for column in columns})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ask the models for the tests of the heatmaps.")
    parts = ("fifths", "shuffled", "places", "points", "autooral", "oraltrid", "bmiocd")
    parser.add_argument("part", choices=parts)
    parser.add_argument("--autooral", default="local_assets/autooral/Autooral_dataset.zip")
    parser.add_argument("--bmiocd", default="Dataset 1.zip")
    parser.add_argument("--model", default="outputs/ulcers/app", help="the model of the app")
    parser.add_argument("--earlier", default="outputs/evaluation/app", help="the one before it")
    parser.add_argument("--config", default="configs/heatmap.yaml")
    parser.add_argument("--out", default="reports/predictions/heatmaps")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    options, seed = config["heatmap"], config["seed"]
    models = {}
    for name, folder in (("app", args.model), ("earlier", args.earlier)):
        models[name] = load_classifier(folder)[0]
    model, runs = models["app"], {n: config[n]["picked"] for n in models}
    limits = {name: config[name]["cancer_limit"] for name in models}
    zips = {"autooral": args.autooral, "bmiocd": args.bmiocd}
    saved = {
        name: {
            c: load_outside(Path(config[name]["predictions"]) / f"outside/{c}.csv") for c in zips
        }
        for name in models
    }

    def photos_of(collection: str, table: pd.DataFrame) -> Photos:
        """The photos of a collection. The model has to say the same about them as in Phase 5."""
        check_zip(zips[collection], config["outside"][collection]["checksum"])
        photos = read_photos(zips[collection], table["path"].tolist())
        first = table.iloc[:BATCH]
        if not np.allclose(ask(model, photos[:BATCH]), first[list(PROBABILITY_COLUMNS)], atol=0.01):
            raise RuntimeError(f"The answers for {collection} are not those of Phase 5")
        return photos

    def for_both(ask_one: Callable[[str], pd.DataFrame]) -> pd.DataFrame:
        return pd.concat([ask_one(name).assign(run=runs[name]) for name in models])

    if args.part in ("fifths", "shuffled"):
        photos, tables = [], []
        for name in zips:
            one = saved["app"][name].groupby("group_id").sample(1, random_state=seed)
            photos += photos_of(name, one)
            tables.append(one)
        chosen = pd.concat(tables, ignore_index=True)
        print(f"one photo of each of {len(chosen)} people", flush=True)
        if args.part == "fifths":
            people = chosen["group_id"].to_numpy()
            table = fifths(model, photos, people, limits["app"], options, seed)
        else:
            table = agreement(model, photos, limits["app"], options, seed)
        table = named(table, chosen["path"], ["photo"])
    elif args.part in ("places", "points", "autooral"):
        files = saved["app"]["autooral"]
        photos, people = photos_of("autooral", files), files["group_id"].to_numpy()
        sores = read_masks(args.autooral, files["path"], *grid_of(model))
        if args.part == "places":
            pairs = draw_pairs(sores, people, options["partners"], seed)
            used = len({i for pair in pairs for i in pair})
            print(f"{len(pairs)} pairs of {used} of the {len(files)} photos", flush=True)
            table = for_both(lambda name: places(models[name], photos, sores, pairs))
            table = named(table, files["path"], ["a", "b"])
        elif args.part == "autooral":
            about = files[["path", "kind"]].rename(columns={"path": "file"})
            table = for_both(
                lambda name: with_and_without(models[name], photos, sores, about, name)
            )
        else:
            table = for_both(
                lambda name: points(
                    models[name], photos, sores, people, limits[name], options, seed
                )
            )
            table = named(table, files["path"], ["photo"])
    elif args.part == "oraltrid":
        there = options["oraltrid"]
        files = pd.read_csv(there["list"], keep_default_na=False)[["file", "kind"]]
        names = [f"{PurePosixPath(file).stem}.jpg" for file in files["file"]]
        photos = [read_rgb(Path(there["photos"]) / name) for name in names]
        sores = load_outlines(there["outlines"], files["file"], *grid_of(model))
        new = np.flatnonzero(files["kind"].isin(there["new_to_both"]))
        tables = []
        for name, rows in (("earlier", np.arange(len(files))), ("app", new)):
            some = [photos[i] for i in rows]
            part = with_and_without(models[name], some, sores[rows], files.iloc[rows], name)
            tables.append(part.assign(run=runs[name]))
        table = pd.concat(tables)
    else:
        if config["app"]["heatmap"] is None:
            raise SystemExit("First choose app.heatmap in configs/app.yaml by the first two rules")
        mouths = cancer_mouths(saved["earlier"]["bmiocd"], saved["app"]["bmiocd"], config)
        files = saved["app"]["bmiocd"].merge(mouths, on="group_id")
        cancer = tuple(MALIGNANT_INDICES)
        table = same_place(
            models["earlier"],
            model,
            photos_of("bmiocd", files),
            files["group_id"].to_numpy(),
            [cancer if m.alarm_app else (m.first_answer,) for m in files.itertuples()],
            config["app"]["heatmap"],
            options,
            seed,
        )
        table = named(table, files["path"], ["photo"]).assign(group_id=files["group_id"])

    out = Path(args.out) / f"{args.part}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    first = [c for c in ("run", "photo", "a", "b", "file") if c in table]
    table = table[first + [c for c in table if c not in first]]
    table.to_csv(out, index=False, float_format="%.4f", lineterminator="\n")
    print(f"{len(table)} rows written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
