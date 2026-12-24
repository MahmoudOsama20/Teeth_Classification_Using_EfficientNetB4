"""Ask the app's model about photos from other sources.

    python -m oralcls.outside oraltrid --zip OralTriD.zip --model outputs/evaluation/app

`configs/outside.yaml` describes the collections. The photos stay in their zip file. Only the
answers are saved, to `reports/predictions/outside/<collection>.csv`, and `oralcls.evaluation` turns
them into scores.

A part of our own photos comes from websites, so an outside photo may be one that the model learned
from. Such photos are found with the local features of Phase 1 and named in the column `twin`, so
that they don't count. If the model also learned from another collection, `--learned` takes the
folder with those photos. Photos of one collection that match each other share a `group_id`.

Needs torch and timm (the `train` extra).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import threading
import zipfile
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from fnmatch import fnmatchcase
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from oralcls.config import load_config
from oralcls.data.dedup import count_inliers, images_to_compare, read_rgb, sift_features
from oralcls.data.index import check_files
from oralcls.data.splits import connected_ids
from oralcls.data.transforms import eval_transform, squash
from oralcls.metrics import PROBABILITY_COLUMNS
from oralcls.probe import photo_features

ENDINGS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")


def check_zip(path: str | Path, checksum: str | None) -> None:
    """Raise an error if this is not the file that the test was planned for."""
    if checksum is None:
        raise ValueError(f"The config has no checksum for {path} yet")
    kind, expected = checksum.split(":")
    with open(path, "rb") as file:
        found = hashlib.new(kind)
        while block := file.read(1 << 22):
            found.update(block)
    if found.hexdigest() != expected:
        raise ValueError(f"{path} is damaged or another version, its {kind} is not {expected}")


def list_photos(names: Sequence[str], kinds: dict[str, str]) -> pd.DataFrame:
    """The photos in a zip file with their kind. Every photo has to be of exactly one kind."""
    rows = []
    for name in sorted(names):
        if not name.lower().endswith(ENDINGS) or name.startswith("__MACOSX"):
            continue
        fits = [kind for kind, pattern in kinds.items() if fnmatchcase(name, pattern)]
        if len(fits) != 1:
            raise ValueError(f"{name} fits {len(fits)} kinds of photos instead of one")
        rows.append({"file": name, "kind": fits[0]})
    photos = pd.DataFrame(rows, columns=["file", "kind"])
    if missing := set(kinds) - set(photos["kind"]):
        raise ValueError(f"No photos of these kinds: {sorted(missing)}")
    return photos


def list_from_tables(
    archive: zipfile.ZipFile, tables: dict[str, str], kinds: dict[str, str]
) -> pd.DataFrame:
    """The photos of a collection that keeps their kinds in Excel tables, one table per folder.

    A row holds the number of the person, the name of the photo and a 1 in the column of its kind.
    `kinds` says which column that is.
    """
    parts = []
    for folder, table in tables.items():
        rows = pd.read_excel(io.BytesIO(archive.read(table)), dtype=str)
        rows = rows.rename(columns=str.strip)
        marks = rows[list(kinds.values())].set_axis(list(kinds), axis=1) == "1"
        if (marks.sum(axis=1) != 1).any():
            raise ValueError(f"{table}: not every photo has exactly one kind")
        file = folder + "/" + rows["Image Number"] + ".png"
        person = folder + "/" + rows["Patient ID"]
        parts.append(pd.DataFrame({"file": file, "kind": marks.idxmax(axis=1), "person": person}))
    photos = pd.concat(parts).sort_values("file", ignore_index=True)
    there = [n for n in archive.namelist() if n.startswith(tuple(f"{f}/" for f in tables))]
    if sorted(n for n in there if not n.endswith("/")) != photos["file"].tolist():
        raise ValueError("The tables don't list exactly the photos that are in the folders")
    return photos


def read_photos(
    path: str | Path, files: Sequence[str], workers: int = 4
) -> list[np.ndarray | None]:
    """The photos, squashed like those of our own collection. None if a file is not an image."""

    one_at_a_time = threading.Lock()  # threads that share a zip file can disturb each other

    def read(name: str) -> np.ndarray | None:
        with one_at_a_time:
            data = np.frombuffer(archive.read(name), np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR) if len(data) else None
        return None if image is None else squash(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    with zipfile.ZipFile(path) as archive, ThreadPoolExecutor(workers) as pool:
        return list(pool.map(read, files))


# --- the same photo twice ---------------------------------------------------------------------


def nearest(features: np.ndarray, others: np.ndarray, count: int) -> np.ndarray:
    """Positions of the most similar rows of `others`, for every row of `features`."""
    a = features / np.linalg.norm(features, axis=1, keepdims=True)
    b = others / np.linalg.norm(others, axis=1, keepdims=True)
    return np.argsort(-(a @ b.T), axis=1, kind="stable")[:, :count]


def matching_points(
    images: Sequence[np.ndarray],
    others: Sequence[np.ndarray],
    near: np.ndarray,
    workers: int = 8,
) -> np.ndarray:
    """Agreeing local features between every image and its nearest others, also if mirrored."""
    cv2.setNumThreads(1)
    with threadpool_limits(1), ThreadPoolExecutor(workers) as pool:
        plain = list(pool.map(sift_features, images))
        mirrored = list(pool.map(lambda image: sift_features(image[:, ::-1].copy()), images))
        target = list(pool.map(sift_features, others))

        def compare(i: int) -> list[int]:
            return [
                max(count_inliers(plain[i], target[j]), count_inliers(mirrored[i], target[j]))
                for j in near[i]
            ]

        return np.array(list(pool.map(compare, range(len(images)))), dtype=int)


def mark_matches(
    photos: pd.DataFrame,
    images: Sequence[np.ndarray],
    own_names: Sequence[str],
    own_images: Sequence[np.ndarray],
    options: dict,
    device: str,
) -> pd.DataFrame:
    """Add the columns `twin` (a photo to learn from that shows the same, or empty) and `group_id`.

    If a collection says which photos are of the same `person`, they are one group too.
    """
    network, size = options["network"], options["image_size"]
    features = photo_features(images, network, size, device=device)
    own_features = photo_features(own_images, network, size, device=device)

    near = nearest(features, own_features, options["look_at"])
    points = matching_points(images, own_images, near)
    best = points.argmax(axis=1)
    rows = np.arange(len(images))
    same = points[rows, best] >= options["min_points"]
    names = np.asarray(own_names, dtype=object)[near[rows, best]]
    photos = photos.assign(twin=np.where(same, names, ""))

    near = nearest(features, features, options["look_at"] + 1)
    points = matching_points(images, images, near)
    files = photos["file"].tolist()
    pairs = [
        (files[i], files[j])
        for i, j_row, p_row in zip(rows, near, points, strict=True)
        for j, p in zip(j_row, p_row, strict=True)
        if i != j and p >= options["min_points"]
    ]
    if "person" in photos:
        for _, group in photos.groupby("person")["file"]:
            pairs += [(group.iloc[0], file) for file in group.iloc[1:]]
        photos = photos.drop(columns="person")
    return photos.assign(group_id=photos["file"].map(connected_ids(files, pairs, key=str)))


# --- all together -----------------------------------------------------------------------------


def ask_model(images: Sequence[np.ndarray], folder: str | Path, device: str) -> np.ndarray:
    """Class probabilities of the saved model, one row per squashed photo."""
    import torch

    from oralcls.models.pretrained import load_classifier
    from oralcls.train import predict

    model, about = load_classifier(folder)
    prepare = eval_transform(about["image_size"], normalize=False)

    def batches(size: int = 32) -> Iterator[tuple[torch.Tensor, None]]:
        for start in range(0, len(images), size):
            ready = [prepare(image=image)["image"] for image in images[start : start + size]]
            yield torch.from_numpy(np.stack(ready)).permute(0, 3, 1, 2), None

    return predict(model.to(device), batches(), torch.device(device), about["mirror"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ask the app's model about outside photos.")
    parser.add_argument("collection", help="a name from the `outside` section of the config")
    parser.add_argument("--zip", required=True, help="the downloaded file of the collection")
    parser.add_argument("--model", required=True, help="folder with the saved model")
    parser.add_argument("--config", default="configs/outside.yaml")
    parser.add_argument("--data-root", default=None, help="overrides data.root in the config")
    parser.add_argument("--learned", default=None, help="folder with other photos it learned from")
    parser.add_argument("--out", default=None, help="folder for the answers")
    parser.add_argument("--device", default="cpu", help="e.g. cuda")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    root = Path(args.data_root or config["data"]["root"])
    splits = pd.read_csv(config["data"]["splits_csv"], keep_default_na=False)
    check_files(root, splits)
    own = images_to_compare(splits)
    names, own_images = own["source_id"].tolist(), [read_rgb(root / path) for path in own["path"]]
    if args.learned:
        others = sorted(Path(args.learned).glob("*.jpg"))
        if not others:
            raise ValueError(f"No JPEG files in {args.learned}")
        names += [file.stem for file in others]
        own_images += [read_rgb(file) for file in others]

    collection = config["outside"][args.collection]
    check_zip(args.zip, collection["checksum"])
    with zipfile.ZipFile(args.zip) as archive:
        if "tables" in collection:
            photos = list_from_tables(archive, collection["tables"], collection["photos"])
        else:
            photos = list_photos(archive.namelist(), collection["photos"])
    print(f"{collection['title']}: {photos['kind'].value_counts().to_dict()}", flush=True)

    images = read_photos(args.zip, photos["file"])
    readable = np.array([image is not None for image in images])
    if not readable.all():
        print(f"Not an image, left out: {photos['file'][~readable].tolist()}")
    photos = photos[readable].reset_index(drop=True)
    images = [image for image in images if image is not None]
    chances = ask_model(images, args.model, args.device)
    photos = mark_matches(photos, images, names, own_images, config["match"], args.device)
    left = photos[photos["twin"] == ""]
    print(
        f"{len(photos) - len(left)} of {len(photos)} photos are also among the {len(names)} to "
        f"learn from. The others show {left['group_id'].nunique()} different things."
    )
    photos[list(PROBABILITY_COLUMNS)] = chances
    photos.insert(0, "collection", args.collection)

    out = Path(args.out or "reports/predictions/outside")
    out.mkdir(parents=True, exist_ok=True)
    file = out / f"{args.collection}.csv"
    photos.to_csv(file, index=False, float_format="%.5f", lineterminator="\n")
    print(f"written to {file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
