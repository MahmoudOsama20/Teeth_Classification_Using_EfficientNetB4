"""Find source IDs that show the same photo, or the same person in the same shoot.

    python -m oralcls.data.dedup --data-root local_assets/Teeth_Dataset

Two independent scores are computed for every pair of source IDs, each also with one image mirrored:

- `sift`: local features that agree on one affine transform (RANSAC inliers). It survives crops,
  colour changes and stretching, so it finds copies of the same photo.
- `dino`: DINOv2 patches that match both ways and agree on one affine transform, out of 256. It also
  finds another shot of the same mouth, where few exact features line up.

Neither score separates "same" from "different" without errors, so this module only writes a ranked
list of candidates. The decisions are in `splits/pair_review.csv`.
"""

from __future__ import annotations

import argparse
import itertools
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from oralcls.config import load_config
from oralcls.data.index import source_key

DINO_MODEL = "vit_small_patch14_dinov2.lvd142m"
MIN_MATCHES = 5

Features = tuple[np.ndarray, np.ndarray]  # keypoint positions (n, 2), RootSIFT descriptors (n, 128)


def read_rgb(path: str | Path) -> np.ndarray:
    """Read an image as RGB uint8. Goes through a buffer because OpenCV can't open all paths."""
    image = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def images_to_compare(index: pd.DataFrame) -> pd.DataFrame:
    """Every distinct original, plus all augmented copies of the IDs that have no original."""
    originals = index[index["is_original"]].drop_duplicates(["source_id", "file_hash"])
    orphans = index[~index["source_id"].isin(originals["source_id"])]
    return pd.concat([originals, orphans], ignore_index=True)[["path", "source_id"]]


# --- local features ---------------------------------------------------------------------------


def sift_features(image: np.ndarray, max_features: int = 500) -> Features:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    sift = cv2.SIFT_create(nfeatures=max_features, contrastThreshold=0.02)
    keypoints, desc = sift.detectAndCompute(gray, None)
    if desc is None:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
    points = np.float32([k.pt for k in keypoints])
    return points, np.sqrt(desc / (desc.sum(axis=1, keepdims=True) + 1e-7)).astype(np.float32)


def count_inliers(a: Features, b: Features, ratio: float = 0.8) -> int:
    """Number of distinct points in `a` that map onto `b` under one plausible affine transform."""
    (points_a, desc_a), (points_b, desc_b) = a, b
    if min(len(points_a), len(points_b)) < MIN_MATCHES:
        return 0
    similarity = desc_a @ desc_b.T
    rows = np.arange(len(similarity))
    best = similarity.argmax(axis=1)
    first = similarity[rows, best].copy()
    similarity[rows, best] = -1
    second = similarity.max(axis=1)
    # Lowe's ratio test on squared distances; descriptors have unit length.
    keep = (1 - first) < ratio**2 * np.maximum(1 - second, 1e-9)
    source, target = rows[keep], best[keep]
    _, unique = np.unique(target, return_index=True)
    source, target = source[unique], target[unique]
    if len(source) < MIN_MATCHES:
        return 0
    matrix, mask = cv2.estimateAffine2D(
        points_a[source], points_b[target], method=cv2.RANSAC, ransacReprojThreshold=4.0
    )
    if matrix is None:
        return 0
    large, small = np.linalg.svd(matrix[:, :2], compute_uv=False)
    if small < 0.2 or large > 5 or large / small > 2.5:  # not a crop, zoom or stretch
        return 0
    inliers = points_a[source][mask[:, 0] == 1]
    return len(np.unique(inliers.round(), axis=0))


def sift_scores(images: Sequence[np.ndarray], workers: int = 8) -> np.ndarray:
    """Symmetric matrix of inlier counts, using the better of plain and mirrored."""
    n = len(images)
    # The pool below is the parallelism, so keep OpenCV and BLAS single-threaded.
    cv2.setNumThreads(1)
    with threadpool_limits(1), ThreadPoolExecutor(workers) as pool:
        plain = list(pool.map(sift_features, images))
        mirrored = list(pool.map(lambda im: sift_features(im[:, ::-1].copy()), images))

        def score_row(i: int) -> list[int]:
            return [
                max(count_inliers(plain[i], plain[j]), count_inliers(mirrored[i], plain[j]))
                for j in range(i + 1, n)
            ]

        rows = list(pool.map(score_row, range(n)))
    scores = np.zeros((n, n), dtype=int)
    for i, row in enumerate(rows):
        scores[i, i + 1 :] = row
    return scores + scores.T


# --- DINOv2 patches ---------------------------------------------------------------------------


def patch_features(images: Sequence[np.ndarray], batch_size: int = 32) -> np.ndarray:
    """Unit-length DINOv2 patch features, shape (n, 256, d). Downloads the weights (88 MB) once."""
    import timm
    import torch

    model = timm.create_model(DINO_MODEL, pretrained=True, num_classes=0, img_size=224).eval()
    mean = np.array(model.pretrained_cfg["mean"], np.float32)
    std = np.array(model.pretrained_cfg["std"], np.float32)
    batches = []
    for start in range(0, len(images), batch_size):
        batch = [
            (cv2.resize(im, (224, 224), interpolation=cv2.INTER_AREA) / 255.0 - mean) / std
            for im in images[start : start + batch_size]
        ]
        x = torch.from_numpy(np.stack(batch).astype(np.float32)).permute(0, 3, 1, 2)
        with torch.inference_mode():
            patches = model.forward_features(x)[:, model.num_prefix_tokens :]
            batches.append(torch.nn.functional.normalize(patches, dim=2).numpy())
    return np.concatenate(batches)


def _count_patch_inliers(grid: np.ndarray, source: np.ndarray, target: np.ndarray) -> int:
    if len(source) < MIN_MATCHES:
        return 0
    matrix, mask = cv2.estimateAffine2D(
        grid[source], grid[target], method=cv2.RANSAC, ransacReprojThreshold=1.0
    )
    if matrix is None:
        return 0
    large, small = np.linalg.svd(matrix[:, :2], compute_uv=False)
    if small < 0.3 or large > 3.5 or large / small > 2.2:
        return 0
    return int(mask.sum())


def patch_scores(images: Sequence[np.ndarray], workers: int = 8) -> np.ndarray:
    """Symmetric matrix of patch-match counts, using the better of plain and mirrored."""
    import torch

    n = len(images)
    plain = torch.from_numpy(patch_features(images))
    mirrored = torch.from_numpy(patch_features([im[:, ::-1].copy() for im in images]))
    per_image, dim = plain.shape[1:]
    side = int(per_image**0.5)
    grid = np.stack(np.meshgrid(np.arange(side), np.arange(side)), -1).reshape(-1, 2)
    grid = grid.astype(np.float32)
    order = torch.arange(per_image)

    scores = np.zeros((n, n), dtype=int)
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(workers) as pool:
        for i, features in itertools.product(range(n - 1), (plain, mirrored)):
            others = plain[i + 1 :]
            similarity = (features[i] @ others.reshape(-1, dim).T).view(per_image, -1, per_image)
            value, forward = similarity.max(dim=2)  # best patch of each other image
            backward = similarity.argmax(dim=0)  # and the best patch back in image i
            mutual = backward.gather(1, forward.T) == order
            keep = (mutual & (value.T > 0.5)).numpy()
            forward = forward.T.numpy()
            counts = pool.map(
                lambda j, keep=keep, forward=forward: _count_patch_inliers(
                    grid, np.flatnonzero(keep[j]), forward[j][keep[j]]
                ),
                range(len(others)),
            )
            scores[i, i + 1 :] = np.maximum(scores[i, i + 1 :], list(counts))
    return scores + scores.T


# --- candidates -------------------------------------------------------------------------------


def pair_table(source_ids: Sequence[str], sift: np.ndarray, dino: np.ndarray) -> pd.DataFrame:
    """Best score per pair of source IDs, over all images of each ID."""
    best: dict[tuple[str, str], tuple[int, int]] = {}
    for i, j in itertools.combinations(range(len(source_ids)), 2):
        if source_ids[i] == source_ids[j]:
            continue
        a, b = sorted((source_ids[i], source_ids[j]), key=source_key)
        old = best.get((a, b), (0, 0))
        best[a, b] = max(old[0], int(sift[i, j])), max(old[1], int(dino[i, j]))
    rows = [(a, b, s, d) for (a, b), (s, d) in best.items()]
    return pd.DataFrame(rows, columns=["id_a", "id_b", "sift", "dino"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Rank pairs of source IDs that may match.")
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--data-root", default=None, help="overrides data.root in the config")
    args = parser.parse_args(argv)

    data = load_config(args.config)["data"]
    root = Path(args.data_root or data["root"])
    compare = images_to_compare(pd.read_csv(data["index_csv"], keep_default_na=False))
    images = [read_rgb(root / p) for p in compare["path"]]
    pairs = pair_table(compare["source_id"], sift_scores(images), patch_scores(images))

    candidates = pairs[
        (pairs["sift"] >= data["candidate_min_sift"])
        | (pairs["dino"] >= data["candidate_min_dino"])
    ].sort_values(["sift", "dino"], ascending=False)
    out = Path(data["candidates_csv"])
    out.parent.mkdir(parents=True, exist_ok=True)
    candidates.to_csv(out, index=False, lineterminator="\n")
    print(f"{len(images)} images compared, {len(candidates)} candidate pairs written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
