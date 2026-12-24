"""Group matching photos, apply the label decisions and assign repeated cross-validation folds.

    python -m oralcls.data.splits

Reads the file index, `splits/pair_review.csv` and `splits/label_overrides.csv`, and writes
`splits/splits.csv` with one row per image file. How the groups work:

- `photo_id`: files that show the same photo, including crops and recoloured copies.
- `group_id`: photos of the same person from the same shoot. A group never crosses a fold, so a
  model is never scored on somebody it has seen in training.

There is no separate test set: with about 430 photos it would hold only a handful per class. Every
photo is scored once per repeat instead. For nested cross-validation, tune on the other folds of the
same repeat.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from oralcls.config import load_config
from oralcls.constants import CLASS_NAMES
from oralcls.data.index import parse_name, source_key

VERDICTS = ("same_photo", "same_shoot", "different")
STATUSES = ("auto", "reviewed", "open")  # "open": not certain, kept together to be safe
DROPPED = -1  # fold number of files that are left out


# --- inputs -----------------------------------------------------------------------------------


def read_pair_review(path: str | Path) -> pd.DataFrame:
    """The decision for every candidate pair of source IDs. Bad rows raise ValueError."""
    pairs = pd.read_csv(path, keep_default_na=False)
    bad = pairs[~pairs["verdict"].isin(VERDICTS) | ~pairs["status"].isin(STATUSES)]
    if len(bad):
        raise ValueError(f"Unknown verdict or status in {path}: {bad.head(3).to_dict('records')}")
    wrong_order = [source_key(a) >= source_key(b) for a, b in pairs[["id_a", "id_b"]].values]
    if any(wrong_order) or pairs.duplicated(["id_a", "id_b"]).any():
        raise ValueError(f"{path} must list each pair once, with the smaller ID first")
    return pairs


def read_label_overrides(path: str | Path) -> pd.DataFrame:
    """Source IDs that are relabelled or dropped. Bad rows raise ValueError."""
    overrides = pd.read_csv(path, keep_default_na=False)
    relabel = overrides["action"] == "relabel"
    ok = (relabel & overrides["new_label"].isin(CLASS_NAMES)) | (overrides["action"] == "drop")
    ok &= (overrides["reason"] != "") & ~overrides["source_id"].duplicated()
    if not ok.all():
        raise ValueError(f"Bad row in {path}: {overrides[~ok].to_dict('records')}")
    return overrides


def missing_reviews(candidates: pd.DataFrame, pair_review: pd.DataFrame) -> list[tuple[str, str]]:
    """Candidate pairs that have no decision yet."""
    done = set(zip(pair_review["id_a"], pair_review["id_b"], strict=True))
    return [
        (a, b)
        for a, b in zip(candidates["id_a"], candidates["id_b"], strict=True)
        if (a, b) not in done
    ]


# --- groups and folds -------------------------------------------------------------------------


def connected_ids(
    ids: Iterable[str], pairs: Iterable[tuple[str, str]], key: Callable = source_key
) -> dict[str, str]:
    """Map every ID to the smallest ID it is linked to, directly or through other IDs."""
    parent = {i: i for i in ids}

    def find(i: str) -> str:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in pairs:
        root_a, root_b = sorted((find(a), find(b)), key=key)
        parent[root_b] = root_a
    return {i: find(i) for i in parent}


def stratified_group_folds(
    labels: Sequence[str],
    groups: Sequence[str],
    n_folds: int,
    seed: int,
    classes: Sequence[str] = CLASS_NAMES,
    key: Callable = source_key,
) -> np.ndarray:
    """Fold per item: groups stay whole and every class is spread as evenly as possible.

    Groups are placed one by one, the most lopsided first, each into the fold where the class
    shares stay most even. Only NumPy's frozen `RandomState` is used, so the same seed gives the
    same folds with any library version.
    """
    names = sorted(set(groups), key=key)
    position = {g: i for i, g in enumerate(names)}
    column = {c: i for i, c in enumerate(classes)}
    counts = np.zeros((len(names), len(classes)), dtype=int)
    for label, group in zip(labels, groups, strict=True):
        counts[position[group], column[label]] += 1
    total = np.maximum(counts.sum(axis=0), 1)

    rng = np.random.RandomState(seed)
    order = rng.permutation(len(names))
    order = order[np.argsort(-counts[order].std(axis=1), kind="stable")]
    per_fold = np.zeros((n_folds, len(classes)), dtype=int)
    fold_of = np.empty(len(names), dtype=int)
    for g in order:
        options = []
        for fold in range(n_folds):
            trial = per_fold.copy()
            trial[fold] += counts[g]
            # Rounded, so that tiny floating-point differences cannot change a tie.
            spread = round(float((trial / total).std(axis=0).mean()), 9)
            options.append((spread, int(trial[fold].sum()), fold))
        fold_of[g] = min(options)[2]
        per_fold[fold_of[g]] += counts[g]
    # The largest groups are always placed first, into the first folds, so shuffle the fold numbers.
    fold_of = rng.permutation(n_folds)[fold_of]
    return np.array([fold_of[position[g]] for g in groups])


# --- the split file ---------------------------------------------------------------------------


def _more_than_one(files: pd.DataFrame, by: str, column: str) -> list[str]:
    counts = files.groupby(by)[column].nunique()
    return counts.index[counts > 1].tolist()


def _check_photos(files: pd.DataFrame) -> None:
    """Stop if matching files ended up with different photo IDs, labels or drop decisions."""
    if unlinked := _more_than_one(files, "file_hash", "photo_id"):
        paths = files[files["file_hash"].isin(unlinked)]["path"].tolist()
        raise ValueError(f"Identical files that the pair review does not link: {paths}")
    files = files.assign(dropped=files["drop_reason"] != "")
    if partly := _more_than_one(files, "photo_id", "dropped"):
        raise ValueError(f"Photos of which only some IDs are dropped: {partly}")
    if mixed := _more_than_one(files[~files["dropped"]], "photo_id", "label"):
        raise ValueError(f"Photos with more than one label: {mixed}")


def build_splits(
    index: pd.DataFrame,
    pair_review: pd.DataFrame,
    overrides: pd.DataFrame,
    n_folds: int = 5,
    n_repeats: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """One row per indexed file, with its label, photo, group and fold in every repeat."""
    files = index[["path", "source_id", "is_original", "file_hash"]].copy()
    unknown = set(pair_review["id_a"]) | set(pair_review["id_b"]) | set(overrides["source_id"])
    unknown -= set(files["source_id"])
    if unknown:
        raise ValueError(f"Source IDs that are not in the index: {sorted(unknown)}")

    def links(*verdicts: str) -> list[tuple[str, str]]:
        chosen = pair_review[pair_review["verdict"].isin(verdicts)]
        return list(zip(chosen["id_a"], chosen["id_b"], strict=True))

    ids = files["source_id"].unique()
    files["photo_id"] = files["source_id"].map(connected_ids(ids, links("same_photo")))
    files["group_id"] = files["source_id"].map(
        connected_ids(ids, links("same_photo", "same_shoot"))
    )

    by_id = overrides.set_index("source_id")
    parsed = [parse_name(p.rsplit("/", 1)[-1]) for p in files["path"]]
    files["label"] = [p.label for p in parsed]
    relabel = by_id.loc[by_id["action"] == "relabel", "new_label"]
    files["label"] = files["source_id"].map(relabel).fillna(files["label"])
    drop = by_id.loc[by_id["action"] == "drop", "reason"]
    files["drop_reason"] = files["source_id"].map(drop).fillna("")
    _check_photos(files)

    # Score each photo once: its original with the smallest ID, without a suffix if there is one.
    order = pd.DataFrame(
        {
            "key": files["source_id"].map(source_key),
            "suffix": [p.suffix for p in parsed],
            "path": files["path"],
        }
    ).sort_values(["key", "suffix", "path"])
    kept = files.loc[order.index]
    kept = kept[kept["is_original"] & (kept["drop_reason"] == "")]
    files["use_for_scoring"] = files.index.isin(kept.drop_duplicates("photo_id").index)

    photos = files[files["drop_reason"] == ""].drop_duplicates("photo_id")
    for r in range(n_repeats):
        folds = stratified_group_folds(photos["label"], photos["group_id"], n_folds, seed + r)
        by_group = dict(zip(photos["group_id"], folds, strict=True))
        dropped = files["drop_reason"] != ""
        files[f"fold_r{r}"] = files["group_id"].map(by_group).where(~dropped, DROPPED)
        files[f"fold_r{r}"] = files[f"fold_r{r}"].astype(int)

    first = ["path", "label", "source_id", "photo_id", "group_id"]
    first += ["is_original", "use_for_scoring", "drop_reason", "file_hash"]
    return files[first + [f"fold_r{r}" for r in range(n_repeats)]].reset_index(drop=True)


def summary(splits: pd.DataFrame) -> pd.DataFrame:
    """Files, distinct photos and groups per class, without the dropped files."""
    kept = splits[splits["drop_reason"] == ""]
    table = pd.DataFrame(
        {
            "files": kept.groupby("label")["path"].count(),
            "originals": kept[kept["is_original"]].groupby("label")["path"].count(),
            "photos": kept.groupby("label")["photo_id"].nunique(),
            "groups": kept.groupby("label")["group_id"].nunique(),
        }
    ).reindex(list(CLASS_NAMES))
    table.loc["total"] = table.sum()
    return table.astype(int)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write the grouped cross-validation folds.")
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    data = config["data"]
    pair_review = read_pair_review(data["pair_review_csv"])
    if Path(data["candidates_csv"]).exists():
        missing = missing_reviews(pd.read_csv(data["candidates_csv"]), pair_review)
        if missing:
            raise ValueError(f"{len(missing)} candidate pairs have no decision, e.g. {missing[:5]}")
    splits = build_splits(
        pd.read_csv(data["index_csv"], keep_default_na=False),
        pair_review,
        read_label_overrides(data["label_overrides_csv"]),
        n_folds=data["n_folds"],
        n_repeats=data["n_repeats"],
        seed=config["seed"],
    )
    out = Path(data["splits_csv"])
    splits.to_csv(out, index=False, lineterminator="\n")

    print(summary(splits).to_string())
    dropped = splits[splits["drop_reason"] != ""]
    print(f"\ndropped: {len(dropped)} files of {sorted(set(dropped['source_id']), key=source_key)}")
    print(f"open pairs: {(pair_review['status'] == 'open').sum()}")
    scored = splits[splits["use_for_scoring"]]
    print("\nphotos per class and fold in the first repeat:")
    print(pd.crosstab(scored["label"], scored["fold_r0"]).to_string())
    print(f"\nwritten to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
