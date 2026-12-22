"""Checks on the committed split files, plus unit tests of the code that makes them."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from oralcls.config import load_config
from oralcls.constants import CLASS_NAMES
from oralcls.data.index import parse_name
from oralcls.data.splits import (
    DROPPED,
    build_splits,
    connected_ids,
    missing_reviews,
    read_label_overrides,
    read_pair_review,
    stratified_group_folds,
)

ROOT = Path(__file__).parents[1]
CONFIG = load_config(ROOT / "configs/data.yaml")
DATA = CONFIG["data"]
FOLDS = [f"fold_r{r}" for r in range(DATA["n_repeats"])]


@pytest.fixture(scope="module")
def splits() -> pd.DataFrame:
    return pd.read_csv(ROOT / DATA["splits_csv"], keep_default_na=False)


@pytest.fixture(scope="module")
def kept(splits) -> pd.DataFrame:
    return splits[splits["drop_reason"] == ""]


@pytest.fixture(scope="module")
def pair_review() -> pd.DataFrame:
    return read_pair_review(ROOT / DATA["pair_review_csv"])


@pytest.fixture(scope="module")
def overrides() -> pd.DataFrame:
    return read_label_overrides(ROOT / DATA["label_overrides_csv"])


# --- the committed files ----------------------------------------------------------------------


def test_every_file_is_assigned_or_dropped_with_a_reason(splits):
    assert len(splits) == 5143
    assert splits["path"].is_unique
    dropped = splits["drop_reason"] != ""
    assert (splits.loc[dropped, FOLDS] == DROPPED).all(axis=None)
    assert splits.loc[~dropped, FOLDS].isin(range(DATA["n_folds"])).all(axis=None)


@pytest.mark.parametrize("unit", ["group_id", "photo_id", "source_id", "file_hash"])
def test_no_unit_crosses_a_fold(kept, unit):
    assert (kept.groupby(unit)[FOLDS].nunique() == 1).all(axis=None)


def test_no_matching_pair_crosses_a_fold(kept, pair_review):
    """Same check from the review itself, without using the group column."""
    fold = kept.drop_duplicates("source_id").set_index("source_id")[FOLDS]
    accepted = pair_review[pair_review["verdict"] != "different"]
    accepted = accepted[accepted["id_a"].isin(fold.index) & accepted["id_b"].isin(fold.index)]
    assert len(accepted) > 100
    left, right = fold.loc[accepted["id_a"]].to_numpy(), fold.loc[accepted["id_b"]].to_numpy()
    assert (left == right).all()


def test_every_photo_is_scored_once_and_only_as_an_original(kept):
    scored = kept[kept["use_for_scoring"]]
    assert scored["is_original"].all()
    assert scored["photo_id"].is_unique
    without = set(kept["photo_id"]) - set(scored["photo_id"])
    assert without == {"b_149"}  # only has augmented copies


@pytest.mark.parametrize("fold", FOLDS)
def test_every_fold_has_a_fair_share_of_every_class(kept, fold):
    counts = pd.crosstab(kept[kept["use_for_scoring"]]["label"], kept[fold])
    assert list(counts.index) == list(CLASS_NAMES)
    assert (counts.max(axis=1) - counts.min(axis=1) <= 2).all()
    groups = kept.drop_duplicates("group_id")
    assert pd.crosstab(groups["label"], groups[fold]).loc["OC"].min() >= 8


def test_label_decisions_are_applied(splits):
    label = splits.drop_duplicates("source_id").set_index("source_id")["label"]
    assert label[["mc_1232", "mc_1267"]].tolist() == ["OC", "OC"]
    dropped = splits[splits["drop_reason"] != ""]
    assert set(dropped["source_id"]) == {"a_147", "p_1277"}


def test_open_pairs_are_kept_together(pair_review):
    open_pairs = pair_review[pair_review["status"] == "open"]
    assert (open_pairs["verdict"] == "same_shoot").all()


def test_committed_file_can_be_rebuilt(splits, pair_review, overrides):
    """The same inputs and seed must give exactly the committed file."""
    index = splits[["path", "source_id", "is_original", "file_hash"]]
    rebuilt = build_splits(
        index,
        pair_review,
        overrides,
        n_folds=DATA["n_folds"],
        n_repeats=DATA["n_repeats"],
        seed=CONFIG["seed"],
    )
    pd.testing.assert_frame_equal(rebuilt, splits, check_dtype=False)
    parsed = [parse_name(p.rsplit("/", 1)[-1]).source_id for p in splits["path"]]
    assert splits["source_id"].tolist() == parsed


def test_photo_tags_match_the_photos(kept):
    tags = pd.read_csv(ROOT / DATA["photo_tags_csv"], keep_default_na=False)
    assert tags["photo_id"].is_unique
    assert set(tags["photo_id"]) <= set(kept["photo_id"])
    cancer = kept[kept["label"].isin(["MC", "OC"])]["photo_id"]
    assert set(cancer) == set(tags[tags["location"] != ""]["photo_id"])


# --- the code ---------------------------------------------------------------------------------


def test_connected_ids_follow_chains():
    linked = connected_ids(["a_1", "a_2", "a_10", "b_1"], [("a_2", "a_10"), ("a_1", "a_10")])
    assert linked == {"a_1": "a_1", "a_2": "a_1", "a_10": "a_1", "b_1": "b_1"}


def test_folds_keep_groups_whole_and_classes_even():
    rng = np.random.RandomState(0)
    labels = np.repeat(CLASS_NAMES, 30)
    groups = np.array([f"g_{i // 2 if i % 7 else i + 1000}" for i in range(len(labels))])
    order = rng.permutation(len(labels))
    folds = stratified_group_folds(labels[order], groups[order], n_folds=5, seed=1)
    table = pd.crosstab(labels[order], folds)
    assert (table.max(axis=1) - table.min(axis=1) <= 2).all()
    assert pd.Series(folds).groupby(groups[order]).nunique().max() == 1
    again = stratified_group_folds(labels[order], groups[order], n_folds=5, seed=1)
    assert (folds == again).all()
    other = stratified_group_folds(labels[order], groups[order], n_folds=5, seed=2)
    assert (folds != other).any()


def _toy_index() -> pd.DataFrame:
    rows = [
        ("Training/CaS/a_1.jpg", "a_1", True, "h1"),
        ("Testing/CaS/a_1_0_5.jpg", "a_1", False, "h2"),
        ("Training/CaS/a_2.jpg", "a_2", True, "h3"),
        ("Training/OLP/p_1.jpg", "p_1", True, "h4"),
        ("Training/OLP/p_2.jpg", "p_2", True, "h5"),
    ]
    return pd.DataFrame(rows, columns=["path", "source_id", "is_original", "file_hash"])


def _pairs(*rows: tuple[str, str, str]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["id_a", "id_b", "verdict"]).assign(status="reviewed")


def _overrides(*rows: tuple[str, str, str]) -> pd.DataFrame:
    table = pd.DataFrame(rows, columns=["source_id", "action", "new_label"])
    return table.assign(reason="because")


def test_build_splits_groups_relabels_and_drops():
    out = build_splits(
        _toy_index(),
        _pairs(("a_1", "a_2", "same_shoot"), ("a_2", "p_1", "different")),
        _overrides(("p_1", "relabel", "CaS"), ("p_2", "drop", "")),
        n_folds=2,
        n_repeats=2,
    )
    row = out.set_index("path")
    assert row.loc["Training/CaS/a_2.jpg", "group_id"] == "a_1"
    assert row.loc["Training/CaS/a_2.jpg", "photo_id"] == "a_2"
    assert row.loc["Training/OLP/p_1.jpg", "label"] == "CaS"
    assert row.loc["Training/OLP/p_2.jpg", ["drop_reason", "fold_r0"]].tolist() == ["because", -1]
    assert out["use_for_scoring"].tolist() == [True, False, True, True, False]
    fold = row.loc["Training/CaS/a_1.jpg", "fold_r0"]
    assert (out.loc[out["group_id"] == "a_1", "fold_r0"] == fold).all()


@pytest.mark.parametrize(
    ("pairs", "overrides", "message"),
    [
        (_pairs(("a_1", "a_9", "same_photo")), _overrides(), "not in the index"),
        (_pairs(("a_1", "p_1", "same_photo")), _overrides(), "more than one label"),
        (_pairs(("a_1", "a_2", "same_photo")), _overrides(("a_2", "drop", "")), "only some IDs"),
    ],
)
def test_build_splits_rejects_contradictions(pairs, overrides, message):
    with pytest.raises(ValueError, match=message):
        build_splits(_toy_index(), pairs, overrides)


def test_build_splits_rejects_unlinked_identical_files():
    index = _toy_index()
    index.loc[2, "file_hash"] = "h1"
    with pytest.raises(ValueError, match="does not link"):
        build_splits(index, _pairs(), _overrides())


def test_missing_reviews():
    candidates = pd.DataFrame({"id_a": ["a_1", "a_1"], "id_b": ["a_2", "p_1"]})
    assert missing_reviews(candidates, _pairs(("a_1", "a_2", "different"))) == [("a_1", "p_1")]


def test_bad_review_rows_are_rejected(tmp_path):
    path = tmp_path / "review.csv"
    path.write_text("id_a,id_b,verdict,status\na_2,a_1,different,reviewed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="smaller ID first"):
        read_pair_review(path)
    path.write_text("id_a,id_b,verdict,status\na_1,a_2,maybe,reviewed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown verdict"):
        read_pair_review(path)
