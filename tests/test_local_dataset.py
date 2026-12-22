"""Checks the split file against the real photos. Skipped where the dataset is not there."""

from pathlib import Path

import pandas as pd
import pytest

from oralcls.data.index import build_index

ROOT = Path(__file__).parents[1]
DATASET = ROOT / "local_assets/Teeth_Dataset"

pytestmark = pytest.mark.skipif(not DATASET.exists(), reason="dataset not available")


def test_split_file_matches_the_photos_and_identical_pixels_share_a_fold():
    index = build_index(DATASET)
    splits = pd.read_csv(ROOT / "splits/splits.csv", keep_default_na=False)
    assert index["path"].tolist() == splits["path"].tolist()
    assert index["file_hash"].tolist() == splits["file_hash"].tolist()

    folds = [c for c in splits.columns if c.startswith("fold_r")]
    kept = splits.assign(pixel_hash=index["pixel_hash"])[splits["drop_reason"] == ""]
    assert kept["pixel_hash"].duplicated().any()
    assert (kept.groupby("pixel_hash")[folds].nunique() == 1).all(axis=None)
