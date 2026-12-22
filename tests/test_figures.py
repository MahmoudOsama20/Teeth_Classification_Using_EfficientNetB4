from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from oralcls.data.figures import class_distribution, contact_sheets

ROOT = Path(__file__).parents[1]


def test_contact_sheets_split_into_pages(tmp_path):
    images = []
    for i in range(5):
        images.append(tmp_path / f"{i}.png")
        Image.new("RGB", (30, 20), (i * 40, 0, 0)).save(images[-1])
    tiles = [([path, path], f"pair {i}") for i, path in enumerate(images)]
    sheets = contact_sheets(tiles, tmp_path / "out" / "sheet", columns=2, rows=2, size=32)
    assert [s.name for s in sheets] == ["sheet_01.jpg", "sheet_02.jpg"]
    assert Image.open(sheets[0]).size == (2 * (2 * 32 + 6), 2 * (32 + 16 + 6))


def test_class_distribution_is_drawn(tmp_path):
    pytest.importorskip("matplotlib")
    splits = pd.read_csv(ROOT / "splits/splits.csv", keep_default_na=False)
    out = class_distribution(splits, tmp_path / "chart.png")
    assert np.asarray(Image.open(out).convert("L")).std() > 5
