"""Does the yellow plastic tool that holds the cheek make the models say "lichen planus"?

    python scripts/cheek_retractor.py

A side look for reports/heatmaps.md. The tool is found by its colour, in the small copies of the
photos of OralTriD (`python -m oralcls.data.extra`). Then it is left out of the leukoplakia photos,
which no model learned from. To compare, the same place is left out of a leukoplakia photo of
somebody else that doesn't show the tool. Needs torch and timm (the `train` extra).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from oralcls.confidence import chances_of
from oralcls.config import load_config
from oralcls.constants import CODE_TO_INDEX
from oralcls.data.dedup import read_rgb
from oralcls.evaluation import percent
from oralcls.heatmap import grid_of
from oralcls.heatmap_answers import ask
from oralcls.heatmap_rules import lines_of, mean_draws, range_of
from oralcls.metrics import PROBABILITY_COLUMNS
from oralcls.models.pretrained import load_classifier
from oralcls.outlines import load_outlines

PLANUS = CODE_TO_INDEX["OLP"]
SMALLEST = 0.01  # share of the photo that the tool has to fill


def find_tool(image: np.ndarray, rows: int, columns: int) -> tuple[float, np.ndarray]:
    """How much of the photo the largest strongly yellow area fills, and the pieces it touches."""
    hue, saturation, value = cv2.split(cv2.cvtColor(image, cv2.COLOR_RGB2HSV))
    yellow = (hue >= 21) & (hue <= 34) & (saturation > 130) & (value > 110)
    count, areas, sizes, _ = cv2.connectedComponentsWithStats(yellow.astype(np.uint8))
    if count == 1:
        return 0.0, np.zeros((rows, columns), dtype=bool)
    sizes = sizes[1:, cv2.CC_STAT_AREA]
    y, x = np.nonzero(np.isin(areas, 1 + np.flatnonzero(sizes > SMALLEST / 4 * yellow.size)))
    pieces = np.zeros((rows, columns), dtype=np.uint8)
    pieces[y * rows // image.shape[0], x * columns // image.shape[1]] = 1
    border = cv2.dilate(pieces, np.ones((3, 3), np.uint8))  # its edges and shadow
    return sizes.max() / yellow.size, border.astype(bool)


def main() -> None:
    config = load_config("configs/heatmap.yaml")
    there = config["heatmap"]["oraltrid"]
    files = pd.read_csv(there["list"], keep_default_na=False)
    names = [f"{Path(file).stem}.jpg" for file in files["file"]]
    photos = [read_rgb(Path(there["photos"]) / name) for name in names]
    models = {
        "Earlier": load_classifier("outputs/evaluation/app")[0],
        "New": load_classifier("outputs/ulcers/app")[0],
    }
    grid = grid_of(models["New"])
    shares, tools = zip(*(find_tool(photo, *grid) for photo in photos), strict=True)
    files["tool"] = np.array(shares) > SMALLEST
    counts = files.groupby("kind")["tool"].agg(["size", "sum", "mean"])
    rows = [
        [kind, str(size), str(n), f"{share:.0%}"] for kind, size, n, share in counts.itertuples()
    ]
    print("\n".join(lines_of(["Photos of", "Number", "With the tool", "Share"], rows)), end="\n\n")

    # The sore itself stays in every photo.
    tools = np.array(tools) & ~load_outlines(there["outlines"], files["file"], *grid)
    leukoplakia = files["kind"] == "Leukoplakia"
    shown = np.flatnonzero(leukoplakia & files["tool"])
    without = np.flatnonzero(leukoplakia & ~files["tool"])
    rng, groups = np.random.default_rng(config["seed"]), files["group_id"].to_numpy()
    other = np.array([rng.choice(without[groups[without] != groups[i]]) for i in shown])
    rows = []
    for name, model in models.items():
        for title, some in (("With the tool", shown), ("Somebody else's, without", other)):
            cells = []
            for hidden in (None, tools[shown]):
                said = pd.DataFrame(
                    ask(model, [photos[i] for i in some], hidden), columns=PROBABILITY_COLUMNS
                )
                chances = chances_of(said)
                for score in (chances[:, PLANUS], chances.argmax(axis=1) == PLANUS):
                    cells.append(percent(range_of(mean_draws(score, groups[some]))))
            rows.append([title, str(len(some)), name, cells[0], cells[2], cells[1], cells[3]])
    header = ["Leukoplakia photos", "Number", "Model", "Chance of lichen planus"]
    header += ["Without that place", "Called lichen planus", "Without that place"]
    print("\n".join(lines_of(header, rows)))


if __name__ == "__main__":
    main()
