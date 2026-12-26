"""Plots and contact sheets for the data audit.

    python -m oralcls.data.figures --data-root local_assets/Teeth_Dataset

The class distribution goes to `reports/figures/`, and so does a figure of what the training does to
the four free example photos of the app. Anything that shows dataset photos is for local use only,
because some photos are copyrighted: it goes to `local_assets/`, which is not in git.
Needs matplotlib (the `data` extra), and albumentations (the `train` extra) for the augmentations.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageDraw

from oralcls.config import load_config
from oralcls.constants import CLASS_INFO, CLASS_NAMES

CAPTION_HEIGHT = 16
BLUE, INK, MUTED = "#257de0", "#191919", "#666666"


def _tile(images: Sequence[Image.Image], caption: str, size: int) -> Image.Image:
    tile = Image.new("RGB", (size * len(images) + 6, size + CAPTION_HEIGHT + 6), "white")
    ImageDraw.Draw(tile).text((2, 2), caption, fill="black")
    for k, image in enumerate(images):
        tile.paste(image.convert("RGB").resize((size, size)), (k * size, CAPTION_HEIGHT))
    return tile


def contact_sheets(
    tiles: Sequence[tuple[Sequence[Path], str]],
    out_prefix: str | Path,
    columns: int = 4,
    rows: int = 5,
    size: int = 230,
) -> list[Path]:
    """Write numbered JPEG sheets. Each tile is a list of image files side by side and a caption."""
    out_prefix = Path(out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    written = []
    per_sheet = columns * rows
    for start in range(0, len(tiles), per_sheet):
        made = [
            _tile([Image.open(p) for p in paths], caption, size)
            for paths, caption in tiles[start : start + per_sheet]
        ]
        width, height = max(t.width for t in made), max(t.height for t in made)
        used_rows = -(-len(made) // columns)
        sheet = Image.new("RGB", (width * min(columns, len(made)), height * used_rows), "white")
        for k, tile in enumerate(made):
            sheet.paste(tile, (k % columns * width, k // columns * height))
        path = out_prefix.with_name(f"{out_prefix.name}_{start // per_sheet + 1:02d}.jpg")
        sheet.save(path, quality=88)
        written.append(path)
    return written


# --- plots ------------------------------------------------------------------------------------


def class_distribution(splits: pd.DataFrame, out: str | Path) -> Path:
    """Image files and distinct photos per class, side by side. Dropped files are left out."""
    from matplotlib.figure import Figure

    kept = splits[splits["drop_reason"] == ""]
    panels = {
        "Image files": kept.groupby("label")["path"].count(),
        "Distinct photos": kept.groupby("label")["photo_id"].nunique(),
    }
    names = [f"{c.name.split(' (')[0]} ({c.code})" for c in CLASS_INFO]
    figure = Figure(figsize=(9, 3.6), dpi=160, facecolor="white", layout="constrained")
    axes = figure.subplots(1, 2, sharey=True)
    for axis, (title, counts) in zip(axes, panels.items(), strict=True):
        counts = counts.reindex(list(CLASS_NAMES), fill_value=0)
        bars = axis.barh(names, counts, height=0.55, color=BLUE)
        axis.bar_label(bars, [f"{n:,}" for n in counts], padding=4, color=INK, fontsize=9)
        axis.set_title(f"{title}: {counts.sum():,}", loc="left", color=INK, fontsize=11)
        axis.set_xlim(0, counts.max() * 1.15)
        axis.xaxis.set_visible(False)
        axis.tick_params(axis="y", length=0, labelcolor=INK, labelsize=9)
        axis.spines[["top", "right", "bottom"]].set_visible(False)
        axis.spines["left"].set_color("#cccccc")
    axes[0].invert_yaxis()  # first class at the top
    note = "Files include pre-made augmented copies and photos that were saved more than once."
    figure.text(0.01, -0.04, note, color=MUTED, fontsize=9)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, bbox_inches="tight")
    return out


def augmentation_figure(
    photos: Sequence[tuple[str, Path]], out: str | Path, size: int = 256, seed: int = 0
) -> Path:
    """One row per photo: before, normalized, and four random versions as the training sees them."""
    from matplotlib.figure import Figure

    from oralcls.data.dedup import read_rgb
    from oralcls.data.transforms import eval_transform, squash, train_transform

    train, evaluate = train_transform(size), eval_transform(size)
    train.set_random_seed(seed)

    def to_view(normalized: np.ndarray) -> np.ndarray:
        """Stretch normalized values to 0-1, because an image can't show negative numbers."""
        return (normalized - normalized.min()) / (normalized.max() - normalized.min())

    titles = ["Before", "Normalized"] + [f"Augmented {i}" for i in range(1, 5)]
    figure = Figure(figsize=(2 * len(titles), 2.1 * len(photos)), dpi=110, facecolor="white")
    axes = figure.subplots(len(photos), len(titles), squeeze=False)
    for row, (name, path) in zip(axes, photos, strict=True):
        image = squash(read_rgb(path))
        shown = [image, to_view(evaluate(image=image)["image"])]
        shown += [to_view(train(image=image)["image"]) for _ in range(4)]
        for axis, picture in zip(row, shown, strict=True):
            axis.imshow(picture)
            axis.set(xticks=[], yticks=[])
        row[0].set_ylabel(name, color=INK, fontsize=11)
    for axis, title in zip(axes[0], titles, strict=True):
        axis.set_title(title, color=INK, fontsize=11)
    figure.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out)
    return out


def free_photos(folder: str | Path = "app/examples") -> list[tuple[str, Path]]:
    """The example photos of the app with the name of the disease. Everybody may see these."""
    names = {info.code: info.name.split(" (")[0] for info in CLASS_INFO}
    text = (Path(folder) / "examples.yaml").read_text(encoding="utf-8")
    examples = yaml.safe_load(text)["examples"]
    return [(names[example["shows"]], Path(folder) / example["file"]) for example in examples]


def open_pair_sheets(
    pair_review: pd.DataFrame, splits: pd.DataFrame, root: Path, out_prefix: str | Path
) -> list[Path]:
    """Contact sheets of the pairs whose verdict is not certain, with the reason."""
    order = splits.sort_values(["is_original", "path"], ascending=[False, True])
    image_of = order.drop_duplicates("source_id").set_index("source_id")["path"]
    pairs = pair_review[(pair_review["status"] == "open") & (pair_review["note"] != "")]
    tiles = [
        ([root / image_of[a], root / image_of[b]], f"{n}. {a} and {b}: {note}")
        for n, (a, b, note) in enumerate(pairs[["id_a", "id_b", "note"]].values, start=1)
    ]
    return contact_sheets(tiles, out_prefix, columns=3, rows=6, size=256)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Draw the figures of the data audit.")
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--data-root", default=None, help="overrides data.root in the config")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    data = config["data"]
    splits = pd.read_csv(data["splits_csv"], keep_default_na=False)
    public, seed = Path(data["figures_dir"]), config["seed"]
    written = [
        class_distribution(splits, public / "class_distribution.png"),
        augmentation_figure(free_photos(), public / "augmentation.jpg", seed=seed),
    ]
    root, local = Path(args.data_root or data["root"]), Path(data["local_figures_dir"])
    if root.exists():
        pair_review = pd.read_csv(data["pair_review_csv"], keep_default_na=False)
        scored = splits[splits["use_for_scoring"]].drop_duplicates("label").set_index("label")
        photos = [(name, root / scored.loc[name, "path"]) for name in CLASS_NAMES]
        written.append(augmentation_figure(photos, local / "augmentation.png", seed=seed))
        written += open_pair_sheets(pair_review, splits, root, local / "open_pairs")
    else:
        print(f"{root} not found: skipped the figures that show photos")
    print("\n".join(str(p) for p in written))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
