"""List every image file in the dataset, with what its name and contents say about it.

    python -m oralcls.data.index --data-root local_assets/Teeth_Dataset

File names follow two patterns: `<prefix>_<number>.jpg` is an original and
`<prefix>_<number>_0_<n>.jpg` is a pre-made augmented copy of it. Some originals were saved twice,
with ` - Copy` or `(1)` after the number. Any other name stops the run, so nothing is skipped
silently.
"""

from __future__ import annotations

import argparse
import hashlib
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from PIL import Image

from oralcls.config import load_config
from oralcls.constants import CLASS_NAMES, IMAGE_EXTENSIONS, SPLIT_DIRS

# The file-name prefixes are not the class codes.
PREFIX_TO_CLASS: dict[str, str] = {
    "a": "CaS",
    "b": "CoS",
    "g": "Gum",
    "mc": "MC",
    "oc": "OC",
    "p": "OLP",
    "ot": "OT",
}

_NAME = re.compile(
    r"^(?P<prefix>[a-z]+)_(?P<number>\d+)(?P<suffix> - Copy|\(\d+\))?(?:_0_(?P<copy>\d+))?\.jpg$"
)


@dataclass(frozen=True)
class ParsedName:
    source_id: str  # "<prefix>_<number>"; files that share it show the same photo
    label: str
    suffix: str  # " - Copy", "(1)" or ""
    is_original: bool


def parse_name(name: str) -> ParsedName:
    """Split a dataset file name into its parts. Unknown patterns raise ValueError."""
    m = _NAME.match(name)
    if m is None or m["prefix"] not in PREFIX_TO_CLASS:
        raise ValueError(f"Unknown file name pattern: '{name}'")
    return ParsedName(
        source_id=f"{m['prefix']}_{m['number']}",
        label=PREFIX_TO_CLASS[m["prefix"]],
        suffix=m["suffix"] or "",
        is_original=m["copy"] is None,
    )


def source_key(source_id: str) -> tuple[str, int]:
    """Sort key that puts a_99 before a_100."""
    prefix, number = source_id.rsplit("_", 1)
    return prefix, int(number)


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def check_files(root: str | Path, files: pd.DataFrame, workers: int = 8) -> None:
    """Stop if a file is missing or is not the one that the folds were made for."""

    def matches(path: str, expected: str) -> bool:
        return (Path(root) / path).is_file() and file_hash(Path(root) / path) == expected

    with ThreadPoolExecutor(workers) as pool:
        same = list(pool.map(matches, files["path"], files["file_hash"]))
    if wrong := [path for path, ok in zip(files["path"], same, strict=True) if not ok]:
        raise ValueError(
            f"{len(wrong)} files under {root} are missing or are not the ones in the split file, "
            f"e.g. {wrong[:3]}"
        )


def _describe(path: Path, root: Path) -> dict:
    parsed = parse_name(path.name)
    split, folder = path.relative_to(root).parts[:2]
    if parsed.label != folder:
        raise ValueError(
            f"'{path.name}' is in folder {folder}, but its prefix means {parsed.label}"
        )
    with Image.open(path) as im:
        mode, (width, height) = im.mode, im.size
        pixels = im.convert("RGB").tobytes()
    return {
        "path": path.relative_to(root).as_posix(),
        "original_split": split,
        "original_label": parsed.label,
        "source_id": parsed.source_id,
        "name_suffix": parsed.suffix,
        "is_original": parsed.is_original,
        "file_hash": file_hash(path),
        # Decoders differ slightly between machines, so compare pixel hashes only within one run.
        "pixel_hash": hashlib.sha256(pixels).hexdigest()[:16],
        "mode": mode,
        "width": width,
        "height": height,
    }


def build_index(root: str | Path, workers: int = 8) -> pd.DataFrame:
    """One row per image file under `<root>/<split>/<class>/`, sorted by path."""
    root = Path(root)
    files = [
        f
        for split in SPLIT_DIRS
        for cls in CLASS_NAMES
        for f in sorted((root / split / cls).glob("*"))
        if f.suffix.lower() in IMAGE_EXTENSIONS
    ]
    if not files:
        raise FileNotFoundError(f"No images found under {root}")
    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(lambda f: _describe(f, root), files))
    return pd.DataFrame(rows).sort_values("path", ignore_index=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Index every image file in the dataset.")
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--data-root", default=None, help="overrides data.root in the config")
    args = parser.parse_args(argv)

    data = load_config(args.config)["data"]
    index = build_index(args.data_root or data["root"])
    out = Path(data["index_csv"])
    out.parent.mkdir(parents=True, exist_ok=True)
    index.to_csv(out, index=False, lineterminator="\n")

    originals = index[index["is_original"]]
    orphans = sorted(set(index["source_id"]) - set(originals["source_id"]), key=source_key)
    print(f"{len(index)} files: {len(originals)} originals, {len(index) - len(originals)} copies")
    print(f"{index['source_id'].nunique()} source IDs, without an original: {orphans}")
    print(f"not RGB: {index.loc[index['mode'] != 'RGB', 'path'].tolist()}")
    print(f"sizes: {sorted(set(zip(index['width'], index['height'], strict=True)))}")
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
