"""Environment + dataset sanity check. Run first in every new Kaggle session.

python -m oralcls.env_check --data-root /kaggle/input/teeth-dataset/Teeth_Dataset
"""

from __future__ import annotations

import argparse
import platform
import sys
from collections import Counter
from pathlib import Path

from oralcls import __version__
from oralcls.constants import CLASS_NAMES, IMAGE_EXTENSIONS, SPLIT_DIRS


def _check_torch() -> list[str]:
    lines = []
    try:
        import torch
    except ImportError:
        return ["torch: NOT INSTALLED (pip install -e '.[train]')"]
    lines.append(f"torch: {torch.__version__}")
    cuda = torch.cuda.is_available()
    lines.append(f"CUDA available: {cuda}")
    if cuda:
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            lines.append(f"  GPU {i}: {p.name} ({p.total_memory / 1024**3:.1f} GB)")
    for pkg in ("timm", "albumentations", "accelerate"):
        try:
            mod = __import__(pkg)
            lines.append(f"{pkg}: {getattr(mod, '__version__', '?')}")
        except ImportError:
            lines.append(f"{pkg}: NOT INSTALLED")
    return lines


def count_images(data_root: Path) -> dict[str, Counter]:
    """Return {split: Counter(class -> n_images)} for the folder-per-class layout."""
    counts: dict[str, Counter] = {}
    for split in SPLIT_DIRS:
        split_dir = data_root / split
        if not split_dir.is_dir():
            continue
        c: Counter = Counter()
        for cls_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            c[cls_dir.name] = sum(
                1 for f in cls_dir.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS
            )
        counts[split] = c
    return counts


def check_dataset(data_root: Path) -> tuple[list[str], bool]:
    lines, ok = [], True
    if not data_root.is_dir():
        return [f"dataset root not found: {data_root}"], False
    counts = count_images(data_root)
    if not counts:
        return [f"no {SPLIT_DIRS} folders under {data_root}"], False
    header = f"{'class':<6}" + "".join(f"{s:>12}" for s in counts)
    lines.append(header)
    for cls in CLASS_NAMES:
        lines.append(f"{cls:<6}" + "".join(f"{counts[s].get(cls, 0):>12}" for s in counts))
    lines.append(f"{'total':<6}" + "".join(f"{sum(counts[s].values()):>12}" for s in counts))
    for split, c in counts.items():
        unexpected = set(c) - set(CLASS_NAMES)
        missing = set(CLASS_NAMES) - set(c)
        if unexpected or missing:
            ok = False
            lines.append(f"[{split}] unexpected={sorted(unexpected)} missing={sorted(missing)}")
    return lines, ok


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=None)
    args = parser.parse_args(argv)

    print(f"oralcls {__version__} | Python {sys.version.split()[0]} | {platform.platform()}")
    print("\n".join(_check_torch()))
    ok = True
    if args.data_root is not None:
        print(f"\nDataset: {args.data_root}")
        lines, ok = check_dataset(args.data_root)
        print("\n".join(lines))
    print("\nENV CHECK:", "OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
