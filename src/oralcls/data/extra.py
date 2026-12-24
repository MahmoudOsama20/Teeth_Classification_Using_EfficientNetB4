"""Prepare the photos of OralTriD that the models also learn from.

    python -m oralcls.data.extra --zip OralTriD.zip

It writes two small copies of every photo to the `extra.folder` of the config:

- `scoring/<name>.png`: the photo squashed to 256x256. That is how the app sees a photo.
- `training/<name>.jpg`: the same, saved like our own photos, as a JPEG file with quality 75. All of
  our cancer photos have the traces of that. If the extra photos had none, a model could learn that
  a photo without these traces is never cancer.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
import pandas as pd

from oralcls.config import load_config
from oralcls.outside import check_zip, read_photos

OUR_QUALITY = 75  # of our own JPEG files


def save_copies(files: Sequence[str], images: Sequence[np.ndarray], folder: str | Path) -> None:
    """Write both copies of every photo. The images are squashed RGB."""
    names = [PurePosixPath(file).stem for file in files]
    if len(set(names)) < len(names):
        raise ValueError("Two photos have the same name")
    kinds = (
        ("scoring", ".png", []),
        ("training", ".jpg", [cv2.IMWRITE_JPEG_QUALITY, OUR_QUALITY]),
    )
    for part, ending, options in kinds:
        (Path(folder) / part).mkdir(parents=True, exist_ok=True)
        for name, image in zip(names, images, strict=True):
            _, data = cv2.imencode(ending, cv2.cvtColor(image, cv2.COLOR_RGB2BGR), options)
            (Path(folder) / part / f"{name}{ending}").write_bytes(data.tobytes())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Make small copies of the photos of OralTriD.")
    parser.add_argument(
        "--zip", required=True, help="the downloaded file, see configs/outside.yaml"
    )
    parser.add_argument("--config", default="configs/train/ulcers.yaml")
    parser.add_argument("--outside", default="configs/outside.yaml")
    parser.add_argument("overrides", nargs="*", help="settings to change, e.g. extra.folder=copies")
    args = parser.parse_args(argv)

    extra = load_config(args.config, args.overrides)["extra"]
    collection = load_config(args.outside)["outside"]["oraltrid"]
    check_zip(args.zip, collection["checksum"])
    planned = pd.read_csv(extra["splits_csv"], keep_default_na=False)
    images = read_photos(args.zip, planned["file"])
    if broken := [f for f, image in zip(planned["file"], images, strict=True) if image is None]:
        raise ValueError(f"These files are not images: {broken[:5]}")
    save_copies(planned["file"], images, extra["folder"])
    print(f"{len(images)} photos of {collection['title']} are ready in {extra['folder']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
