"""Where the sores are, for the two collections that come with outlines of them.

    python -m oralcls.outlines                          reads them off the web, about 15 MB
    python -m oralcls.outlines --zip OralTriD.zip       or out of the downloaded file

Autooral has a black and white picture of the sore for every photo. OralTriD has a JSON file per
photo, made with Labelme: the corners of every outline, followed by a copy of the photo. So only the
start of such a file is needed, and the 2.9 GB of the collection don't have to be downloaded. The
command writes the outlines of OralTriD to `outlines.json`, next to the small copies of its photos.

The models cut a photo into 18 x 18 pieces. For them, a sore is all the pieces that it touches.
"""

from __future__ import annotations

import argparse
import base64
import http.client
import io
import json
import re
import ssl
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Sequence
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from oralcls.config import load_config
from oralcls.outside import check_zip

BLOCK = 16 * 1024  # bytes to ask for at once; more than the outlines of nearly every photo
WAIT = 1.0  # seconds from one question to the web server to the next
OUTLINES = {"polygon", "linestrip"}  # the second is a line whose two ends were not joined
BROKEN = (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException)


def trusted() -> ssl.SSLContext:
    """How to tell whether the certificate of a web server is fine.

    Python on Windows can mistake an outdated certificate on the computer for that of the server.
    The list of `certifi` has no such leftovers. It comes with the packages of the `train` extra.
    """
    try:
        import certifi
    except ImportError:
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=certifi.where())


class WebFile(io.RawIOBase):
    """A file on a web server, of which only the parts that are used get downloaded."""

    def __init__(self, url: str, wait: float = WAIT, tries: int = 4) -> None:
        self.url, self.wait, self.tries, self.trusted = url, wait, tries, trusted()
        self.position, self.size, self.received, self.last = 0, 1, 0, 0.0
        self.part(0, 0)  # the answer to the first question also says how large the file is

    def part(self, first: int, last: int) -> bytes:
        """The bytes from `first` to `last`, both included."""
        headers = {"Range": f"bytes={first}-{last}", "User-Agent": "python-zip-reader"}
        for attempt in range(self.tries):
            time.sleep(max(0.0, self.last + self.wait * 5**attempt - time.monotonic()))
            self.last = time.monotonic()
            try:
                request = urllib.request.Request(self.url, headers=headers)
                with urllib.request.urlopen(request, timeout=60, context=self.trusted) as answer:
                    if answer.status != 206:
                        raise ValueError(f"{self.url} can only be read as a whole")
                    data = answer.read()
                    self.size = int(answer.headers["Content-Range"].rsplit("/", 1)[1])
            except BROKEN:
                if attempt + 1 == self.tries:
                    raise
                continue
            self.received += len(data)
            return data
        raise AssertionError("not reached")

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        start = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        self.position = start + offset
        return self.position

    def readinto(self, buffer: memoryview) -> int:
        last = min(self.position + len(buffer), self.size) - 1
        if last < self.position:
            return 0
        data = self.part(self.position, last)
        buffer[: len(data)] = data
        self.position += len(data)
        return len(data)


def start_of(archive: zipfile.ZipFile, name: str, photo_data: int = 3000) -> tuple[bytes, bytes]:
    """The JSON file of an outline up to the photo in it, and the first characters of the photo."""
    data, end = b"", -1
    with archive.open(name) as file:
        while end < 0 or len(data) < end + photo_data:
            if not (more := file.read(4096)):
                break
            data += more
            end = data.find(b'"imageData"')
    if end < 0:
        raise ValueError(f"{name} holds no photo")
    return data[:end], data[end:]


def read_outline(archive: zipfile.ZipFile, name: str) -> dict:
    """The corners of every outline, as shares of the width and the height of the photo.

    One that leaves the photo was drawn on another photo and is left out.
    """
    before, photo = start_of(archive, name)
    shapes = json.loads(before.rstrip().rstrip(b",") + b"}")["shapes"]
    kinds = {shape["shape_type"] for shape in shapes}
    if not kinds or kinds - OUTLINES:
        raise ValueError(f"{name} has no outline, or a strange one: {sorted(kinds)}")
    text = re.match(rb'"imageData":\s*"([A-Za-z0-9+/]*)', photo)[1]
    with Image.open(io.BytesIO(base64.b64decode(text[: len(text) // 4 * 4]))) as image:
        width, height = image.size  # it stands at the start of an image file
    corners = [np.array(shape["points"], dtype=float) / (width, height) for shape in shapes]
    inside = [c for c in corners if (c > -0.01).all() and (c < 1.01).all()]
    if not inside:
        raise ValueError(f"{name} has no outline that stays in the photo")
    left_out = {"left_out": len(corners) - len(inside)} if len(inside) < len(corners) else {}
    return {"outlines": [np.clip(c, 0, 1).round(4).tolist() for c in inside], **left_out}


# --- from an outline to the pieces of the model -----------------------------------------------


def touched(sore: np.ndarray, rows: int, columns: int) -> np.ndarray:
    """The pieces that the marked pixels touch, shape (rows, columns). `sore` has any size."""
    y, x = np.nonzero(sore)
    pieces = np.zeros((rows, columns), dtype=bool)
    pieces[y * rows // sore.shape[0], x * columns // sore.shape[1]] = True
    return pieces


def pieces_of_outline(outlines: Sequence, rows: int, columns: int, size: int = 1024) -> np.ndarray:
    """The same for the corners of `read_outline`."""
    canvas = np.zeros((size, size), np.uint8)
    corners = [np.round(np.array(outline) * (size - 1)).astype(np.int32) for outline in outlines]
    for corner in corners:  # one after the other, because two that overlap would cancel out
        cv2.fillPoly(canvas, [corner], 1)
    return touched(canvas, rows, columns)


def mask_name(photo: str) -> str:
    """Autooral: the picture of the sore that belongs to a photo."""
    return photo.replace("/data_", "/mask_")


def read_masks(path: str | Path, photos: Sequence[str], rows: int, columns: int) -> np.ndarray:
    """Autooral: the pieces with a sore, shape (photos, rows, columns)."""
    pieces = []
    with zipfile.ZipFile(path) as archive:
        for photo in photos:
            data = np.frombuffer(archive.read(mask_name(photo)), np.uint8)
            pieces.append(touched(cv2.imdecode(data, cv2.IMREAD_GRAYSCALE) > 127, rows, columns))
    return np.stack(pieces)


def load_outlines(path: str | Path, photos: Sequence[str], rows: int, columns: int) -> np.ndarray:
    """OralTriD: the same, from the file that `main` wrote."""
    outlines = json.loads(Path(path).read_text(encoding="utf-8"))
    return np.stack([pieces_of_outline(outlines[p]["outlines"], rows, columns) for p in photos])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read the outlines of the sores in OralTriD.")
    parser.add_argument("--zip", default=None, help="the downloaded file, if there is one")
    parser.add_argument("--config", default="configs/outside.yaml")
    parser.add_argument("--splits", default="splits/oraltrid.csv")
    parser.add_argument("--out", default="local_assets/oraltrid/outlines.json")
    args = parser.parse_args(argv)

    collection = load_config(args.config)["outside"]["oraltrid"]
    photos = pd.read_csv(args.splits, keep_default_na=False)["file"].tolist()
    out = Path(args.out)
    # A second start goes on where the first one stopped.
    done = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    if args.zip:
        check_zip(args.zip, collection["checksum"])
    web = None if args.zip else WebFile(collection["download"])
    source = args.zip or io.BufferedReader(web, BLOCK)
    out.parent.mkdir(parents=True, exist_ok=True)
    problems = []
    try:
        with zipfile.ZipFile(source) as archive:
            for number, photo in enumerate(photos, start=1):
                if photo not in done:
                    annotation = PurePosixPath(photo.replace("/Images/", "/Annotations/"))
                    name = annotation.with_suffix(".json").as_posix()
                    try:
                        done[photo] = read_outline(archive, name)
                    except ValueError as problem:
                        problems.append(str(problem))
                if number % 100 == 0 or number == len(photos):
                    used = f", {web.received / 1e6:.0f} MB read" if web else ""
                    print(f"{number} of {len(photos)} photos{used}", flush=True)
    finally:
        out.write_text(json.dumps(done), encoding="utf-8")
        print(f"the outlines of {len(done)} photos written to {out}", flush=True)
    mixed = [photo for photo, found in done.items() if "left_out" in found]
    print(f"{len(mixed)} photos have an outline that belongs to another photo: {mixed}")
    print("\n".join(problems))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
