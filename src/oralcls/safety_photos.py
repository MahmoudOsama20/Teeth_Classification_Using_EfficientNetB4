"""Get the photos for the checks of the app, see `oralcls.safety`.

    python -m oralcls.safety_photos

It downloads the photos that `splits/safety.csv` lists, about 600 MB, and keeps a small copy of
each, about 240 MB in all: squashed to 256x256, which is how the app sees a photo. A second start
goes on where the first one stopped. `configs/safety.yaml` describes the collections, and the column
`use` says what a photo is for:

- `learn`: the checks learn from it.
- `try`: to see how well a check does before the test. Nothing learns from it.
- `test`: only for the test.

    python -m oralcls.safety_photos --plan

makes the list again. It takes one photo of every healthy person, so that nobody counts twice.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import tarfile
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import zipfile
import zlib
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
import pandas as pd

from oralcls.config import load_config
from oralcls.data.transforms import squash
from oralcls.outlines import BROKEN, WebFile, trusted
from oralcls.outside import ENDINGS, check_zip

COLUMNS = ["photo", "collection", "kind", "person", "use", "file"]
KINDS = {"01": "Healthy", "02": "Variation", "03": "OPMD", "04": "Cancer"}  # numbers of the folders
SICK = ("OPMD", "Cancer")  # OPMD: a change that can turn into cancer
FACES = ("Faces", "Faces_easy")


def is_photo(name: str) -> bool:
    """Not a folder, a table or one of the hidden files that a Mac adds."""
    return name.lower().endswith(ENDINGS) and not PurePosixPath(name).name.startswith("._")


# --- which photos -----------------------------------------------------------------------------


def one_of_each(photos: pd.DataFrame, seed: int) -> pd.DataFrame:
    """One random photo of every person."""
    return photos.sample(frac=1, random_state=seed).drop_duplicates("person").sort_values("file")


def plan_code(names: Iterable[str], people: int, seed: int) -> pd.DataFrame:
    """CODE keeps its photos in <kind>/<person>/<without or with outlines drawn on them>/."""
    rows = []
    for name in sorted(names):
        parts = PurePosixPath(name).parts
        plain = len(parts) == 5 and "".join(parts[3].split()).lower().startswith("unannotated")
        if plain and is_photo(name):
            rows.append({"file": name, "kind": KINDS[parts[1][:2]], "person": parts[2]})
    photos = pd.DataFrame(rows)
    with_more = set(photos["person"][photos["kind"] != "Healthy"])
    healthy = one_of_each(photos[~photos["person"].isin(with_more)], seed)
    sick = photos[photos["kind"].isin(SICK)]
    learn = healthy.sample(people, random_state=seed).sort_values("file")
    return pd.concat([learn.assign(use="learn"), sick.assign(use="try")])


def person_of(name: str) -> str:
    """SMART-OM: who a photo shows. The names are written in many ways.

    There are two groups of people, R and W, and some numbers are in both. A name without a letter
    that says which part of the mouth it shows, such as `8 - LB.jpg`, belongs to R.
    """
    stem = PurePosixPath(name).stem.upper().strip()
    if cancer := re.fullmatch(r"CA\s*(\d+)", stem):
        return f"Ca {cancer[1]}"
    if re.fullmatch(r"\d+", stem):
        return stem
    found = re.match(r"(?:SMITA)?0*(\d+(?:-\d+)?)(?:[\s_-]*([RW])(?![A-Z]))?", stem)
    if not found:
        raise ValueError(f"Whose photo is {name}?")
    return found[1] + (found[2] or "R")


def plan_smart_om(names: Iterable[str], seed: int) -> pd.DataFrame:
    """SMART-OM keeps them in <kind>/01. Unannotated/<part of the mouth>/. All are for the test."""
    rows = []
    for name in sorted(names):
        parts = PurePosixPath(name).parts
        if len(parts) == 5 and parts[2].endswith("Unannotated") and is_photo(name):
            rows.append({"file": name, "kind": KINDS[parts[1][:2]], "person": person_of(name)})
    photos = pd.DataFrame(rows)
    sick = set(photos["person"][photos["kind"].isin(SICK)])
    healthy = photos[(photos["kind"] == "Healthy") & ~photos["person"].isin(sick)]
    rest = photos[photos["kind"] != "Healthy"]
    return pd.concat([one_of_each(healthy, seed), rest]).assign(use="test")


def plan_caltech(names: Iterable[str], each: int, faces: int, seed: int) -> pd.DataFrame:
    """Caltech-101 has a folder per kind of thing. A kind is only in one half, faces in the test."""
    rows = [
        {"file": name, "person": PurePosixPath(name).parts[-2]}
        for name in sorted(names)
        if is_photo(name) and "BACKGROUND" not in name  # pictures of anything
    ]
    photos = pd.DataFrame(rows).sample(frac=1, random_state=seed)
    kinds = sorted(set(photos["person"]) - set(FACES))
    learn, face = photos["person"].isin(kinds[::2]), photos["person"].isin(FACES)
    photos["use"] = np.where(learn, "learn", "test")
    photos["kind"] = np.where(face, "Face", "Thing")
    taken = photos.groupby("person").cumcount() < np.where(face, faces, each)
    return photos[taken].sort_values(["use", "file"])


def plan_isic(learn: Sequence[dict], test: Iterable[dict], count: int) -> pd.DataFrame:
    """Close-ups of skin. The test takes `count` people from hospitals that nothing learned from."""
    known = {photo["attribution"] for photo in learn}
    rows = [{"file": p["isic_id"], "person": p["isic_id"], "use": "learn"} for p in learn]
    people: set[str] = set()
    for photo in test:
        person = photo["metadata"]["clinical"]["patient_id"]
        if photo["attribution"] in known or person in people:
            continue
        people.add(person)
        rows.append({"file": photo["isic_id"], "person": person, "use": "test"})
        if len(people) == count:
            return pd.DataFrame(rows).assign(kind="Skin")
    raise ValueError(f"Only {len(people)} people for the test instead of {count}")


def with_names(collection: str, photos: pd.DataFrame) -> pd.DataFrame:
    """Numbers the photos of a collection. That is what their small copies are called."""
    names = [f"{collection}_{number:04d}" for number in range(1, len(photos) + 1)]
    return photos.assign(photo=names, collection=collection)[COLUMNS]


# --- off the web ------------------------------------------------------------------------------


def download(url: str, tries: int = 4, wait: float = 1.0) -> bytes:
    """A small file or the answer of a web page."""
    request = urllib.request.Request(url, headers={"User-Agent": "python-photo-reader"})
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(request, timeout=60, context=trusted()) as answer:
                return answer.read()
        except BROKEN:
            if attempt + 1 == tries:
                raise
            time.sleep(wait * 5**attempt)
    raise AssertionError("not reached")


def in_parallel(url: str, read: Callable, jobs: Iterable, workers: int = 4) -> Iterator[bytes]:
    """The results of `read(web, job)` in the order of the jobs. Every thread asks for itself."""
    own = threading.local()

    def one(job: object) -> bytes:
        if not hasattr(own, "web"):
            own.web = WebFile(url, wait=0.2)
        return read(own.web, job)

    with ThreadPoolExecutor(workers) as pool:
        yield from pool.map(one, jobs)


def save_file(url: str, path: Path, part: int = 1 << 22) -> None:
    """A large file that is needed as a whole. It comes in parts, so a break costs only one."""
    size = WebFile(url).size
    jobs = [(first, min(first + part, size) - 1) for first in range(0, size, part)]
    with path.open("wb") as file:
        for data in in_parallel(url, lambda web, job: web.part(*job), jobs):
            file.write(data)


def read_member(web: WebFile, entry: zipfile.ZipInfo) -> bytes:
    """One file of a zip file on the web, with a single question to the server."""
    spare = 1024  # the header in front of the data may be longer than the list of files says
    size = 30 + len(entry.filename.encode()) + spare + entry.compress_size
    block = web.part(entry.header_offset, min(entry.header_offset + size, web.size) - 1)
    names = int.from_bytes(block[26:28], "little") + int.from_bytes(block[28:30], "little")
    data = block[30 + names : 30 + names + entry.compress_size]
    if entry.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(data, -zlib.MAX_WBITS)
    if block[:4] != b"PK\x03\x04" or zlib.crc32(data) != entry.CRC:
        raise ValueError(f"{entry.filename} arrived damaged")
    return data


def list_zip(web: WebFile) -> dict[str, zipfile.ZipInfo]:
    with zipfile.ZipFile(io.BufferedReader(web, 1 << 20)) as archive:
        return {entry.filename: entry for entry in archive.infolist()}


def from_web_zip(url: str, files: Sequence[str]) -> Iterator[bytes]:
    """Files out of a zip file on the web, in their order, without the rest of it."""
    entries = list_zip(WebFile(url)) if files else {}
    yield from in_parallel(url, read_member, [entries[name] for name in files])


def caltech_names(path: str | Path) -> list[str]:
    with zipfile.ZipFile(path) as archive, open_caltech(archive) as photos:
        return [member.name for member in photos if member.isfile()]


def open_caltech(archive: zipfile.ZipFile) -> tarfile.TarFile:
    """Its photos are in a second archive inside of the first one."""
    names = [PurePosixPath(name) for name in archive.namelist()]
    (inside,) = [name for name in names if name.name == "101_ObjectCategories.tar.gz"]
    return tarfile.open(fileobj=archive.open(inside.as_posix()), mode="r|gz")


def from_caltech(path: str | Path, files: Sequence[str]) -> Iterator[tuple[str, bytes]]:
    """The photos with their names, in the order of the archive."""
    wanted = set(files)
    with zipfile.ZipFile(path) as archive, open_caltech(archive) as photos:
        for member in photos:
            if member.name in wanted:
                yield member.name, photos.extractfile(member).read()


def search_isic(url: str, query: str) -> Iterator[dict]:
    page = f"{url}/images/search/?" + urllib.parse.urlencode({"query": query, "limit": 100})
    while page:
        answer = json.loads(download(page))
        yield from answer["results"]
        page = answer["next"]


def from_isic(url: str, files: Sequence[str], workers: int = 4) -> Iterator[bytes]:
    """The small version of every photo, 256 pixels at its longer side."""

    def read(name: str) -> bytes:
        about = json.loads(download(f"{url}/images/{name}/"))
        return download(about["files"]["thumbnail_256"]["url"])

    with ThreadPoolExecutor(workers) as pool:
        yield from pool.map(read, files)


# --- small copies -----------------------------------------------------------------------------


def save_copy(data: bytes, path: Path) -> None:
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"The photo for {path.name} is damaged")
    path.write_bytes(cv2.imencode(".png", squash(image))[1].tobytes())


def get_photos(photos: pd.DataFrame, folder: Path, read: Callable) -> None:
    """Save a small copy of every photo that is not there yet. `read` gets names and gives files."""
    folder.mkdir(parents=True, exist_ok=True)
    missing = photos[[not (folder / f"{name}.png").exists() for name in photos["photo"]]]
    for number, (name, data) in enumerate(
        zip(missing["photo"], read(missing["file"].tolist()), strict=True), start=1
    ):
        save_copy(data, folder / f"{name}.png")
        if number % 50 == 0 or number == len(missing):
            print(f"  {number} of {len(missing)}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Get the photos for the checks of the app.")
    parser.add_argument("--config", default="configs/safety.yaml")
    parser.add_argument("--plan", action="store_true", help="choose the photos again")
    parser.add_argument("--caltech", default=None, help="caltech-101.zip, if it is there already")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    options, seed = config["safety"], config["seed"]
    web, folder, table = options["collections"], Path(options["folder"]), Path(options["photos"])
    folder.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=folder) as temporary:
        caltech = args.caltech

        def caltech_zip() -> str:
            nonlocal caltech
            if caltech is None:
                caltech = str(Path(temporary) / "caltech-101.zip")
                save_file(web["caltech"]["download"], Path(caltech))
            check_zip(caltech, web["caltech"]["checksum"])
            return caltech

        if args.plan:
            skin = web["isic"]
            found = {
                "code": plan_code(
                    list_zip(WebFile(web["code"]["download"])), web["code"]["healthy_people"], seed
                ),
                "smart_om": plan_smart_om(list_zip(WebFile(web["smart_om"]["download"])), seed),
                "caltech": plan_caltech(
                    caltech_names(caltech_zip()),
                    web["caltech"]["photos_per_kind"],
                    web["caltech"]["photos_per_kind_of_face"],
                    seed,
                ),
                "isic": plan_isic(
                    list(search_isic(skin["download"], skin["learn"])),
                    search_isic(skin["download"], skin["test"]),
                    skin["test_people"],
                ),
            }
            photos = pd.concat([with_names(name, chosen) for name, chosen in found.items()])
            photos.to_csv(table, index=False, lineterminator="\n")
            print(f"{len(photos)} photos written to {table}", flush=True)

        photos = pd.read_csv(table, dtype=str, keep_default_na=False)

        def read_caltech(files: list[str]) -> Iterator[bytes]:
            if files:
                found = dict(from_caltech(caltech_zip(), files))
                yield from (found[name] for name in files)

        ways = {
            "isic": lambda files: from_isic(web["isic"]["download"], files),
            "caltech": read_caltech,
            "smart_om": lambda files: from_web_zip(web["smart_om"]["download"], files),
            "code": lambda files: from_web_zip(web["code"]["download"], files),
        }
        for name, read in ways.items():
            chosen = photos[photos["collection"] == name]
            print(f"{web[name]['title']}: {len(chosen)} photos", flush=True)
            get_photos(chosen, folder, read)
    print(photos.groupby(["collection", "use", "kind"]).size().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
