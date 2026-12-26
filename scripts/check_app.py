"""Check the rules for the app that a computer can check. They were set before the app was built.

    python scripts/check_app.py --data-root local_assets/Teeth_Dataset          # 5 minutes
    python scripts/check_app.py --data-root local_assets/Teeth_Dataset --wait   # and 15 to wait

Starts the app with two processor cores and talks to it the way the page does: it sends photos,
taps on them and asks for the answers. The numbers are those of the rules in reports/app.md. Rule 5,
that every step works on a phone, needs eyes. Needs the `app` extra and psutil.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import Counter
from html import escape, unescape
from pathlib import Path

import cv2
import httpx
import numpy as np
import psutil
from PIL import Image

from oralcls import app_words as words
from oralcls import safety
from oralcls.app import open_photo
from oralcls.config import load_config
from oralcls.data.dedup import read_rgb

PORT = 7869


class Visitor:
    """A browser tab without a browser."""

    def __init__(self, client: httpx.Client) -> None:
        self.client, self.name = client, uuid.uuid4().hex
        config = client.get("/config").json()
        ids = {part["props"].get("elem_id"): part["id"] for part in config["components"]}
        self.events = {
            (name, event): (call["id"], len(call["inputs"]))
            for call in config["dependencies"]
            for part, event in call["targets"]
            for name, number in ids.items()
            if name and number == part
        }

    def do(self, part: str, event: str, value: object = None, details: object = None) -> list:
        """Like a click. Returns what the page gets back for all of its parts."""
        number, inputs = self.events[part, event]
        data = [None, value][:inputs]  # the first is the visit, which only the server knows
        about = {"data": data, "fn_index": number, "session_hash": self.name, "trigger_id": None}
        self.client.post("/gradio_api/queue/join", json={**about, "event_data": details})
        where = "/gradio_api/queue/data"
        with self.client.stream("GET", where, params={"session_hash": self.name}) as lines:
            for line in lines.iter_lines():
                message = json.loads(line[5:]) if line.startswith("data:") else {}
                if message.get("msg") == "process_completed":
                    if not message["success"]:
                        raise RuntimeError(f"{part}: {message['output']}")
                    return message["output"]["data"]
        raise RuntimeError(f"No answer from {part}")

    def add(self, name: str, data: bytes) -> str:
        """Returns the part of the page with a problem, or nothing."""
        sent = self.client.post("/gradio_api/upload", files={"files": (name, data)})
        sent.raise_for_status()
        file = {"path": sent.json()[0], "meta": {"_type": "gradio.FileData"}, "orig_name": name}
        return found(self.do("choose", "upload", file), 'class="words problem"')

    def ask(self) -> tuple[str, str]:
        """The card with the answer, and the table with the other diseases."""
        self.do("photo", "select", details={"index": [5, 5], "value": None})
        parts = self.do("show_answer", "click")
        return found(parts, 'class="words card'), found(parts, "<table>")


def found(parts: list, start: str) -> str:
    """The visible part with these characters, or an empty text."""
    for part in parts:
        if isinstance(part, dict):
            part = part.get("value") if part.get("visible", True) else None
        if isinstance(part, str) and start in part:
            return part
    return ""


def as_from_a_phone(file: Path, number: int) -> bytes:
    """The same photo with 12 megapixels, saved lying on its side with a note how to turn it."""
    large = Image.open(file).convert("RGB").resize((3000, 4000), Image.Resampling.BICUBIC)
    way, value = [(Image.Transpose.ROTATE_90, 6), (Image.Transpose.ROTATE_270, 8)][number % 2]
    exif, out = Image.Exif(), io.BytesIO()
    exif[274] = value
    large.transpose(way).save(out, "JPEG", quality=90, exif=exif)
    return out.getvalue()


def photos_to_ask(root: Path, things: Path, seed: int = 0) -> list[tuple[str, bytes]]:
    """100 photos: 60 as they are, 20 like those of a phone on its side, 10 blurry, 10 things."""
    rng = np.random.default_rng(seed)
    files = sorted(file for file in root.rglob("*.jpg") if "_0_" not in file.name)
    chosen = [files[i] for i in rng.choice(len(files), 90, replace=False)]
    photos = [(file.name, file.read_bytes()) for file in chosen[:60]]
    for i, file in enumerate(chosen[60:80]):
        photos.append((f"phone_{file.name}", as_from_a_phone(file, i)))
    for file in chosen[80:]:
        blurry = cv2.GaussianBlur(cv2.cvtColor(read_rgb(file), cv2.COLOR_RGB2BGR), (0, 0), 6)
        photos.append((f"blurry_{file.name}", cv2.imencode(".png", blurry)[1].tobytes()))
    other = sorted(things.glob("caltech_*.png"))
    chosen = [other[i] for i in rng.choice(len(other), 10, replace=False)]
    return photos + [(file.name, file.read_bytes()) for file in chosen]


def bad_files(good: bytes) -> dict[str, tuple[str, bytes]]:
    """Files that should get a message, with the message."""
    giant = io.BytesIO()
    Image.new("1", (30_000, 30_000)).save(giant, "PNG")
    return {
        "a PDF": ("not a photo", b"%PDF-1.7\n" + bytes(2000)),
        "a text": ("not a photo", b"hello"),
        "an empty file": ("not a photo", b""),
        "a HEIC file": ("heic", b"\0\0\0\x18ftypheic" + bytes(2000)),
        "half a photo": ("broken", good[: len(good) // 2]),
        "900 megapixels": ("too large", giant.getvalue()),
        "30 MB": ("too large", good + bytes(30 * 1024**2)),
    }


class Watcher(threading.Thread):
    """Notes every other computer that the programs are connected to, 20 times a second."""

    def __init__(self, programs: list[psutil.Process]) -> None:
        super().__init__(daemon=True)
        self.programs, self.seen = programs, set()

    def run(self) -> None:
        while True:
            for program in self.programs:
                try:
                    links = program.net_connections("inet")
                except psutil.Error:  # it has ended
                    return
                self.seen |= {link.raddr.ip for link in links if link.raddr} - {"127.0.0.1", "::1"}
            time.sleep(0.05)


def main() -> int:
    parser = argparse.ArgumentParser(description="Check the rules for the app.")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--things", default="local_assets/safety", help="photos of things")
    parser.add_argument("--wait", action="store_true", help="also wait until photos are deleted")
    args = parser.parse_args()

    photos = photos_to_ask(Path(args.data_root), Path(args.things))
    app = load_config("configs/app.yaml")["app"]
    tested = safety.Screener.load("outputs/ulcers/app", "outputs/safety/checks.npz", app)
    expected = []
    with tempfile.TemporaryDirectory() as folder:
        for i, (name, data) in enumerate(photos):
            file = Path(folder) / f"{i}{Path(name).suffix}"
            file.write_bytes(data)
            expected.append(tested(read_rgb(file)))
            assert (open_photo(file) == read_rgb(file)).all()
    print("Answers of the tested code:", dict(Counter(str(outcome) for outcome, _ in expected)))

    kept = Path(tempfile.gettempdir()) / f"oralcls_app_{PORT}"
    command = [sys.executable, "-m", "oralcls.app", "--port", str(PORT)]
    # In offline mode the libraries of Hugging Face are quiet, but people start the app without it.
    env = {name: value for name, value in os.environ.items() if name != "HF_HUB_OFFLINE"}
    server = subprocess.Popen(command, stdout=subprocess.DEVNULL, env=env)
    process = psutil.Process(server.pid)
    # In a virtual environment on Windows, a small program starts the real one.
    time.sleep(1)
    everybody = [process, *process.children(recursive=True)]
    watcher = Watcher(everybody)
    watcher.start()
    try:
        for one in everybody:
            one.cpu_affinity([0, 2])
        client = httpx.Client(base_url=f"http://127.0.0.1:{PORT}", timeout=60)
        for _ in range(90):
            try:
                client.get("/config")
                break
            except httpx.TransportError:
                time.sleep(1)

        visitor, right, first, alarms, seconds = Visitor(client), 0, 0, 0, []
        for (name, data), (outcome, chances) in zip(photos, expected, strict=True):
            problem = visitor.add(name, data)
            begin = time.perf_counter()
            card, table = visitor.ask()
            seconds.append(time.perf_counter() - begin)
            say = safety.words_for(outcome, chances)
            title, text = (escape(part) for part in (say.title, say.text))
            shown = outcome in words.SHOWS_MORE
            same = f"<h2>{title}</h2><p>{text}</p>" in card and not problem
            same &= table == (words.shares_html(chances, "en") if shown else "")
            right += same
            if not same:
                print("Another answer:", name, outcome, card, problem)
            if outcome == "cancer":
                alarms += 1
                first += card.split("<h2>")[0].count("<") == 1 and f"<h2>{title}" in card
        print(f"Rule 1: {right} of {len(photos)} answers are the same")
        print(f"Rule 2: the warning is at the top in {first} of {alarms} alarms")
        print(f"Rule 3: median {np.median(seconds):.1f} s, longest {max(seconds):.1f} s")

        for name, (message, data) in bad_files(photos[0][1]).items():
            shown = visitor.add("file.jpg", data)
            good = words.PROBLEMS["en"][message] in unescape(shown)
            print(f"Rule 6: {name}: {'the right message' if good else 'FAILED ' + shown}")

        print(f"Files kept now: {sum(file.is_file() for file in kept.rglob('*'))}", flush=True)
        if args.wait:
            time.sleep(15 * 60)
            left = sum(file.is_file() for file in kept.rglob("*"))
            print(f"Rule 4: files kept after 15 minutes: {left}")
            visitor.add(*photos[0])
            print(f"The app still answers: {bool(visitor.ask()[0])}")
        print(f"Rule 4: connected to other computers: {sorted(watcher.seen) or 'none'}")
    finally:
        for one in reversed(everybody):
            one.terminate()
        psutil.wait_procs(everybody, timeout=10)
        shutil.rmtree(kept, ignore_errors=True)  # the app had no time to do it
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
