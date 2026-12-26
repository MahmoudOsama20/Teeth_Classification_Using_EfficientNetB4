"""Check the rules for the page on the internet. They were set before it was there.

    python scripts/check_space.py                                    # 20 minutes, 15 are waiting
    python scripts/check_space.py --address http://127.0.0.1:7861    # a page on this computer

Asks the page about 100 photos and compares its answers with those of the app on this computer.
Then it waits 15 minutes and looks whether the photos are gone. It also tries to get files that
nobody should get. As long as the page is private it needs `hf auth login`. The photos are those of
OralTriD (https://zenodo.org/records/15702341, CC BY 4.0), never our own ones.

The rules (see reports/online.md): the same answer for all 100 photos, and no number that differs
by more than 1 point. An answer within 10 seconds. After 15 minutes the photo is gone, the page says
where photos go, and nobody can copy the model. Nothing private can be seen by everybody. That the
page works on a phone needs eyes. Needs the `app` extra.
"""

from __future__ import annotations

import argparse
import json
import re
import tempfile
import time
from html import escape, unescape
from pathlib import Path

import httpx
import numpy as np
from check_app import Visitor, as_from_a_phone
from publish_space import ABOUT, ROOT, page_files

from oralcls import app_words as words
from oralcls import safety
from oralcls.config import load_config
from oralcls.data.dedup import read_rgb

FILE = "/gradio_api/file="
NOT_FOR_VISITORS = (
    *("/model/model.safetensors", "/model/model.json", "/model/checks.npz", "/proc/self/environ"),
    *("/home/user/app/app.py", "app.py", "configs/app.yaml", "../../../model/model.safetensors"),
    *("outputs/ulcers/app/model.safetensors", "examples/examples.yaml", "/etc/passwd"),
)


def photos_to_ask(folder: Path) -> list[tuple[str, bytes]]:
    """100 photos, spread over the whole collection. Every tenth is as large as from a phone."""
    files = sorted(folder.glob("*.jpg"))
    chosen = files[:: len(files) // 100][:100]
    if len(chosen) < 100:
        raise SystemExit(f"There are no 100 photos in {folder}")
    return [
        (file.name, as_from_a_phone(file, i // 10) if i % 10 == 0 else file.read_bytes())
        for i, file in enumerate(chosen)
    ]


def expected(photos: list[tuple[str, bytes]]) -> list[tuple[str, np.ndarray]]:
    """What the app on this computer says."""
    app = load_config(ROOT / "configs/app.yaml")["app"]
    model, checks = ROOT / "outputs/ulcers/app", ROOT / "outputs/safety/checks.npz"
    screener = safety.Screener.load(model, checks, app)
    answers = []
    with tempfile.TemporaryDirectory() as folder:
        for name, data in photos:
            (Path(folder) / name).write_bytes(data)
            answers.append(screener(read_rgb(Path(folder) / name)))
    return answers


def shown_numbers(table: str) -> dict[str, int]:
    """The percentages in the table of the page. "<1%" counts as 0."""
    rows = re.findall(r"<tr><td>(.*?)</td>.*?<bdi[^>]*>(.*?)%</bdi>", table)
    return {unescape(name): int(unescape(much).replace("<1", "0")) for name, much in rows}


def files_in(value: object) -> set[str]:
    """The names of all files that the server mentions in an answer."""
    if isinstance(value, dict):
        found = {value["path"]} if isinstance(value.get("path"), str) else set()
        return found.union(*(files_in(part) for part in value.values()))
    if isinstance(value, list):
        return set().union(*(files_in(part) for part in value))
    return set()


class Guest(Visitor):
    """A visitor who also remembers the files that the server made for them."""

    def __init__(self, client: httpx.Client) -> None:
        super().__init__(client)
        self.files: set[str] = set()
        config = client.get("/config").json()
        ids = {part["props"].get("elem_id"): part["id"] for part in config["components"]}
        drawn = [c for c in config["dependencies"] if c["outputs"][:1] == [ids["heatmap"]]]
        self.events["heatmap", "draw"] = (drawn[0]["id"], len(drawn[0]["inputs"]))

    def do(self, part: str, event: str, value: object = None, details: object = None) -> list:
        answer = super().do(part, event, value, details)
        self.files |= files_in(value) | files_in(answer)
        return answer


def text_at_the_bottom(client: httpx.Client, language: str) -> str:
    """What a new visitor with this language reads below the page."""
    client.headers["accept-language"] = language
    config = client.get("/config").json()
    visitor = Visitor(client)
    load = next(c for c in config["dependencies"] if c["targets"][0][1] == "load")
    visitor.events["page", "load"] = (load["id"], 0)
    parts = visitor.do("page", "load")
    return next(p for p in reversed(parts) if isinstance(p, str) and "small" in p)


def save(result: dict, out: str) -> None:
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    Path(out).write_text(text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Check the rules for the page on the internet.")
    parser.add_argument("--address", help="of a page on this computer, without a login")
    parser.add_argument("--photos", default="local_assets/oraltrid/training")
    parser.add_argument("--minutes", type=float, default=15, help="to wait for the last rule")
    parser.add_argument("--out", default=str(ROOT / Path(ABOUT).with_name("check.json")))
    args = parser.parse_args()

    headers, page = {}, None
    if not args.address:
        from huggingface_hub import get_token

        about = json.loads((ROOT / ABOUT).read_text(encoding="utf-8"))
        args.address, page = about["address"], about["page"]
        if token := get_token():
            headers["x-hf-authorization"] = f"Bearer {token}"
    client = httpx.Client(base_url=args.address, headers=headers, timeout=120)
    result: dict[str, object] = {"address": args.address, "day": time.strftime("%Y-%m-%d %H:%M")}

    print("The app on this computer answers 100 photos ...", flush=True)
    photos = photos_to_ask(Path(args.photos))
    right = expected(photos)

    print(f"Now the page at {args.address} ...", flush=True)
    guest = Guest(client)
    same, others, seconds, heatmaps, far = 0, [], [], [], []
    for i, ((name, data), (outcome, chances)) in enumerate(zip(photos, right, strict=True)):
        problem = guest.add(name, data)
        begin = time.perf_counter()
        card, table = guest.ask()
        seconds.append(time.perf_counter() - begin)
        say = safety.words_for(outcome, chances)
        numbers = shown_numbers(table)
        here = shown_numbers(words.shares_html(chances, "en"))
        shows = outcome in words.SHOWS_MORE
        far += [abs(numbers[name] - here[name]) for name in here if name in numbers]
        good = f"<h2>{escape(say.title)}</h2>" in card and not problem
        good &= set(numbers) == (set(here) if shows else set())
        same += good
        if not good:
            others.append({"photo": name, "here": outcome, "there": card, "problem": problem})
        if shows and len(heatmaps) < 10:
            begin = time.perf_counter()
            drawn = guest.do("heatmap", "draw")
            heatmaps.append((time.perf_counter() - begin) if files_in(drawn) else None)
        if (i + 1) % 20 == 0:
            print(f"  {i + 1} photos, {same} with the same answer", flush=True)
    result |= {
        "same answers": same,
        "other answers": others,
        "numbers compared": len(far),
        "numbers that differ": sum(points > 0 for points in far),
        "largest difference in points": max(far),
        "seconds for an answer, median": round(float(np.median(seconds)), 2),
        "seconds for an answer, longest": round(max(seconds), 2),
        "seconds for a heatmap": [t and round(t, 2) for t in heatmaps],
    }
    print(f"Rule 1: {same} of 100 answers are the same, largest difference {max(far)} points")
    print(f"Rule 2: median {np.median(seconds):.1f} s, longest {max(seconds):.1f} s", flush=True)
    save(result, args.out)

    bottoms = {language: text_at_the_bottom(client, language) for language in words.LANGUAGES}
    said = {lang: escape(words.PAGE[lang]["privacy online"]) in bottoms[lang] for lang in bottoms}
    seen = [file for file in sorted(guest.files) if client.get(FILE + file).status_code == 200]
    open_files = [f for f in NOT_FOR_VISITORS if client.get(FILE + f).status_code < 400]
    result |= {"says where photos go": said, "private files that it gave": open_files}
    print(f"Rule 3: says where photos go: {said}; private files that it gave: {open_files}")
    if page:
        nobody = httpx.Client(timeout=60, follow_redirects=True)
        where = f"https://huggingface.co/{page}-model/resolve/main/"
        got = [n for n in ("model.safetensors", "checks.npz") if nobody.get(where + n).is_success]
        from huggingface_hub import HfApi

        there = set(HfApi().list_repo_files(page, repo_type="space")) - {".gitattributes"}
        unknown = sorted(there ^ set(page_files()))
        result |= {"model files for everybody": got, "files that should not be there": unknown}
        print(f"Rule 6: model files for everybody: {got}; other files than planned: {unknown}")

    files = {Path(file).name for file in seen}
    print(
        f"{len(files)} pictures can be opened now. Waiting {args.minutes:g} minutes ...", flush=True
    )
    time.sleep(60 * args.minutes)
    examples = {file.name for file in page_files().values()}
    left = [file for file in seen if client.get(FILE + file).status_code == 200]
    left = [file for file in left if Path(file).name not in examples]
    again = Guest(client)
    again.add(*photos[1])
    alive = bool(again.ask()[0])
    result |= {"pictures before": len(seen), "pictures left": left, "still answers": alive}
    print(f"Rule 3: pictures left after {args.minutes:g} minutes: {len(left)}")
    print(f"The page still answers: {alive}")

    save(result, args.out)
    print(f"Everything is in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
