"""Put the app on the internet, at Hugging Face.

    hf auth login                                       # once, it opens the browser
    python scripts/publish_space.py                     # only you can open the page
    python scripts/check_space.py                       # compare it with the app on this computer
    python scripts/publish_space.py --public            # now everybody can open it

    python scripts/publish_space.py --to some_folder    # uploads nothing, only copies its files

The page needs an account that is older than 30 days, with an e-mail address that was confirmed. It
gets two folders there. The one with the model stays private. The page opens it at /model, so
visitors can use the model but can't copy it. The other one is the page, with the code and the four
free example photos. After a change, run the second command again: it replaces the files.

Needs the `app` extra, and the model of the app in `outputs/`.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
NAME = "mouth-photo-check"
FREE_PLACE = "zero-a10g"
ABOUT = "outputs/online/page.json"  # what `check_space.py` has to know, not in git
MODEL_FILES = {
    "model.safetensors": "outputs/ulcers/app/model.safetensors",
    "model.json": "outputs/ulcers/app/model.json",
    "checks.npz": "outputs/safety/checks.npz",
}
KEY = re.compile(rb"hf_[A-Za-z0-9]{20}|KAGGLE_KEY|ghp_[A-Za-z0-9]{20}|github_pat_")


# --- what is uploaded -------------------------------------------------------------------------


def model_files(root: Path = ROOT) -> dict[str, Path]:
    return {name: root / path for name, path in MODEL_FILES.items()}


def page_files(root: Path = ROOT) -> dict[str, Path]:
    """Every file of the page, by its name there. Nothing else is uploaded."""
    folders = {
        "": [root / "app/space" / name for name in ("README.md", "app.py", "requirements.txt")],
        "configs/": [root / "configs" / name for name in ("app.yaml", "data.yaml")],
        "examples/": sorted((root / "app/examples").iterdir()),
    }
    files = {start + file.name: file for start, those in folders.items() for file in those}
    files["LICENSE"] = root / "LICENSE"
    code = root / "src"
    files |= {f.relative_to(code).as_posix(): f for f in sorted(code.glob("oralcls/**/*.py"))}
    return files


def problems(files: dict[str, Path]) -> list[str]:
    """Why these files can't be uploaded. The page is for everybody, so it is checked first."""
    found = [f"{file} is missing" for file in files.values() if not file.is_file()]
    for name, file in files.items():
        if file.suffix not in (".py", ".md", ".txt", ".yaml", ".jpg", ""):
            found.append(f"{name} is not a file for a page that everybody can open")
        elif file.is_file() and KEY.search(file.read_bytes()):
            found.append(f"{name} has something like a password in it")
    return found


# --- at Hugging Face --------------------------------------------------------------------------


def upload(api: HfApi, name: str, kind: str, files: dict[str, Path]) -> str:
    """Make a folder there the same as `files`. Returns the name of this version."""
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete

    there = set(api.list_repo_files(name, repo_type=kind)) - {".gitattributes"}
    changes = [CommitOperationAdd(there_as, str(file)) for there_as, file in files.items()]
    changes += [CommitOperationDelete(old) for old in sorted(there - set(files))]
    commit = api.create_commit(name, changes, repo_type=kind, commit_message="Update the app")
    return commit.oid


def publish(api: HfApi, owner: str, root: Path = ROOT) -> tuple[str, str]:
    """Upload the model and the page. Returns the name of the page and of its version."""
    from huggingface_hub import Volume

    model, page = f"{owner}/{NAME}-model", f"{owner}/{NAME}"
    print(f"1. The model, in a private folder: {model}", flush=True)
    api.create_repo(model, repo_type="model", private=True, exist_ok=True)
    if not api.model_info(model).private:
        raise SystemExit(f"Stopped, because everybody can open {model}. Make it private first.")
    upload(api, model, "model", model_files(root))

    print(f"2. The page: {page}", flush=True)
    volume = Volume(type="model", source=model, mount_path="/model", read_only=True)
    api.create_repo(
        page,
        repo_type="space",
        private=True,
        exist_ok=True,
        space_sdk="gradio",
        space_hardware=FREE_PLACE,
        space_volumes=[volume],
    )
    # A page that was there already keeps its settings, so look at them again.
    now = api.get_space_runtime(page)
    if [one.source for one in now.volumes or []] != [model]:
        api.set_space_volumes(page, [volume])
    if now.requested_hardware != FREE_PLACE:
        api.request_space_hardware(page, FREE_PLACE)
    return page, upload(api, page, "space", page_files(root))


def wait(api: HfApi, page: str, version: str, minutes: float = 25, pause: float = 10) -> str:
    """Until this version of the page runs or fails. Returns its last state."""
    begin, last = time.monotonic(), ""
    while time.monotonic() - begin < 60 * minutes:
        try:
            now = api.get_space_runtime(page)
        except Exception as error:  # the internet was away for a moment
            print(f"   {time.strftime('%H:%M')} no answer: {type(error).__name__}", flush=True)
            time.sleep(pause)
            continue
        stage = str(getattr(now.stage, "value", now.stage))
        if stage != last:
            print(f"   {time.strftime('%H:%M')} {stage.lower().replace('_', ' ')}", flush=True)
            last = stage
        if stage == "RUNNING" and now.raw.get("sha") == version:
            return stage
        # Right after the upload it can still say what was wrong with the version before.
        wrong = stage.endswith("ERROR") or stage in ("NO_APP_FILE", "PAUSED", "STOPPED")
        if wrong and time.monotonic() - begin > 6 * pause:
            return stage
        time.sleep(pause)
    return last


def last_words(api: HfApi, page: str, stage: str, lines: int = 40) -> str:
    try:
        log = list(api.fetch_space_logs(page, build=stage in ("BUILD_ERROR", "CONFIG_ERROR")))
    except Exception as error:
        return f"(no log: {error})"
    return "\n".join(line.rstrip() for line in log[-lines:])


def open_for_everybody(api: HfApi, owner: str) -> str:
    model, page = f"{owner}/{NAME}-model", f"{owner}/{NAME}"
    if not api.model_info(model).private:
        raise SystemExit(f"Stopped, because everybody can open {model}. Make it private first.")
    api.update_repo_settings(page, repo_type="space", private=False)
    return page


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Put the app on the internet.")
    what = parser.add_mutually_exclusive_group()
    what.add_argument("--public", action="store_true", help="let everybody open the page")
    what.add_argument("--to", help="only copy the files of the page into this folder")
    args = parser.parse_args(argv)

    if wrong := problems(page_files()):
        print("Nothing was uploaded:", *wrong, sep="\n  ")
        return 1
    if args.to:
        for name, file in page_files().items():
            (Path(args.to) / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, Path(args.to) / name)
        print(f"The files of the page are in {args.to}")
        return 0
    if missing := [str(file) for file in model_files().values() if not file.is_file()]:
        print("Nothing was uploaded, the model is missing:", *missing, sep="\n  ")
        return 1

    from huggingface_hub import HfApi
    from huggingface_hub.errors import HfHubHTTPError, LocalTokenNotFoundError

    api = HfApi()
    try:
        me = api.whoami()
    except (LocalTokenNotFoundError, HfHubHTTPError) as error:
        print(f"Hugging Face doesn't know who you are. Run this first: hf auth login\n({error})")
        return 1
    owner = me["name"]
    print(f"Your account at Hugging Face: {owner}")

    try:
        if args.public:
            page = open_for_everybody(api, owner)
            print(f"Everybody can open it now: https://huggingface.co/spaces/{page}")
            return 0
        page, version = publish(api, owner)
    except HfHubHTTPError as error:
        print(f"\nHugging Face said no:\n{error.server_message or error}")
        print("Is it about your login? Then log in again: hf auth login")
        print("Is it about paying? Then this account can't have a free page for the app now.")
        return 1

    print("3. Hugging Face builds the page. The first time this takes 5 to 10 minutes.", flush=True)
    stage = wait(api, page, version)
    about = {"page": page, "address": api.space_info(page).host, "version": version, "stage": stage}
    Path(ROOT / ABOUT).parent.mkdir(parents=True, exist_ok=True)
    Path(ROOT / ABOUT).write_text(json.dumps(about, indent=2) + "\n", encoding="utf-8")
    if stage != "RUNNING":
        words = last_words(api, page, stage)
        (ROOT / ABOUT).with_name("log.txt").write_text(words, encoding="utf-8")
        print(f"\nThe page doesn't run ({stage}). The end of its log:\n{words}")
        return 1
    print(f"\nIt runs. Only you can open it: https://huggingface.co/spaces/{page}")
    print("Now compare it with the app on this computer: python scripts/check_space.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
