"""The app as it runs at Hugging Face. `scripts/publish_space.py` puts it there.

The model is not among the files of the page. It is in a private folder at Hugging Face that only
this page can open, at /model.
"""

import os
import sys

import spaces  # has to come before torch

from oralcls.app import main

MODEL = os.environ.get("MODEL", "/model")


@spaces.GPU(duration=5)
def not_used() -> None:
    """A free page at Hugging Face only starts with a function like this for a graphics card.

    The app has no need for one. The processor answers in a second or two, so nobody has to wait
    until a card is free.
    """


if __name__ == "__main__":
    files = ["--model", MODEL, "--checks", f"{MODEL}/checks.npz", "--examples", "examples"]
    raise SystemExit(main(["--online", *files, *sys.argv[1:]]))
