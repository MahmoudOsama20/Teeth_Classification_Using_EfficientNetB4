"""All links between the pages of the project lead somewhere."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = ("", "app", "app/space", "docs", "legacy", "notebooks", "reports", "splits")
PAGES = [
    page.relative_to(ROOT).as_posix()
    for folder in FOLDERS
    for page in sorted((ROOT / folder).glob("*.md"))
]
LINK = re.compile(r"\]\(([^)\s]+)\)|<img src=\"([^\"]+)\"")


def anchors(page: Path) -> set[str]:
    """The names that GitHub gives to the headings of a page."""
    heads = re.findall(r"^#+ (.+)$", page.read_text(encoding="utf-8"), re.M)
    return {re.sub(r"[^\w\- ]", "", head.lower()).strip().replace(" ", "-") for head in heads}


@pytest.mark.parametrize("name", PAGES)
def test_links_lead_somewhere(name):
    page = ROOT / name
    for found in LINK.findall(page.read_text(encoding="utf-8")):
        link = found[0] or found[1]
        if link.startswith(("http://", "https://", "mailto:")):
            continue
        path, _, place = link.partition("#")
        file = (page.parent / path).resolve() if path else page
        assert file.exists(), f"{name}: {link}"
        if place:
            assert place in anchors(file), f"{name}: {link}"
