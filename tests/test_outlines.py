"""Checks how the outlines of the sores are read, and which pieces of a photo they touch."""

import base64
import hashlib
import io
import json
import re
import urllib.error
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

cv2 = pytest.importorskip("cv2")
pytest.importorskip("threadpoolctl")

from oralcls import outlines  # noqa: E402
from oralcls.outlines import (  # noqa: E402
    WebFile,
    load_outlines,
    pieces_of_outline,
    read_masks,
    read_outline,
    touched,
)

CORNERS = [[30, 20], [150, 20], [150, 100]]  # in a photo of 300 x 200 pixels


def annotation(*shapes: list, kind: str = "polygon", photo_format: str = "JPEG") -> bytes:
    """A file like those of Labelme, with a photo in it that can't be made much smaller."""
    noise = np.random.default_rng(0).integers(0, 256, (200, 300, 3), dtype=np.uint8)
    Image.fromarray(noise).save(photo := io.BytesIO(), photo_format)
    content = {
        "version": "5.5.0",
        "shapes": [{"label": "OBC", "points": points, "shape_type": kind} for points in shapes],
        "imagePath": "photo.jpg",
        "imageData": base64.b64encode(photo.getvalue()).decode(),
        "imageHeight": 1,  # not used, because it was wrong for some photos
    }
    return json.dumps(content, indent=2).encode()


def zip_of(files: dict[str, bytes]) -> bytes:
    with zipfile.ZipFile(data := io.BytesIO(), "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return data.getvalue()


def opened(files: dict[str, bytes]) -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BytesIO(zip_of(files)))


@pytest.mark.parametrize("photo_format", ["JPEG", "PNG"])
def test_the_corners_are_shares_of_the_width_and_the_height(photo_format):
    archive = opened({"a.json": annotation(CORNERS, CORNERS[:3], photo_format=photo_format)})
    found = read_outline(archive, "a.json")["outlines"]
    assert found == [[[0.1, 0.1], [0.5, 0.1], [0.5, 0.5]]] * 2


def test_an_outline_of_another_photo_is_left_out():
    larger = [[400, 20], [500, 20], [500, 90]]
    found = read_outline(opened({"a.json": annotation(larger, CORNERS)}), "a.json")
    assert found == {"outlines": [[[0.1, 0.1], [0.5, 0.1], [0.5, 0.5]]], "left_out": 1}
    # A corner may be a little outside, because people click quickly.
    close = read_outline(opened({"a.json": annotation([[-2, 1], [9, 9], [1, 201]])}), "a.json")
    assert close == {"outlines": [[[0, 0.005], [0.03, 0.045], [0.0033, 1]]]}


def test_an_outline_that_was_not_closed_counts_as_well():
    drawn = {
        kind: opened({"a.json": annotation(CORNERS, kind=kind)})
        for kind in ("polygon", "linestrip")
    }
    closed, not_closed = (read_outline(archive, "a.json") for archive in drawn.values())
    assert closed == not_closed


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (annotation(), "no outline"),
        (annotation([[1, 1], [9, 9]], kind="rectangle"), "strange one: .'rectangle'"),
        (annotation([*CORNERS, [330, 100]]), "stays in the photo"),
        (b'{"shapes": []}', "holds no photo"),
    ],
)
def test_a_strange_outline_is_an_error(content, message):
    with pytest.raises(ValueError, match=message):
        read_outline(opened({"a.json": content}), "a.json")


class Server:
    """Answers like a web server that sends the asked part of a file. Every third time it fails."""

    def __init__(self, data: bytes) -> None:
        self.data, self.questions, self.sent = data, 0, 0

    def __call__(self, request, timeout, context=None):
        self.questions += 1
        if self.questions % 3 == 0:
            raise urllib.error.URLError("busy")
        first, last = map(
            int, re.fullmatch(r"bytes=(\d+)-(\d+)", request.headers["Range"]).groups()
        )
        assert first <= last < len(self.data)
        answer = io.BytesIO(self.data[first : last + 1])
        self.sent += last + 1 - first
        answer.status = 206
        answer.headers = {"Content-Range": f"bytes {first}-{last}/{len(self.data)}"}
        return answer


def test_only_the_needed_parts_of_a_file_on_the_web_are_downloaded(monkeypatch):
    server = Server(zip_of({f"{i}.json": annotation(CORNERS) for i in range(8)}))
    monkeypatch.setattr(outlines.urllib.request, "urlopen", server)
    web = WebFile("https://example.org/photos.zip", wait=0)
    assert web.size == len(server.data)
    with zipfile.ZipFile(io.BufferedReader(web, 4096)) as archive:
        assert len(archive.namelist()) == 8
        found = read_outline(archive, "5.json")
    assert found == read_outline(zipfile.ZipFile(io.BytesIO(server.data)), "5.json")
    assert web.received == server.sent < web.size / 10


def test_a_server_that_sends_nothing_or_everything_is_an_error(monkeypatch):
    def broken(request, timeout, context):
        raise urllib.error.URLError("no connection")

    def whole_file(request, timeout, context):
        answer = io.BytesIO(b"everything")
        answer.status, answer.headers = 200, {}
        return answer

    monkeypatch.setattr(outlines.urllib.request, "urlopen", broken)
    with pytest.raises(urllib.error.URLError):
        WebFile("https://example.org/photos.zip", wait=0)
    monkeypatch.setattr(outlines.urllib.request, "urlopen", whole_file)
    with pytest.raises(ValueError, match="only be read as a whole"):
        WebFile("https://example.org/photos.zip", wait=0)


def test_a_sore_is_every_piece_that_it_touches():
    sore = np.zeros((40, 60), dtype=bool)  # pieces of 10 x 10 pixels
    sore[9, 59] = sore[30, 20:41] = True
    expected = np.zeros((4, 6), dtype=bool)
    expected[0, 5] = expected[3, 2:5] = True
    np.testing.assert_array_equal(touched(sore, 4, 6), expected)


def test_outlines_that_overlap_are_one_sore():
    left = [[0, 0.1], [0.55, 0.1], [0.55, 0.95], [0, 0.95]]
    right = [[0.2, 0.05], [0.9, 0.05], [0.9, 0.9], [0.2, 0.9]]
    assert pieces_of_outline([left, right], 4, 4).all()  # some pieces are inside of both


def test_height_and_width_of_an_outline_are_not_mixed_up():
    flat = [[0, 0], [0.6, 0], [0.6, 0.2], [0, 0.2]]
    expected = np.zeros((4, 4), dtype=bool)
    expected[0, :3] = True
    np.testing.assert_array_equal(pieces_of_outline([flat], 4, 4), expected)


def test_the_masks_belong_to_the_photos(tmp_path):
    masks = {}
    for i, (y, x) in enumerate([(0, 0), (3, 1), (2, 3)]):
        mask = np.full((40, 40), 5, np.uint8)  # the black of these pictures is not quite black
        mask[10 * y : 10 * y + 10, 10 * x : 10 * x + 10] = 250
        masks[f"Photos/Val/mask_val/{i}.png"] = cv2.imencode(".png", mask)[1].tobytes()
    (tmp_path / "photos.zip").write_bytes(zip_of(masks))
    order = [f"Photos/Val/data_val/{i}.png" for i in (2, 0, 1)]
    pieces = read_masks(tmp_path / "photos.zip", order, 4, 4)
    assert [np.argwhere(p).tolist() for p in pieces] == [[[2, 3]], [[0, 0]], [[3, 1]]]


def command_for(folder: Path, photos: list[str], files: dict[str, bytes]) -> list[str]:
    """Write a zip file with these outlines, and return how to read those of the photos."""
    data = zip_of(files)
    (folder / "photos.zip").write_bytes(data)
    (folder / "splits.csv").write_text("file\n" + "\n".join(photos) + "\n", encoding="utf-8")
    checksum = "sha256:" + hashlib.sha256(data).hexdigest()
    (folder / "config.yaml").write_text(
        f"outside: {{oraltrid: {{checksum: '{checksum}'}}}}\n", encoding="utf-8"
    )
    places = {"zip": "photos.zip", "config": "config.yaml", "splits": "splits.csv", "out": "o.json"}
    return [word for name, file in places.items() for word in (f"--{name}", str(folder / file))]


def test_the_command_goes_on_where_it_stopped(tmp_path, capsys):
    names = ["OralTriD/OBU/Images/OBU-n1.jpg", "OralTriD/OLK/Images/OLK-n2.JPG"]
    inside = ["OralTriD/OBU/Annotations/OBU-n1.json", "OralTriD/OLK/Annotations/OLK-n2.json"]
    command = command_for(tmp_path, names, {name: annotation(CORNERS) for name in inside})
    out = tmp_path / "o.json"

    assert outlines.main(command) == 0
    found = json.loads(out.read_text(encoding="utf-8"))
    assert list(found) == names
    everything = load_outlines(out, names[::-1], 4, 4)
    assert everything.shape == (2, 4, 4) and (everything[0] == everything[1]).all()

    # The first photo is already there, so it is not read again.
    kept = {names[0]: {"outlines": [[[0, 0], [0.1, 0], [0.1, 0.1]]]}}
    out.write_text(json.dumps(kept), encoding="utf-8")
    assert outlines.main(command) == 0
    assert json.loads(out.read_text(encoding="utf-8")) == {**kept, names[1]: found[names[1]]}
    assert "2 of 2 photos" in capsys.readouterr().out


def test_a_strange_outline_is_reported_at_the_end(tmp_path, capsys):
    names = [f"X/Images/{i}.jpg" for i in range(3)]
    files = {f"X/Annotations/{i}.json": annotation(CORNERS) for i in (0, 2)}
    files["X/Annotations/1.json"] = annotation(CORNERS, kind="circle")
    assert outlines.main(command_for(tmp_path, names, files)) == 1
    assert "1.json has no outline, or a strange one" in capsys.readouterr().out
    assert list(json.loads((tmp_path / "o.json").read_text("utf-8"))) == [names[0], names[2]]


def test_nothing_is_lost_when_the_command_stops(tmp_path):
    names = [f"X/Images/{i}.jpg" for i in range(3)]
    files = {f"X/Annotations/{i}.json": annotation(CORNERS) for i in range(2)}
    with pytest.raises(KeyError):  # the third file is not there
        outlines.main(command_for(tmp_path, names, files))
    assert list(json.loads((tmp_path / "o.json").read_text("utf-8"))) == names[:2]
