import os

import cv2
import numpy as np
import pytest
import yaml

gr = pytest.importorskip("gradio")

from PIL import Image  # noqa: E402

from oralcls import app  # noqa: E402
from oralcls import app_words as words  # noqa: E402

LIMITS = {"heatmap": "grad_cam", "cancer_limit": 0.4, "remarks": {"mouth": 0.5}}
CHANCES = np.array([0.9, 0.1, 0, 0, 0, 0, 0])


class FakeScreener:
    def __init__(self, outcome="answer", mouth=0.9):
        self.outcome, self.mouth, self.seen = outcome, mouth, []

    def look(self, image):
        self.seen.append(image.shape)
        return self.outcome, CHANCES, {"mouth": self.mouth}


@pytest.fixture
def photo(tmp_path):
    noise = np.random.default_rng(0).integers(0, 255, (300, 2000, 3), np.uint8)
    path = tmp_path / "photo.jpg"
    Image.fromarray(noise).save(path)
    return path


@pytest.fixture
def folder(tmp_path):
    rows = []
    for name, code in ("one", "CaS"), ("two", "OT"):
        Image.new("RGB", (60, 40), "red").save(tmp_path / f"{name}.jpg")
        rows.append(
            {
                "file": f"{name}.jpg",
                "shows": code,
                "author": "A",
                "licence": "CC BY",
                "page": "https://a",
            }
        )
    (tmp_path / "examples.yaml").write_text(yaml.safe_dump({"examples": rows}), encoding="utf-8")
    return tmp_path


class Page:
    """Calls what the buttons call, and finds a part of the page by its name in `build`."""

    def __init__(self, screener, folder):
        page = app.build(app.Helper(screener, LIMITS), app.load_examples(folder))
        self.calls = {fn.name: fn.fn for fn in page.fns.values() if fn.fn}
        show = self.inside(self.calls["see"])["show"]
        self.parts = {**self.inside(show), **self.inside(self.calls["add"])}

    @staticmethod
    def inside(function):
        cells = zip(function.__code__.co_freevars, function.__closure__, strict=True)
        return {name: cell.cell_contents for name, cell in cells}

    def __getattr__(self, name):
        def call(*args):
            result = self.calls[name](*args)
            named = {id(part): key for key, part in self.parts.items()}
            return {named.get(id(part), part): value for part, value in result.items()}

        return call


def test_opens_a_photo_the_right_way_up(tmp_path):
    lying = Image.new("RGB", (80, 40), "blue")
    lying.putpixel((0, 0), (255, 255, 255))
    exif = Image.Exif()
    exif[274] = 6
    lying.save(tmp_path / "phone.jpg", exif=exif)
    assert app.open_photo(tmp_path / "phone.jpg").shape == (80, 40, 3)


@pytest.mark.parametrize("kind", ["PNG", "WEBP"])
def test_opens_other_formats(tmp_path, kind):
    Image.new("RGBA", (30, 20), "red").save(tmp_path / "photo", kind)
    image = app.open_photo(tmp_path / "photo")
    assert image.shape == (20, 30, 3) and image[0, 0, 0] > 240 and image[0, 0, 2] < 20


def test_opens_a_photo_with_a_second_picture_in_it(tmp_path):
    first, second = (Image.new("RGB", (30, 20), colour) for colour in ("red", "blue"))
    first.save(tmp_path / "phone.jpg", "MPO", save_all=True, append_images=[second])
    image = app.open_photo(tmp_path / "phone.jpg")
    assert image.shape == (20, 30, 3) and image[0, 0, 0] > 240


def refused(path):
    with pytest.raises(app.BadPhoto) as bad:
        app.open_photo(path)
    assert str(bad.value) in words.PROBLEMS["en"]
    return str(bad.value)


def test_refuses_what_is_no_photo(tmp_path, photo):
    pdf = tmp_path / "a.jpg"
    pdf.write_bytes(b"%PDF-1.7 something")
    assert refused(pdf) == "not a photo"
    pdf.write_bytes(b"")
    assert refused(pdf) == "not a photo"
    pdf.write_bytes(b"\0\0\0\x18ftypheic" + bytes(50))
    assert refused(pdf) == "heic"
    assert refused(tmp_path / "missing.jpg") == "gone"
    data = photo.read_bytes()
    pdf.write_bytes(data[: len(data) // 2])
    assert refused(pdf) == "broken"


def test_refuses_what_is_too_large(tmp_path, photo, monkeypatch):
    giant = tmp_path / "giant.png"
    Image.new("1", (20_000, 20_000)).save(giant)
    assert refused(giant) == "too large"
    Image.new("1", (12_000, 9_000)).save(giant)  # below the limit of Pillow
    assert refused(giant) == "too large"
    monkeypatch.setattr(app, "MAX_BYTES", 1000)
    assert refused(photo) == "too large"


def test_shrinks_only_large_photos():
    assert app.shrink(np.zeros((300, 2048, 3), np.uint8)).shape == (150, 1024, 3)
    assert app.shrink(np.zeros((30, 40, 3), np.uint8)).shape == (30, 40, 3)


def test_the_ring_is_around_the_place():
    image = np.full((200, 400, 3), 128, np.uint8)
    marked = app.mark(image, (300, 50))
    changed = np.argwhere((marked != image).any(axis=2))
    middle = (changed.min(axis=0) + changed.max(axis=0)) / 2
    assert middle == pytest.approx([50, 300], abs=1)
    assert (marked[50, 300] == 128).all() and (image == 128).all()


@pytest.mark.parametrize(
    "accepted, language",
    [("ar-EG,ar;q=0.9,en;q=0.8", "ar"), ("fr,en;q=0.5,ar;q=0.4", "en"), ("fr", "en"), (None, "en")],
)
def test_the_first_language(accepted, language):
    assert app.language_of(accepted) == language


def test_the_steps_of_a_visit(photo, folder):
    screener = FakeScreener()
    page = Page(screener, folder)
    start = page.restart(app.Visit("ar"))
    assert start["step_photo"].visible and not start["step_tap"].visible

    added = page.add(app.Visit("ar"), str(photo))
    assert added["step_tap"].visible and not added["show_answer"].visible
    assert added["photo"].shape == (154, 1024, 3)

    tapped = page.tap(added["visit"], type("Tap", (), {"index": (500, 70)}))
    assert tapped["show_answer"].visible and tapped["photo"].shape == (154, 1024, 3)
    assert not screener.seen

    seen = page.see(tapped["visit"])
    assert screener.seen == [(300, 2000, 3)]  # the model gets the photo as it is
    assert seen["step_answer"].visible and not seen["step_tap"].visible
    assert seen["card"] == words.answer_html("answer", CHANCES, "ar")
    assert seen["could_be"].visible and seen["looked_at"].visible

    turned = page.switch(seen["visit"])
    assert turned["card"] == words.answer_html("answer", CHANCES, "en")
    assert len(screener.seen) == 1


def test_who_sees_nothing_gets_no_answer_from_the_model(photo, folder):
    screener = FakeScreener("cancer")
    page = Page(screener, folder)
    shown = page.see_nothing(page.add(app.Visit(), str(photo))["visit"])
    assert not screener.seen
    assert shown["card"] == words.answer_html(words.NOTHING_SEEN, None, "en")
    assert not shown["could_be"].visible and shown["shares"] == ""
    assert not shown["looked_at"].visible and not shown["how_good"].visible


def test_a_remark_never_changes_the_answer(photo, folder):
    page = Page(FakeScreener("cancer", mouth=0.4), folder)
    shown = page.see(page.add(app.Visit(), str(photo))["visit"])
    assert shown["card"] == words.answer_html("cancer", CHANCES, "en", strange=True)
    page = Page(FakeScreener("cancer", mouth=0.5), folder)
    shown = page.see(page.add(app.Visit(), str(photo))["visit"])
    assert shown["card"] == words.answer_html("cancer", CHANCES, "en")


def test_an_example_says_what_it_shows(folder):
    page = Page(FakeScreener(), folder)
    picked = page.pick(app.Visit(), type("Tap", (), {"index": 1}))
    shown = page.see(picked["visit"])
    assert shown["card"] == words.answer_html("answer", CHANCES, "en", shows="OT")


def test_a_bad_file_keeps_the_page_and_says_why(tmp_path, folder):
    bad = tmp_path / "a.pdf"
    bad.write_bytes(b"%PDF")
    shown = Page(FakeScreener(), folder).add(app.Visit("ar"), str(bad))
    assert shown["problem"].visible and shown["step_photo"].visible
    assert words.PROBLEMS["ar"]["not a photo"] in shown["problem"].value


def test_a_photo_that_was_deleted_meanwhile(photo, folder):
    page = Page(FakeScreener(), folder)
    visit = page.add(app.Visit(), str(photo))["visit"]
    photo.unlink()
    shown = page.see(visit)
    assert words.PROBLEMS["en"]["gone"] in shown["problem"].value and shown["step_photo"].visible


def test_an_error_in_the_model_gets_a_message(photo, folder):
    screener = FakeScreener()
    screener.look = lambda image: 1 / 0
    page = Page(screener, folder)
    shown = page.see(page.add(app.Visit(), str(photo))["visit"])
    assert words.PROBLEMS["en"]["failed"] in shown["problem"].value
    assert not shown["step_answer"].visible


def test_photos_are_deleted_in_time(tmp_path, monkeypatch):
    assert app.CHECK_EVERY + app.KEEP_FOR < 15 * 60
    now = app.time.time()
    old, new = tmp_path / "a" / "old.jpg", tmp_path / "b" / "new.jpg"
    for file in old, new:
        file.parent.mkdir()
        file.write_bytes(b"x")
    os.utime(new, (now + 550, now + 550))
    monkeypatch.setattr(app.time, "time", lambda: now + 500)
    app.delete_old(tmp_path, 600)
    assert old.exists() and new.exists()
    monkeypatch.setattr(app.time, "time", lambda: now + 700)
    app.delete_old(tmp_path, 600)
    assert not old.exists() and new.exists()


def test_photos_are_deleted_again_and_again(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "CHECK_EVERY", 0.01)
    monkeypatch.setattr(app, "KEEP_FOR", 0.01)
    app.keep_clean(tmp_path)
    for name in "one", "two":
        (tmp_path / name).write_bytes(b"x")
        for _ in range(200):
            if not (tmp_path / name).exists():
                break
            app.time.sleep(0.02)
        assert not (tmp_path / name).exists()


def test_many_people_can_wait_on_a_free_page(folder, monkeypatch):
    monkeypatch.setenv("SPACES_ZERO_GPU", "true")  # there Gradio lets only one wait by itself
    page = app.build(app.Helper(FakeScreener(), LIMITS), app.load_examples(folder), online=True)
    assert page._queue.max_size == app.WAITING


def test_says_where_photos_go(folder):
    helper, examples = app.Helper(FakeScreener(), LIMITS), app.load_examples(folder)
    for online in True, False:
        page = app.build(helper, examples, online)
        begin = next(fn.fn for fn in page.fns.values() if fn.name == "begin")
        request = type("Request", (), {"headers": {"accept-language": "ar"}})
        texts = [text for text in begin(request).values() if isinstance(text, str)]
        assert words.bottom_html("ar", online) in texts


@pytest.mark.parametrize(
    "option, early", [("", False), ("--wifi", False), ("--online", False), ("", True)]
)
def test_stopping_the_app_deletes_all_photos(tmp_path, monkeypatch, capsys, option, early):
    folder, heard = tmp_path / "oralcls_app_7861", {}

    class FakePage:
        def launch(self, **options):
            assert os.environ["GRADIO_TEMP_DIR"] == str(folder) and not folder.exists()
            folder.mkdir()
            (folder / "new.jpg").write_bytes(b"x")
            heard.update(options)
            if early:  # Ctrl+C before the page is ready
                raise KeyboardInterrupt

    folder.mkdir()
    (folder / "left_behind.jpg").write_bytes(b"x")
    monkeypatch.setenv("GRADIO_TEMP_DIR", "")  # so that it is put back after the test
    monkeypatch.setattr(app.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr("oralcls.safety.Screener.load", lambda *args: FakeScreener())
    monkeypatch.setattr(app, "build", lambda helper, examples, online: FakePage())
    monkeypatch.setattr(app, "keep_clean", lambda folder: None)
    monkeypatch.setattr(app, "in_use", lambda port: False)
    assert app.main(["--port", "7861", *([option] if option else [])]) == 0
    assert not folder.exists() and "All photos are deleted" in capsys.readouterr().out
    assert heard["server_name"] == ("0.0.0.0" if option else "127.0.0.1")


def test_a_second_start_leaves_the_first_alone(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(app.tempfile, "gettempdir", lambda: str(tmp_path))
    with app.socket.create_server(("127.0.0.1", 0)) as first:
        port = first.getsockname()[1]
        photo = tmp_path / f"oralcls_app_{port}" / "photo.jpg"
        photo.parent.mkdir()
        photo.write_bytes(b"x")
        assert app.main(["--port", str(port)]) == 1
    assert photo.exists() and f"--port {port + 1}" in capsys.readouterr().out
    assert not app.in_use(port)


def test_the_real_examples():
    examples = app.load_examples("app/examples")
    assert len(examples) == 4
    for example in examples:
        assert example["page"].startswith("https://commons.wikimedia.org/wiki/File:")
        image = cv2.imread(example["path"])
        assert image is not None and max(image.shape) <= 1280
        assert example["licence"] == "Public domain" or "licence_page" in example


def test_an_example_without_a_class(folder):
    text = (folder / "examples.yaml").read_text(encoding="utf-8")
    (folder / "examples.yaml").write_text(text.replace("OT", "XX"), encoding="utf-8")
    with pytest.raises(ValueError, match="XX"):
        app.load_examples(folder)
