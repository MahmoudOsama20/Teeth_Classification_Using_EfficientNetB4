"""The app: a page where people add a photo, tap on the sore and get an answer.

    python -m oralcls.app            # then open http://127.0.0.1:7860
    python -m oralcls.app --wifi     # also for a phone in the same Wi-Fi
    python -m oralcls.app --online   # as at Hugging Face, see app/space

What happens to a photo:

1. `open_photo` refuses files that are no photo, broken or too large, with a message.
2. People tap on the sore. That only makes sure that there is something to see: the model gets the
   whole photo, as in all tests. Who sees nothing gets no answer from the model.
3. `oralcls.safety.Screener` answers, exactly as `python -m oralcls.safety` does.
4. The page shows the answer, then what else it could be, the heatmap and how good the app is.

Photos are kept in a folder of their own for at most 15 minutes, and less if the app is stopped
with Ctrl+C. The words are in `oralcls.app_words`. Needs gradio and torch (the `app` extra).
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import socket
import tempfile
import threading
import time
import warnings
from dataclasses import dataclass, replace
from pathlib import Path

# Before gradio is imported: no statistics and no question about new versions to other servers.
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import cv2
import gradio as gr
import numpy as np
import yaml
from PIL import Image

from oralcls import app_words as words
from oralcls.config import load_config
from oralcls.constants import CODE_TO_INDEX

log = logging.getLogger(__name__)

FORMATS = ("JPEG", "PNG", "WEBP")
MAX_BYTES = 25 * 1024**2
MAX_PIXELS = 100_000_000
SHOWN = 1024  # longest side of the photo on the page. The model gets the original
CHECK_EVERY, KEEP_FOR = 60, 600  # seconds, so a photo is gone after 11 minutes
WAITING = 100  # how many clicks of all visitors may wait for an answer at the same time


# --- a photo ----------------------------------------------------------------------------------


class BadPhoto(Exception):
    """A file that the app can't use. The message is a key of `oralcls.app_words.PROBLEMS`."""


def open_photo(path: str | Path) -> np.ndarray:
    """The photo as RGB, the right way up. Raises `BadPhoto` if the app can't use the file."""
    from oralcls.data.dedup import read_rgb

    path = Path(path)
    if not path.is_file():
        raise BadPhoto("gone")
    if path.stat().st_size > MAX_BYTES:
        raise BadPhoto("too large")
    with open(path, "rb") as file:
        start = file.read(12)
    if start[4:8] == b"ftyp" and start[8:12] in (b"heic", b"heix", b"hevc", b"mif1", b"msf1"):
        raise BadPhoto("heic")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", Image.DecompressionBombWarning)  # the size is checked here
        try:
            photo = Image.open(path, formats=FORMATS)
        except Image.DecompressionBombError as error:
            raise BadPhoto("too large") from error
        except Exception as error:
            raise BadPhoto("not a photo") from error
        with photo:
            if photo.width * photo.height > MAX_PIXELS:
                raise BadPhoto("too large")
            try:
                photo.load()  # OpenCV would paint the missing part of a photo gray
            except Exception as error:
                raise BadPhoto("broken") from error
    try:
        return read_rgb(path)
    except (ValueError, cv2.error) as error:
        raise BadPhoto("broken") from error


def shrink(image: np.ndarray, longest: int = SHOWN) -> np.ndarray:
    scale = min(1, longest / max(image.shape[:2]))
    height, width = (max(1, round(side * scale)) for side in image.shape[:2])
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def mark(image: np.ndarray, place: tuple[int, int]) -> np.ndarray:
    """A copy with a ring around the place, white and dark so that it shows on every photo."""
    marked = image.copy()
    size = max(image.shape[:2])
    for colour, thickness in ((20, 20, 20), 0.012), ((255, 255, 255), 0.006):
        line = max(1, round(thickness * size))
        cv2.circle(marked, place, round(0.05 * size), colour, line, cv2.LINE_AA)
    return marked


def delete_old(folder: str | Path, seconds: float) -> None:
    """Delete every file in the folder that was put there longer ago than that."""
    now = time.time()
    for file in Path(folder).rglob("*"):
        try:
            about = file.stat()
            # A copy can have the date of its original, so the later of the two dates counts.
            if file.is_file() and now - max(about.st_ctime, about.st_mtime) > seconds:
                file.unlink()
        except OSError:  # somebody is reading it, or it is gone already
            log.debug("Not deleted now: %s", file)


def keep_clean(folder: str | Path) -> None:
    """Delete old photos for as long as the app runs.

    Gradio has `delete_cache` for that, but it forgets the pictures that it made for a visitor.
    """

    def work() -> None:
        while True:
            time.sleep(CHECK_EVERY)
            delete_old(folder, KEEP_FOR)

    threading.Thread(target=work, daemon=True).start()


# --- the model --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Answer:
    outcome: str
    chances: np.ndarray | None = None
    strange: bool = False  # the photo doesn't look like a mouth


class Helper:
    """Answers photos, one at a time, because the heatmap changes the model for a moment."""

    def __init__(self, screener, app: dict) -> None:
        self.screener, self.app, self.busy = screener, app, threading.Lock()

    def answer(self, image: np.ndarray) -> Answer:
        with self.busy:
            outcome, chances, scores = self.screener.look(image)
        return Answer(outcome, chances, scores["mouth"] < self.app["remarks"]["mouth"])

    def heatmap(self, image: np.ndarray) -> np.ndarray:
        from oralcls.heatmap import explain, spotlight

        way, limit = self.app["heatmap"], self.app["cancer_limit"]
        with self.busy:
            _, _, heat = explain(self.screener.model, image, way, limit)
        return spotlight(shrink(image), heat)


# --- a visit ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Visit:
    """What one visitor has done so far. It decides what the page shows."""

    language: str = "en"
    photo: str | None = None  # the file, deleted by `keep_clean` after a while
    example: int | None = None  # which example photo it is
    tapped: bool = False
    answer: Answer | None = None
    problem: str | None = None  # a key of `oralcls.app_words.PROBLEMS`

    @property
    def step(self) -> str:
        if self.answer is not None:
            return "answer"
        return "photo" if self.photo is None else "tap"


def language_of(accepted: str | None) -> str:
    """The language for a visitor, from the list that the browser sends, such as "ar-EG,en"."""
    for part in (accepted or "").split(","):
        code = part.split(";")[0].strip().lower().split("-")[0]
        if code in words.LANGUAGES:
            return code
    return words.LANGUAGES[0]


def load_examples(folder: str | Path) -> list[dict]:
    folder = Path(folder)
    examples = yaml.safe_load((folder / "examples.yaml").read_text(encoding="utf-8"))["examples"]
    for example in examples:
        if example["shows"] not in CODE_TO_INDEX or not (folder / example["file"]).is_file():
            raise ValueError(f"No such class or photo: {example}")
    return [{**example, "path": str((folder / example["file"]).resolve())} for example in examples]


# --- the page ---------------------------------------------------------------------------------

CSS = """
.gradio-container {max-width: 640px !important; margin: 0 auto !important}
footer {display: none !important}
.words {font-size: 1rem; line-height: 1.6; text-align: start}
.words h1 {font-size: 1.5rem; margin: 0 0 .25rem}
.words h2 {font-size: 1.3rem; line-height: 1.4; margin: 0 0 .5rem}
.words p, .words ul {margin: 0 0 .5rem}
.words ul {padding-inline-start: 1.2rem; list-style: disc}
.words ol {padding-inline-start: 1.2rem; list-style: decimal; margin: 0}
.words a {text-decoration: underline; margin: 0 !important; padding: 0 !important}
.words table {width: 100%; border-collapse: collapse; margin-bottom: .5rem}
.words table, .words tr, .words td {border: 0 !important}
.words td {padding: .2rem 0 !important}
.words td:nth-child(1) {width: 45%}
.words td:nth-child(3) {width: 3rem; text-align: end}
.bar {display: inline-block; height: .6rem; min-width: 2px; background: #64748b}
.card {border: 1px solid #64748b; border-inline-start-width: 6px; padding: 1rem}
.alarm {border-color: #c2410c}
.problem {border: 1px solid #c2410c; padding: .75rem}
.remark {border-top: 1px solid #94a3b8; padding-top: .5rem}
.small {font-size: .85rem}
#language {align-self: flex-end; width: auto; flex: 0 0 auto}
#photo img {cursor: crosshair}
/* Gradio makes a small photo at least 100 pixels wide, four of them are too much for a phone. */
#examples .grid-container {grid-template-columns: repeat(4, minmax(0, 1fr)) !important}
#examples .grid-wrap {height: auto !important; min-height: 0 !important}
.gradio-container .main {padding: 1rem .5rem !important}
/* Gradio writes the lines that open and close from left to right in every language. */
[dir=rtl] .label-wrap {direction: rtl}
/* A computer has no camera at the back, and there both buttons would do the same. */
@media (hover: hover) and (pointer: fine) {#take {display: none !important}}
"""

# "Take a photo" opens the camera at the back. The list of formats makes iPhones send a JPEG instead
# of HEIC. The page may build the fields anew at any time, so this happens right before they open.
START = """() => {
  let button = '';
  document.addEventListener('click', (event) => {
    const pressed = event.target.closest('#take, #choose');
    if (pressed) button = pressed.id;
    if (event.target.matches('input[type=file]')) {
      event.target.accept = 'image/jpeg,image/png,image/webp';
      if (button === 'take') event.target.setAttribute('capture', 'environment');
      else event.target.removeAttribute('capture');
    }
  }, true);
}"""
TURN = """() => {
  const words = document.querySelector('.words');
  if (!words) return;
  document.documentElement.lang = words.lang;
  document.documentElement.dir = words.dir;
}"""
TO_THE_TOP = "() => window.scrollTo(0, 0)"


def build(helper: Helper, examples: list[dict], online: bool = False) -> gr.Blocks:
    """`online` is for a page on the internet. It says that photos go to a computer there."""
    gr.set_static_paths([example["path"] for example in examples])

    with gr.Blocks(
        title="Mouth photo check",
        analytics_enabled=False,
    ) as page:
        visit = gr.State(Visit())
        start = words.PAGE[Visit().language]  # `begin` replaces it as soon as the page is loaded
        language = gr.Button(start["other language"], elem_id="language", size="sm")
        top = gr.HTML()
        problem = gr.HTML(visible=False)

        with gr.Column() as step_photo:
            tips = gr.HTML()
            take = gr.UploadButton(start["take"], variant="primary", elem_id="take")
            choose = gr.UploadButton(start["choose"], elem_id="choose")
            examples_title = gr.HTML()
            gallery = gr.Gallery(
                [(example["path"], str(i)) for i, example in enumerate(examples, start=1)],
                columns=4,
                height="auto",
                allow_preview=False,
                show_label=False,
                buttons=[],
                interactive=False,
                object_fit="cover",
                elem_id="examples",
            )
            credits = gr.HTML()

        with gr.Column(visible=False) as step_tap:
            tap_title = gr.HTML()
            photo = gr.Image(
                interactive=False, show_label=False, buttons=[], format="jpeg", elem_id="photo"
            )
            show_answer = gr.Button(variant="primary", visible=False, elem_id="show_answer")
            nothing = gr.Button(elem_id="nothing")

        with gr.Column(visible=False) as step_answer:
            card = gr.HTML()
            with gr.Accordion(open=False) as could_be:
                shares = gr.HTML()
            with gr.Accordion(open=False) as looked_at:
                heatmap = gr.Image(
                    interactive=False,
                    show_label=False,
                    buttons=[],
                    format="jpeg",
                    elem_id="heatmap",
                )
                heatmap_note = gr.HTML()
            with gr.Accordion(open=False) as how_good:
                how_good_text = gr.HTML()

        again = gr.Button(visible=False, elem_id="again")
        bottom = gr.HTML()

        def show(now: Visit) -> dict:
            """The whole page for a visit, without the two pictures."""
            say, lang = words.PAGE[now.language], now.language
            answer = now.answer
            more = answer is not None and answer.outcome in words.SHOWS_MORE
            shows = None if now.example is None else examples[now.example]["shows"]
            message = words.PROBLEMS[lang][now.problem] if now.problem else ""
            first = f"<h1>{say['title']}</h1>"
            if now.step == "photo":
                first += f"<p>{say['what for']}</p><p><strong>{say['demo']}</strong></p>"
            return {
                visit: now,
                language: gr.Button(say["other language"]),
                top: words.block(first, lang),
                problem: gr.HTML(
                    words.block(message, lang, "problem"), visible=now.problem is not None
                ),
                step_photo: gr.Column(visible=now.step == "photo"),
                tips: words.block(f"<p>{say['tips']}</p>", lang),
                take: gr.UploadButton(say["take"]),
                choose: gr.UploadButton(say["choose"]),
                examples_title: words.block(f"<p>{say['examples']}</p>", lang),
                credits: words.credits_html(examples, lang),
                step_tap: gr.Column(visible=now.step == "tap"),
                tap_title: words.block(f"<h2>{say['tap']}</h2><p>{say['why tap']}</p>", lang),
                show_answer: gr.Button(say["answer"], visible=now.tapped),
                nothing: gr.Button(say["nothing"]),
                step_answer: gr.Column(visible=now.step == "answer"),
                card: words.answer_html(answer.outcome, answer.chances, lang, answer.strange, shows)
                if answer
                else "",
                could_be: gr.Accordion(say["could be"], visible=more),
                shares: words.shares_html(answer.chances, lang) if more else "",
                looked_at: gr.Accordion(say["heatmap"], visible=more),
                heatmap_note: words.block(f"<p>{say['heatmap note']}</p>", lang),
                how_good: gr.Accordion(say["how good"], visible=more),
                how_good_text: words.how_good_html(lang),
                again: gr.Button(say["again"], visible=now.step != "photo"),
                bottom: words.bottom_html(lang, online),
            }

        def begin(request: gr.Request) -> dict:
            return show(Visit(language_of(request.headers.get("accept-language"))))

        def switch(now: Visit) -> dict:
            other = {"en": "ar", "ar": "en"}[now.language]
            return show(replace(now, language=other))

        def add(now: Visit, path: str | None, example: int | None = None) -> dict:
            """A new photo. Without one that the app can use, the page stays at the first step."""
            try:
                image = open_photo(path or "")
            except BadPhoto as bad:
                return {**show(Visit(now.language, problem=str(bad))), photo: None, heatmap: None}
            fresh = Visit(now.language, photo=str(path), example=example)
            return {**show(fresh), photo: shrink(image), heatmap: None}

        def pick(now: Visit, chosen: gr.SelectData) -> dict:
            return add(now, examples[chosen.index]["path"], chosen.index)

        def tap(now: Visit, chosen: gr.SelectData) -> dict:
            try:
                image = shrink(open_photo(now.photo or ""))
            except BadPhoto as bad:
                return {**show(Visit(now.language, problem=str(bad))), photo: None}
            x, y = (round(number) for number in chosen.index)
            after = replace(now, tapped=True, problem=None)
            return {**show(after), photo: mark(image, (x, y))}

        def see(now: Visit) -> dict:
            try:
                answer = helper.answer(open_photo(now.photo or ""))
            except BadPhoto as bad:
                return show(Visit(now.language, problem=str(bad)))
            except Exception:
                log.exception("No answer")
                return show(replace(now, problem="failed"))
            return show(replace(now, answer=answer, problem=None))

        def draw(now: Visit) -> dict:
            """The heatmap, after the answer is on the page."""
            if now.answer is None or now.answer.outcome not in words.SHOWS_MORE:
                return {heatmap: None}
            try:
                return {heatmap: helper.heatmap(open_photo(now.photo or ""))}
            except Exception:
                log.exception("No heatmap")
                return {heatmap: None, looked_at: gr.Accordion(visible=False)}

        def see_nothing(now: Visit) -> dict:
            return show(replace(now, answer=Answer(words.NOTHING_SEEN), problem=None))

        def restart(now: Visit) -> dict:
            return {**show(Visit(now.language)), photo: None, heatmap: None}

        everything = [
            *(visit, language, top, problem, step_photo, tips, take, choose, examples_title),
            *(credits, step_tap, tap_title, photo, show_answer, nothing, step_answer, card),
            *(could_be, shares, looked_at, heatmap, heatmap_note, how_good, how_good_text),
            *(again, bottom),
        ]
        hidden = {"api_visibility": "private", "show_progress": "hidden"}
        quiet = {"js": TO_THE_TOP, "api_visibility": "private"}

        page.load(begin, None, everything, **hidden).then(None, js=TURN)
        language.click(switch, visit, everything, **hidden).then(None, js=TURN)
        for button in (take, choose):
            button.upload(add, [visit, button], everything, **hidden).then(None, **quiet)
        gallery.select(pick, visit, everything, **hidden).then(None, **quiet)
        photo.select(tap, visit, everything, **hidden)
        waiting = {"api_visibility": "private", "show_progress_on": [show_answer]}
        show_answer.click(see, visit, everything, **waiting).then(None, **quiet).then(
            draw, visit, [heatmap, looked_at], **hidden
        )
        nothing.click(see_nothing, visit, everything, **hidden).then(None, **quiet)
        again.click(restart, visit, everything, **hidden).then(None, **quiet)
    # Without a number, Gradio lets only one click wait on a free page at Hugging Face.
    return page.queue(max_size=WAITING)


def in_use(port: int) -> bool:
    """Whether a program on this computer listens there already."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(1)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def address_in_wifi() -> str:
    """The address of this computer for others in the same network. Sends nothing."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect(("192.0.2.1", 9))
            return probe.getsockname()[0]
        except OSError:
            return socket.gethostbyname(socket.gethostname())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Open the app on this computer.")
    parser.add_argument("--wifi", action="store_true", help="also for others in the same network")
    parser.add_argument("--online", action="store_true", help="for everybody, on a server")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--model", default="outputs/ulcers/app", help="folder with the model")
    parser.add_argument("--checks", default="outputs/safety/checks.npz", help="what they learned")
    parser.add_argument("--config", default="configs/app.yaml")
    parser.add_argument("--examples", default="app/examples", help="folder with example photos")
    args = parser.parse_args(argv)

    if in_use(args.port):
        print(
            f"Something runs at http://127.0.0.1:{args.port} already, maybe this app. Stop it with "
            f"Ctrl+C first, or add --port {args.port + 1} to have two."
        )
        return 1

    from oralcls.safety import Screener

    # Photos that a program which was closed the hard way left behind are deleted at the next start.
    folder = Path(tempfile.gettempdir()) / f"oralcls_app_{args.port}"
    shutil.rmtree(folder, ignore_errors=True)
    os.environ["GRADIO_TEMP_DIR"] = str(folder)

    print("Loading the model, this takes a few seconds ...", flush=True)
    app = load_config(args.config)["app"]
    helper = Helper(Screener.load(args.model, args.checks, app), app)
    page = build(helper, load_examples(args.examples), args.online)
    print(f"On this computer: http://127.0.0.1:{args.port}")
    if args.wifi:
        print(f"On a phone in the same Wi-Fi: http://{address_in_wifi()}:{args.port}")
    print("Press Ctrl+C to stop.", flush=True)
    keep_clean(folder)
    try:
        page.launch(
            server_name="0.0.0.0" if args.wifi or args.online else "127.0.0.1",
            server_port=args.port,
            theme=gr.themes.Base(),
            css=CSS,
            js=START,
            max_file_size=2 * MAX_BYTES,  # `open_photo` has the message for files above the limit
            footer_links=[],
            ssr_mode=False,
            quiet=True,
        )
    except KeyboardInterrupt:  # somebody pressed Ctrl+C before the page was ready
        pass
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    if not folder.exists():
        print("Stopped. All photos are deleted.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
