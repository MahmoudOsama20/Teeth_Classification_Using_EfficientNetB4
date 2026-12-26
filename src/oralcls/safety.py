"""Check a photo before the app names a disease, and decide what the app says.

    python -m oralcls.safety my_photo.jpg

The questions, in this order. The first "no" ends it:

1. Does the photo show a mouth or lips? If not, the app asks for another photo.
2. Is it sharp enough? If not, the app asks to take it again.
3. Is the cancer alarm silent? If not, the app sends to a dentist, whatever the next checks say.
4. Is there a sore or a patch to see? If not, the app names no disease.
5. Is the model sure enough? If not, the app says so, and what it could be.

Else the app names the disease, with advice for it.

Questions 1 and 4 are for DINOv2 as its makers published it. The model of the app could not answer
them, because it only learned to tell sores apart.

1. DINOv2 describes a photo with a row of numbers. The check compares it with the rows of about
   1,500 photos of mouths and 600 other photos. A photo has to be close to one of the mouths, and
   that it is close to one of the others counts a little against it.
4. DINOv2 also describes every piece of a photo. One row of weights says how much a piece looks like
   a sore. The five pieces that look most like one decide.

`oralcls.safety_training` learns both and sets the limits, which are in `configs/app.yaml`. A check
without a limit there is not used. In the test (`reports/safety.md`), questions 1 and 4 broke their
rules, so the app does not ask them.

Needs torch and timm (the `train` extra).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from oralcls.config import load_config
from oralcls.constants import CLASS_INFO, MALIGNANT_INDICES

if TYPE_CHECKING:
    from torch import nn

CHECKS = ("mouth", "sharpness", "sore", "sure")  # a photo needs at least the limit in each
OUTCOMES = ("no mouth", "blurry", "cancer", "no sore", "not sure", "answer")
NOTE = "This is not a diagnosis."


# --- the scores of a photo --------------------------------------------------------------------


@dataclass(frozen=True)
class Knowledge:
    """What `oralcls.safety_training` learned."""

    network: str
    image_size: int
    blocks: tuple[int, ...]  # the parts of the network that describe the pieces
    hottest: int  # how many pieces decide whether there is a sore
    against: float  # how much it counts that a photo is close to one without a mouth
    mouths: np.ndarray  # one row of numbers for every known photo of a mouth
    others: np.ndarray  # the same for every known photo without one
    sore: np.ndarray  # one weight for every number of a piece, and one number to add

    def save(self, path: str | Path) -> None:
        about = {
            "network": self.network,
            "image_size": self.image_size,
            "blocks": self.blocks,
            "hottest": self.hottest,
            "against": self.against,
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            about=json.dumps(about),
            mouths=self.mouths.astype(np.float16),
            others=self.others.astype(np.float16),
            sore=self.sore.astype(np.float32),
        )

    @classmethod
    def load(cls, path: str | Path) -> Knowledge:
        with np.load(path) as file:
            about = json.loads(str(file["about"]))
            rows = {name: file[name].astype(np.float32) for name in ("mouths", "others", "sore")}
        return cls(**{**about, "blocks": tuple(about["blocks"])}, **rows)


def describe(
    body: nn.Module, images: Sequence[np.ndarray], size: int, blocks: Sequence[int]
) -> tuple[np.ndarray, np.ndarray]:
    """The numbers of every photo, and those of its pieces with the shape (photos, pieces, numbers).

    A photo is described by two halves of the same length: one for the photo as a whole, and the
    mean of its pieces. A piece is described by several blocks of the network. The earlier ones see
    more of the piece itself, the last one more of what is around it.
    """
    import torch

    from oralcls.heatmap import prepare

    with torch.inference_mode():
        last, between = body.forward_intermediates(
            prepare(images, size), indices=list(blocks), norm=True, output_fmt="NLC"
        )
        others = body.num_prefix_tokens
        halves = torch.stack([last[:, 0], last[:, others:].mean(dim=1)], dim=1)
        photos = torch.nn.functional.normalize(halves, dim=2).flatten(1)
        return photos.numpy(), torch.cat(between, dim=2).numpy()


def likeness(photos: np.ndarray, known: np.ndarray) -> np.ndarray:
    """How similar every photo is to the most similar one of the known photos. 1 is the same."""
    return (photos @ known.T).max(axis=1) / 2


def like_a_mouth(
    photos: np.ndarray, mouths: np.ndarray, others: np.ndarray, against: float
) -> np.ndarray:
    """One score per photo: close to a known mouth is good, close to another photo is bad."""
    return likeness(photos, mouths) - against * likeness(photos, others)


def like_a_sore(pieces: np.ndarray, sore: np.ndarray) -> np.ndarray:
    """How much every piece looks like a sore, shape (photos, pieces)."""
    return pieces @ sore[:-1] + sore[-1]


def mean_of_hottest(maps: np.ndarray, number: int) -> np.ndarray:
    """One score per photo: the mean of its highest numbers."""
    return np.sort(maps, axis=1)[:, -number:].mean(axis=1)


def sharpness(image: np.ndarray) -> float:
    """How strong the finest details of a squashed photo are. A blurry photo has none.

    The logarithm of the variance of the Laplacian (https://doi.org/10.1109/ICPR.2000.903548).
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return float(np.log(cv2.Laplacian(gray, cv2.CV_32F).var() + 1e-3))


# --- what the app says ------------------------------------------------------------------------


def decide(
    scores: Mapping[str, np.ndarray],
    chances: np.ndarray,
    limits: Mapping[str, float],
    cancer_limit: float,
) -> np.ndarray:
    """One of `OUTCOMES` for every photo. `chances` has a row of 7 probabilities per photo.

    `scores` has `mouth`, `sharpness` and `sore`. The model is as sure as its highest probability.
    """
    if unknown := set(limits) - set(CHECKS):
        raise ValueError(f"No such check: {sorted(unknown)}")
    values = {**scores, "sure": chances.max(axis=1)}
    low = {name: values[name] < limits.get(name, -np.inf) for name in CHECKS}
    alarm = chances[:, list(MALIGNANT_INDICES)].sum(axis=1) > cancer_limit
    stops = [low["mouth"], low["sharpness"], alarm, low["sore"], low["sure"]]
    return np.select(stops, OUTCOMES[:-1], OUTCOMES[-1])


@dataclass(frozen=True)
class Words:
    title: str
    text: str
    source: str | None = None  # the page that the advice comes from


NHS = "https://www.nhs.uk/conditions/"
WORDS = {
    "no mouth": Words(
        "Please take another photo", "This doesn't look like a photo of a mouth or of lips."
    ),
    "blurry": Words(
        "Please take the photo again",
        "It is too blurry. Tap on the sore on your screen, and hold the phone still.",
    ),
    "cancer": Words(
        "Please see a dentist or a doctor soon",
        "Something in this photo looks like cancer to the app. This is often a false alarm, but "
        "somebody has to look at it.",
        NHS + "mouth-cancer/symptoms/",
    ),
    "no sore": Words(
        "I can't see a sore in this photo",
        "That doesn't mean that there is none. If you see or feel one, take a photo from closer "
        "up. See a dentist or a doctor about a sore that lasts longer than 3 weeks, a lump, or a "
        "red or white patch.",
        NHS + "mouth-cancer/symptoms/",
    ),
    "not sure": Words("I'm not sure what this is", "Please show it to a dentist or a doctor."),
}
ADVICE = {
    "CaS": Words(
        "This looks like a canker sore",
        "Most canker sores heal on their own within a week or two. See a dentist or a doctor if "
        "it lasts longer than 3 weeks, bleeds, gets more painful and red, or looks different "
        "from those that you had before.",
        NHS + "mouth-ulcers/",
    ),
    "CoS": Words(
        "This looks like a cold sore",
        "Most cold sores heal on their own within 10 days. They are contagious. See a doctor if "
        "it hasn't started to heal by then, if it is very large or painful, if your gums are "
        "swollen as well, or if your immune system is weak.",
        NHS + "cold-sores/",
    ),
    "Gum": Words(
        "This looks like gingivostomatitis, an infection of the mouth and the gums",
        "It often gets better in 2 or 3 weeks. See a dentist or a doctor if you have a fever or "
        "feel ill, if your mouth swells, or if the sores get worse or last longer than 3 weeks.",
        "https://medlineplus.gov/ency/article/001052.htm",
    ),
    "OLP": Words(
        "This looks like oral lichen planus. Please see a dentist or a doctor",
        "They can tell whether it is lichen planus. This app sometimes takes cancer for it.",
        NHS + "lichen-planus/",
    ),
    "OT": Words(
        "This looks like oral thrush",
        "A pharmacist can help you with it. See a doctor if it isn't better after a week of "
        "treatment, if it is hard or painful to swallow, if your immune system is weak, or if it "
        "is a baby under 4 months.",
        NHS + "oral-thrush-mouth-thrush/",
    ),
}
TO_A_DENTIST = ("cancer", "not sure")  # and the answer `OLP`


def sends_to_dentist(outcomes: np.ndarray, chances: np.ndarray) -> np.ndarray:
    """Whether the app tells people to have it looked at, whatever happens next."""
    first = np.array([info.code for info in CLASS_INFO])[chances.argmax(axis=1)]
    return np.isin(outcomes, TO_A_DENTIST) | ((outcomes == "answer") & (first == "OLP"))


def could_be(chances: np.ndarray, at_least: float = 0.15) -> str:
    """What the model thinks of if it isn't sure, such as "canker sores or oral thrush"."""
    names = []
    for i in np.argsort(-chances, kind="stable"):
        name = "cancer" if CLASS_INFO[i].malignant else CLASS_INFO[i].in_a_sentence
        if name not in names and (chances[i] >= at_least or not names):
            names.append(name)
    return " or ".join([", ".join(names[:-1]), names[-1]]) if len(names) > 1 else names[0]


def words_for(outcome: str, chances: np.ndarray) -> Words:
    """What the app says about one photo."""
    if outcome == "answer":
        return ADVICE[CLASS_INFO[int(chances.argmax())].code]
    words = WORDS[outcome]
    if outcome == "not sure":
        return Words(words.title, f"It could be {could_be(chances)}. {words.text}", words.source)
    return words


# --- one photo --------------------------------------------------------------------------------


class Screener:
    """Everything that is needed to answer a photo. To load it takes a few seconds."""

    def __init__(self, model: nn.Module, body: nn.Module, knowledge: Knowledge, app: dict) -> None:
        self.model, self.body, self.knowledge, self.app = model, body, knowledge, app

    @classmethod
    def load(cls, folder: str | Path, knowledge: str | Path, app: dict) -> Screener:
        """`folder` has the model of the app, and `app` is that section of `configs/app.yaml`."""
        from oralcls.models.pretrained import load_body, load_classifier

        known = Knowledge.load(knowledge)
        body = load_body(known.network, known.image_size).eval().requires_grad_(False)
        return cls(load_classifier(folder)[0], body, known, app)

    def scores(self, images: Sequence[np.ndarray]) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """The scores of squashed photos for the first checks. Also how much every piece of them
        looks like a sore."""
        known = self.knowledge
        photos, pieces = describe(self.body, images, known.image_size, known.blocks)
        sores = like_a_sore(pieces, known.sore)
        return {
            "mouth": like_a_mouth(photos, known.mouths, known.others, known.against),
            "sharpness": np.array([sharpness(image) for image in images]),
            "sore": mean_of_hottest(sores, known.hottest),
        }, sores

    def __call__(self, image: np.ndarray) -> tuple[str, np.ndarray]:
        """What comes out for a photo of any size (RGB), and the probabilities of the 7 classes."""
        return self.look(image)[:2]

    def look(self, image: np.ndarray) -> tuple[str, np.ndarray, dict[str, float]]:
        """The same, and also the scores of the photo for the first checks."""
        from oralcls.data.transforms import squash
        from oralcls.heatmap import answers, prepare

        scores, _ = self.scores([squash(image)])
        size = self.model.body.patch_embed.img_size[0]
        chances = answers(self.model, prepare([image], size)).numpy()
        outcome = decide(scores, chances, self.app["limits"], self.app["cancer_limit"])
        return str(outcome[0]), chances[0], {name: float(row[0]) for name, row in scores.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print what the app says about a photo.")
    parser.add_argument("photo")
    parser.add_argument("--model", default="outputs/ulcers/app", help="folder with the model")
    parser.add_argument("--checks", default="outputs/safety/checks.npz", help="what they learned")
    parser.add_argument("--config", default="configs/app.yaml")
    parser.add_argument("--out", default="outputs/heatmaps", help="folder for the heatmap")
    args = parser.parse_args(argv)

    from oralcls.data.dedup import read_rgb
    from oralcls.heatmap import explain, save_picture

    app = load_config(args.config)["app"]
    image = read_rgb(args.photo)
    screener = Screener.load(args.model, args.checks, app)
    outcome, chances = screener(image)
    words = words_for(outcome, chances)
    print(f"{words.title}\n{words.text}\n{NOTE}")
    if words.source:
        print(f"More: {words.source}")
    if outcome in ("cancer", "not sure", "answer"):
        print()
        for i in np.argsort(-chances)[:3]:
            print(f"{chances[i]:4.0%}  {CLASS_INFO[i].name}")
        _, _, heat = explain(screener.model, image, app["heatmap"], app["cancer_limit"])
        out = save_picture(image, heat, Path(args.out) / f"{Path(args.photo).stem}.png")
        print(f"What the model used: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
