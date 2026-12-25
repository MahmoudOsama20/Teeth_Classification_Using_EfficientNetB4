"""Show which parts of a photo led the model to its answer.

    python -m oralcls.heatmap my_photo.jpg --model outputs/ulcers/app

The model cuts a photo into 18 x 18 pieces. A heatmap gives every piece a number, which is high if
the piece speaks for the answer. There are three ways to get it:

- `patch_map`: one half of the last layer adds up what the pieces say, so the share of every piece
  can be read off. The other half gets a summary of the whole photo. That has no place in the photo
  and is missing in the map. This way costs nothing, because it comes with the answer.
- `grad_cam`: the best-known way (Selvaraju et al., https://arxiv.org/abs/1610.02391), at the last
  block of the network.
- `hiding`: leaves out one part after the other and sees how much less sure the model gets. That is
  far too slow for an app, but it shows what really happens to the answer. So the other two are
  compared with it.

A heatmap shows what the model used, not where a disease is. `oralcls.heatmap_rules` has the tests
that a way has to pass before the app may use it.

Needs torch and timm (the `train` extra).
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import Tensor, nn

from oralcls.config import load_config
from oralcls.constants import CLASS_INFO, MALIGNANT_INDICES, NUM_CLASSES
from oralcls.data.dataset import to_input
from oralcls.data.dedup import read_rgb
from oralcls.data.transforms import eval_transform, squash
from oralcls.models.pretrained import PretrainedClassifier, load_classifier

FAST = ("patch_map", "grad_cam")  # quick enough for an app
WAYS = (*FAST, "hiding")
NOTE = (
    "What is still in colour is what the model used, not where a disease is. "
    "This is not a diagnosis."
)


def prepare(images: Sequence[np.ndarray], size: int) -> Tensor:
    """Photos of any size (RGB uint8) as the network wants them."""
    resize = eval_transform(size, normalize=False)
    ready = np.stack([resize(image=squash(image))["image"] for image in images])
    return to_input(torch.from_numpy(ready).permute(0, 3, 1, 2), torch.device("cpu"))


def grid_of(model: PretrainedClassifier) -> tuple[int, int]:
    """Rows and columns of pieces."""
    return tuple(model.body.patch_embed.grid_size)


# --- answers without a part of the photo ------------------------------------------------------


@contextmanager
def left_out(model: PretrainedClassifier, hidden: Tensor | None) -> Iterator[None]:
    """The model doesn't get the `hidden` pieces, shape (photos, rows, columns).

    A vision transformer works with any number of pieces, so nothing has to be painted over. A photo
    with black holes would look strange, and that alone could change the answer
    (https://arxiv.org/abs/2204.08945). Every photo has to hide equally many pieces.
    """
    if hidden is None:
        yield
        return
    keep = ~hidden.flatten(1)
    left = keep.sum(dim=1)
    if (left != left[0]).any() or left[0] == 0:
        raise ValueError("Every photo has to hide equally many pieces, and not all of them")

    def drop(module: nn.Module, inputs: tuple, tokens: Tensor) -> Tensor:
        others = model.body.num_prefix_tokens
        pieces = tokens[:, others:][keep].view(len(tokens), -1, tokens.shape[2])
        return torch.cat([tokens[:, :others], pieces], dim=1)

    # The network has a place where pieces can be dropped, after each has got its position.
    handle = model.body.patch_drop.register_forward_hook(drop)
    try:
        yield
    finally:
        handle.remove()


@torch.no_grad()
def answers(
    model: PretrainedClassifier, images: Tensor, hidden: Tensor | None = None, mirror: bool = True
) -> Tensor:
    """Class probabilities like those of `oralcls.train.predict`, maybe without some pieces."""
    with left_out(model, hidden):
        chances = model(images).softmax(dim=1)
    if not mirror:
        return chances
    with left_out(model, None if hidden is None else hidden.flip(2)):
        return (chances + model(images.flip(3)).softmax(dim=1)) / 2


def answer_of(chances: np.ndarray, cancer_limit: float) -> tuple[int, ...]:
    """The classes that the app's answer for a photo is about, and so its heatmap as well.

    If the cancer alarm goes off, that is both kinds of cancer together. Else it is the likeliest
    class.
    """
    if chances[list(MALIGNANT_INDICES)].sum() > cancer_limit:
        return tuple(MALIGNANT_INDICES)
    return (int(chances.argmax()),)


# --- the three ways ---------------------------------------------------------------------------


def against_the_rest(classes: Sequence[Sequence[int]]) -> Tensor:
    """One row of weights per photo: the mean of its `classes` minus the mean of all classes.

    A number that is added to every class doesn't change the answer, so it should not be in the map.
    """
    weights = torch.full((len(classes), NUM_CLASSES), -1 / NUM_CLASSES)
    for row, chosen in zip(weights, classes, strict=True):
        row[list(chosen)] += 1 / len(chosen)
    return weights


@torch.no_grad()
def patch_map(model: PretrainedClassifier, images: Tensor, weights: Tensor) -> Tensor:
    tokens = model.body.forward_features(images)
    # The last layer gets the class token and then the mean of the pieces, see `describe_photos`.
    direction = weights @ model.head.weight[:, -model.body.num_features :]
    pieces = tokens[:, model.body.num_prefix_tokens :]
    return (pieces * direction[:, None]).sum(dim=2).view(len(images), *grid_of(model))


def grad_cam(model: PretrainedClassifier, images: Tensor, weights: Tensor) -> Tensor:
    seen = []

    def keep(module: nn.Module, inputs: tuple, output: Tensor) -> None:
        seen.append(output.requires_grad_())

    handle = model.body.blocks[-1].norm1.register_forward_hook(keep)
    try:
        with torch.enable_grad():
            total = (model(images) * weights).sum()
    finally:
        handle.remove()
    (slope,) = torch.autograd.grad(total, seen[0])
    others = model.body.num_prefix_tokens
    channels = slope[:, others:].mean(dim=1, keepdim=True)
    # Without the usual cut at zero: the order of the pieces that speak against the answer counts.
    return (seen[0].detach()[:, others:] * channels).sum(dim=2).view(len(images), *grid_of(model))


def hiding(
    model: PretrainedClassifier, images: Tensor, classes: Sequence[Sequence[int]], part: int = 2
) -> Tensor:
    """How much less sure the model gets of these classes without each part of 2 x 2 pieces."""
    rows, columns = grid_of(model)
    maps = []
    for image, chosen in zip(images, classes, strict=True):
        parts = [
            (slice(y, y + part), slice(x, x + part))
            for y in range(0, rows, part)
            for x in range(0, columns, part)
        ]
        hidden = torch.zeros(len(parts), rows, columns, dtype=torch.bool)
        for one, place in zip(hidden, parts, strict=True):
            one[place] = True
        sure = answers(model, image[None])[:, list(chosen)].sum()
        without = torch.cat(
            [
                answers(model, image.expand(len(some), -1, -1, -1), some)[:, list(chosen)].sum(1)
                for some in hidden.split(27)
            ]
        )
        maps.append(((sure - without)[:, None, None] * hidden).sum(dim=0))
    return torch.stack(maps)


def heatmaps(
    model: PretrainedClassifier, images: Tensor, classes: Sequence[Sequence[int]], way: str
) -> Tensor:
    """One map per photo, shape (photos, rows, columns), for the classes that are named for it.

    Like the answer, a map is the mean of those of the photo and of its mirror image.
    """
    if way == "hiding":
        return hiding(model, images, classes)
    make = {"patch_map": patch_map, "grad_cam": grad_cam}[way]
    weights = against_the_rest(classes)
    return (make(model, images, weights) + make(model, images.flip(3), weights).flip(2)) / 2


def hottest(maps: Tensor, share: float) -> Tensor:
    """Marks the pieces with the highest numbers, the same share of every photo."""
    flat = maps.flatten(1)
    best = flat.topk(round(share * flat.shape[1]), dim=1).indices
    return torch.zeros_like(flat, dtype=torch.bool).scatter(1, best, True).view_as(maps)


# --- pictures ---------------------------------------------------------------------------------


def spotlight(image: np.ndarray, heat: np.ndarray) -> np.ndarray:
    """The photo, in colour only where it speaks for the answer. The rest gets gray and dark.

    Colours on top of the photo would hide the very places that matter. The strongest place of every
    photo keeps its full colour, so two photos can't be compared.
    """
    height, width = image.shape[:2]
    kept = cv2.resize(heat.astype(np.float32), (width, height), interpolation=cv2.INTER_CUBIC)
    kept = np.clip(kept / max(float(heat.max()), 1e-9), 0, 1)[..., None]
    gray = 0.35 * cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)[..., None]
    return np.round(image * kept + gray * (1 - kept)).astype(np.uint8)


def explain(
    model: PretrainedClassifier, image: np.ndarray, way: str, cancer_limit: float
) -> tuple[np.ndarray, tuple[int, ...], np.ndarray]:
    """The class probabilities of one photo, the classes that its heatmap is about, and the map."""
    ready = prepare([image], model.body.patch_embed.img_size[0])
    chances = answers(model, ready)[0].numpy()
    classes = answer_of(chances, cancer_limit)
    return chances, classes, heatmaps(model, ready, [classes], way)[0].numpy()


def save_picture(image: np.ndarray, heat: np.ndarray, out: str | Path) -> Path:
    """The photo next to its spotlight, as a PNG file."""
    scale = min(1, 1024 / max(image.shape[:2]))  # photos of a phone are far larger than needed
    shown = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    both = np.concatenate([shown, spotlight(shown, heat)], axis=1)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(cv2.imencode(".png", cv2.cvtColor(both, cv2.COLOR_RGB2BGR))[1].tobytes())
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Draw what the model used in a photo.")
    parser.add_argument("photo")
    parser.add_argument("--model", default="outputs/ulcers/app", help="folder with the model")
    parser.add_argument("--config", default="configs/app.yaml")
    parser.add_argument("--way", default=None, choices=FAST, help="overrides app.heatmap")
    parser.add_argument("--out", default="outputs/heatmaps", help="folder for the picture")
    args = parser.parse_args(argv)

    app = load_config(args.config)["app"]
    way = args.way or app["heatmap"]
    if way is None:
        raise SystemExit("No way to make a heatmap passed the tests, see reports/heatmaps.md")
    image = read_rgb(args.photo)
    model, _ = load_classifier(args.model)
    chances, classes, heat = explain(model, image, way, app["cancer_limit"])

    for i in np.argsort(-chances)[:3]:
        print(f"{chances[i]:4.0%}  {CLASS_INFO[i].name}")
    names = " or ".join(CLASS_INFO[i].in_a_sentence for i in classes)
    print(f"The heatmap shows what speaks for {names}.\n{NOTE}")
    print(
        f"written to {save_picture(image, heat, Path(args.out) / f'{Path(args.photo).stem}.png')}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
