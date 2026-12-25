"""Put sores into photos of healthy mouths, so that a check learns what a sore looks like.

The photos with a sore and the photos of healthy mouths come from two collections. A check that
learns from them can cheat: it learns the light, the camera and the tools of a collection, which is
easier than to learn what a sore is. So the healthy mouths of one collection get sores of the other.
Every photo has two twins:

- one with the sore of another photo,
- one with a piece of the same kind from a place without a sore. Else the check could learn the
  traces of the transplant instead of the sore.

The colours of a piece are adapted to its new place (Poisson blending, `cv2.seamlessClone`,
https://doi.org/10.1145/882262.882269).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

BORDER = 5  # pixels of healthy skin around a sore that move with it
LARGEST = 190  # a larger piece is made smaller, so that it fits into a photo of 256 pixels
SPACE = 3  # pixels between a piece and the edge of the photo


@dataclass(frozen=True)
class Piece:
    """A part of a photo. `shape` marks what is taken, `sore` what of it is a sore."""

    image: np.ndarray
    shape: np.ndarray
    sore: np.ndarray


def sore_of(outlines: Sequence, size: int = 256) -> np.ndarray:
    """The pixels inside the outlines, whose corners are shares of the width and the height."""
    inside = np.zeros((size, size), np.uint8)
    for outline in outlines:
        corners = np.round(np.array(outline) * (size - 1)).astype(np.int32)
        cv2.fillPoly(inside, [corners], 1)
    return inside.astype(bool)


def with_border(sore: np.ndarray, pixels: int = BORDER) -> np.ndarray:
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pixels + 1, 2 * pixels + 1))
    return cv2.dilate(sore.astype(np.uint8), disk).astype(bool)


def cut(image: np.ndarray, shape: np.ndarray, sore: np.ndarray) -> Piece:
    """The part of the photo in `shape`, made smaller if it is too large to move around."""
    y, x = np.nonzero(shape)
    box = np.s_[y.min() : y.max() + 1, x.min() : x.max() + 1]
    height, width = shape[box].shape
    scale = min(1, LARGEST / max(height, width))
    size = (max(8, round(width * scale)), max(8, round(height * scale)))
    masks = [
        cv2.resize(mask[box].astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
        for mask in (shape, sore)
    ]
    return Piece(cv2.resize(image[box], size, interpolation=cv2.INTER_AREA), *masks)


def put(piece: Piece, photo: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """The photo with the piece at a random place, and which of its pixels are a sore now."""
    (height, width), (rows, columns) = piece.shape.shape, photo.shape[:2]
    top = int(rng.integers(SPACE, rows - height - SPACE + 1))
    left = int(rng.integers(SPACE, columns - width - SPACE + 1))
    box = np.s_[top : top + height, left : left + width]
    source, shape = photo.copy(), np.zeros((rows, columns), np.uint8)
    source[box], shape[box] = piece.image, 255 * piece.shape
    sore = np.zeros((rows, columns), dtype=bool)
    sore[box] = piece.sore
    y, x = np.nonzero(shape)  # OpenCV wants to know where the middle of the shape goes
    middle = (int(x.min() + x.max() + 1) // 2, int(y.min() + y.max() + 1) // 2)
    return cv2.seamlessClone(source, photo, shape, middle, cv2.NORMAL_CLONE), sore


def move_away(
    shape: np.ndarray, sore: np.ndarray, rng: np.random.Generator, tries: int = 20
) -> np.ndarray | None:
    """The same shape at a place without a sore, or None if no such place was found."""
    rows, columns = shape.shape
    for _ in range(tries):
        down, right = (int(rng.integers(-size + 1, size)) for size in (rows, columns))
        shift = np.array([[1, 0, right], [0, 1, down]], dtype=np.float32)
        moved = cv2.warpAffine(shape.astype(np.uint8), shift, (columns, rows)).astype(bool)
        if moved.sum() > 0.9 * shape.sum() and not (moved & sore).any():
            return moved
    return None


def twins(
    healthy: np.ndarray,
    photos: Sequence[np.ndarray],
    sores: Sequence[np.ndarray],
    rng: np.random.Generator,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Both twins of a photo of a healthy mouth, each with its pixels of a sore.

    `photos` are those with a sore, and `sores` say where it is. One is drawn for every twin. The
    second twin is missing if no photo has a place for the shape next to its sore.
    """
    first = int(rng.integers(len(photos)))
    shape = with_border(sores[first])
    result = [put(cut(photos[first], shape, sores[first]), healthy, rng)]
    for second in rng.permutation(len(photos))[:20]:
        if (moved := move_away(shape, with_border(sores[second]), rng)) is not None:
            nothing = np.zeros_like(moved)
            result.append(put(cut(photos[second], moved, nothing), healthy, rng))
            break
    return result
