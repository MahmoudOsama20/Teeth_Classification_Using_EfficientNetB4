"""Make photos look like bad phone photos, to measure how much a model suffers from it.

Every change comes in two strengths. A `mild` one is a photo that many people would still send. A
`strong` one is a photo that the app should ask to take again. Nothing here is random, so every
model is tested on the same changed photos.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import cv2
import numpy as np

# Changes in the order of the report. The names of the changes are `<kind>_<strength>`.
KINDS = {
    "blur": "Blurry",
    "dark": "Too dark",
    "bright": "Too bright",
    "yellow": "Yellow light",
    "tilt": "Tilted",
    "compressed": "Heavily compressed",
}
STRENGTHS = ("mild", "strong")


def blur(image: np.ndarray, sigma: float) -> np.ndarray:
    """Out of focus. `sigma` is in pixels of a photo that is 256 pixels wide."""
    return cv2.GaussianBlur(image, (0, 0), sigma * image.shape[1] / 256)


def light(image: np.ndarray, red: float, green: float, blue: float) -> np.ndarray:
    """Multiply the light that reached the camera. Brighter than white stays white."""
    seen = (image / 255) ** 2.2 * (red, green, blue)
    return (255 * np.clip(seen, 0, 1) ** (1 / 2.2)).round().astype(np.uint8)


def turn(image: np.ndarray, degrees: float) -> np.ndarray:
    """Turn the photo. The corners are filled like in the training, so they don't stay black."""
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), degrees, 1)
    return cv2.warpAffine(image, matrix, (width, height), borderMode=cv2.BORDER_REFLECT_101)


def compress(image: np.ndarray, quality: int) -> np.ndarray:
    """Save as a small JPEG file and read it again, like some chat apps do."""
    options = [cv2.IMWRITE_JPEG_QUALITY, quality]
    _, data = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), options)
    return cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


CHANGES: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "blur_mild": partial(blur, sigma=1.5),
    "blur_strong": partial(blur, sigma=3.5),
    "dark_mild": partial(light, red=0.35, green=0.35, blue=0.35),
    "dark_strong": partial(light, red=0.1, green=0.1, blue=0.1),
    "bright_mild": partial(light, red=2.0, green=2.0, blue=2.0),
    "bright_strong": partial(light, red=4.5, green=4.5, blue=4.5),
    "yellow_mild": partial(light, red=1.0, green=0.8, blue=0.45),
    "yellow_strong": partial(light, red=1.0, green=0.65, blue=0.2),
    "tilt_mild": partial(turn, degrees=30),
    "tilt_strong": partial(turn, degrees=90),  # the phone was held sideways
    "compressed_mild": partial(compress, quality=12),
    "compressed_strong": partial(compress, quality=5),
}
