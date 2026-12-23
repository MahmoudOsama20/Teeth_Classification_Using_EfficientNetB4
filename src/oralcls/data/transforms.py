"""Image transforms for training and evaluation. Needs albumentations (the `train` extra).

The dataset photos were squashed to a square, so the app and the evaluation do the same: a plain
resize to a square, without keeping the proportions. Training adds random stretching for that
reason. `squash` makes a photo of any size and shape like those of the dataset.

The transforms return a normalized float32 array, still in height x width x channels order. With
`normalize=False` they return RGB uint8, and `oralcls.data.dataset.to_input` normalizes on the GPU.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DATASET_SIZE = 256  # width and height of every photo in the dataset


def squash(image: np.ndarray, size: int = DATASET_SIZE) -> np.ndarray:
    """What was done to every photo of the dataset. Photos from elsewhere need it first."""
    way = cv2.INTER_AREA if min(image.shape[:2]) > size else cv2.INTER_LINEAR
    return cv2.resize(image, (size, size), interpolation=way)


def _compose(steps: list, normalize: bool, mean: Sequence[float], std: Sequence[float]):
    import albumentations as A

    return A.Compose([*steps, A.Normalize(mean=mean, std=std)] if normalize else steps)


def eval_transform(
    size: int,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
    normalize: bool = True,
):
    """Resize to a square and normalize. The app must use exactly this, after `squash`."""
    import albumentations as A

    return _compose([A.Resize(size, size, interpolation=cv2.INTER_AREA)], normalize, mean, std)


def train_transform(
    size: int,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
    normalize: bool = True,
):
    """Random crop, stretch, mirror, small rotation, light and blur, then normalize.

    No vertical flips: the photos have an up and a down, and the app gets them the right way up.
    No change of hue: red, white and yellow patches mean different things in a mouth.
    """
    import albumentations as A

    steps = [
        A.RandomResizedCrop((size, size), scale=(0.6, 1.0), ratio=(0.67, 1.5)),
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=20, border_mode=cv2.BORDER_REFLECT_101, p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.0, p=0.8),
        A.GaussianBlur(blur_limit=(3, 5), p=0.1),
    ]
    return _compose(steps, normalize, mean, std)


def v1_transform(
    size: int,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
    normalize: bool = True,
):
    """The live augmentation of the v1 notebooks, only to repeat the old experiment.

    They used Keras `RandomFlip("horizontal")`, `RandomRotation(0.2)`, which is up to 72 degrees,
    and `RandomBrightness(0.2)`, on top of the pre-made augmented copies.
    """
    import albumentations as A

    steps = [
        A.Resize(size, size, interpolation=cv2.INTER_AREA),
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=72, border_mode=cv2.BORDER_REFLECT_101, p=1.0),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.0, p=1.0),
    ]
    return _compose(steps, normalize, mean, std)
