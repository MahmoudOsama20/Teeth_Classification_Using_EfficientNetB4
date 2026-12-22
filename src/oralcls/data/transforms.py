"""Image transforms for training and evaluation. Needs albumentations (the `train` extra).

The dataset photos were squashed to a square, so the app and the evaluation do the same: a plain
resize to a square, without keeping the proportions. Training adds random stretching for that
reason. Both return a normalized float32 array, still in height x width x channels order.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def eval_transform(
    size: int, mean: Sequence[float] = IMAGENET_MEAN, std: Sequence[float] = IMAGENET_STD
):
    """Resize to a square and normalize. The app must use exactly this."""
    import albumentations as A

    return A.Compose(
        [A.Resize(size, size, interpolation=cv2.INTER_AREA), A.Normalize(mean=mean, std=std)]
    )


def train_transform(
    size: int, mean: Sequence[float] = IMAGENET_MEAN, std: Sequence[float] = IMAGENET_STD
):
    """Random crop, stretch, mirror, small rotation, colour change and blur, then normalize.

    No vertical flips: the photos have an up and a down, and the app gets them the right way up.
    """
    import albumentations as A

    return A.Compose(
        [
            A.RandomResizedCrop((size, size), scale=(0.6, 1.0), ratio=(0.67, 1.5)),
            A.HorizontalFlip(p=0.5),
            A.Rotate(limit=20, border_mode=cv2.BORDER_REFLECT_101, p=0.5),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.03, p=0.8),
            A.GaussianBlur(blur_limit=(3, 5), p=0.1),
            A.Normalize(mean=mean, std=std),
        ]
    )
