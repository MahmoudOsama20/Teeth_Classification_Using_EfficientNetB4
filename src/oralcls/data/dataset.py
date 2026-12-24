"""PyTorch dataset and loaders for the photos. Needs torch (the `train` extra)."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import (
    DataLoader,
    Dataset,
    RandomSampler,
    WeightedRandomSampler,
    get_worker_info,
)

from oralcls.constants import LABEL_TO_INDEX
from oralcls.data.dedup import read_rgb
from oralcls.data.transforms import IMAGENET_MEAN, IMAGENET_STD
from oralcls.jobs import sampling_weights


class PhotoDataset(Dataset):
    """Photos as RGB uint8 with their labels. The transform must not normalize, see `to_input`.

    All photos stay in memory, so training never waits for the disk.
    """

    def __init__(self, root: str | Path, files: pd.DataFrame, transform: Callable) -> None:
        with ThreadPoolExecutor(8) as pool:
            self.images = list(pool.map(lambda path: read_rgb(Path(root) / path), files["path"]))
        self.labels = files["label"].map(LABEL_TO_INDEX).tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        image = self.transform(image=self.images[i])["image"]
        return torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))), self.labels[i]


def to_input(images: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Move a batch to the device and normalize it there, exactly like `eval_transform` does.

    On two GPUs the few CPU cores are the bottleneck, so they don't have to do this step.
    """
    images = images.to(device, non_blocking=True, memory_format=torch.channels_last).float()
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    return (images / 255 - mean) / std


def _seed_worker(_: int) -> None:
    """Give every loading process its own random numbers.

    Without this they all start with a copy of the same ones and repeat each other's augmentations.
    """
    worker = get_worker_info()
    worker.dataset.transform.set_random_seed(worker.seed % 2**32)
    cv2.setNumThreads(0)


def _loader(dataset: PhotoDataset, seed: int, **options) -> DataLoader:
    dataset.transform.set_random_seed(seed)  # used when there are no loading processes
    # OpenCV's own threads don't survive the copy of this process that Linux makes for a worker, and
    # a worker that waits for them never ends. So OpenCV gets none, here and in the workers.
    cv2.setNumThreads(0)
    return DataLoader(
        dataset,
        worker_init_fn=_seed_worker,
        generator=torch.Generator().manual_seed(seed),
        pin_memory=torch.cuda.is_available(),
        **options,
    )


def training_loader(
    dataset: PhotoDataset, files: pd.DataFrame, n_images: int, balanced: bool, seed: int, **options
) -> DataLoader:
    """One long pass of `n_images` random photos, in full batches."""
    order = torch.Generator().manual_seed(seed)
    if balanced:
        sampler = WeightedRandomSampler(sampling_weights(files), n_images, generator=order)
    else:
        sampler = RandomSampler(dataset, num_samples=n_images, generator=order)
    return _loader(dataset, seed, sampler=sampler, drop_last=True, **options)


def scoring_loader(dataset: PhotoDataset, **options) -> DataLoader:
    """Every photo once, in the order of the files."""
    return _loader(dataset, seed=0, shuffle=False, **options)
