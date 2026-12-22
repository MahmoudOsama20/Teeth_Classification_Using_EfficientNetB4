import numpy as np
import pytest

pytest.importorskip("albumentations")

from oralcls.data.transforms import (  # noqa: E402
    IMAGENET_MEAN,
    IMAGENET_STD,
    eval_transform,
    train_transform,
)


def test_eval_transform_squashes_to_a_square_and_normalizes():
    gray = np.full((120, 200, 3), 128, dtype=np.uint8)
    out = eval_transform(64)(image=gray)["image"]
    assert out.shape == (64, 64, 3)
    assert out.dtype == np.float32
    expected = (128 / 255 - np.array(IMAGENET_MEAN)) / np.array(IMAGENET_STD)
    np.testing.assert_allclose(out.mean(axis=(0, 1)), expected, atol=0.02)


def test_train_transform_varies_but_repeats_with_the_same_seed():
    image = np.random.default_rng(0).integers(0, 255, (256, 256, 3), dtype=np.uint8)

    def draw(seed: int) -> list[np.ndarray]:
        transform = train_transform(64)
        transform.set_random_seed(seed)
        return [transform(image=image)["image"] for _ in range(3)]

    first, second = draw(1), draw(1)
    assert all(x.shape == (64, 64, 3) and x.dtype == np.float32 for x in first)
    assert all((a == b).all() for a, b in zip(first, second, strict=True))
    assert not (first[0] == first[1]).all()
