"""Checks the changes that imitate bad phone photos."""

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from oralcls.data.changes import CHANGES, KINDS, STRENGTHS  # noqa: E402


@pytest.fixture(scope="module")
def photo() -> np.ndarray:
    """A reddish picture with smooth areas, edges and fine detail."""
    rng = np.random.default_rng(0)
    image = cv2.resize(rng.integers(60, 200, (8, 8, 3), np.uint8), (256, 256))
    image[..., 0] = np.maximum(image[..., 0], 150)
    image[60:90, 40:200] = (220, 210, 200)
    return np.clip(image + rng.normal(0, 6, image.shape), 0, 255).astype(np.uint8)


def test_every_kind_has_both_strengths():
    assert list(CHANGES) == [f"{kind}_{strength}" for kind in KINDS for strength in STRENGTHS]


@pytest.mark.parametrize("kind", KINDS)
def test_strong_changes_a_photo_more_than_mild(photo, kind):
    before, distance = photo.copy(), []
    for strength in STRENGTHS:
        changed = CHANGES[f"{kind}_{strength}"](photo)
        assert (changed.shape, changed.dtype) == (photo.shape, np.uint8)
        np.testing.assert_array_equal(changed, CHANGES[f"{kind}_{strength}"](photo))
        distance.append(np.abs(changed.astype(int) - photo).mean())
    assert 0.5 < distance[0] < distance[1]
    np.testing.assert_array_equal(photo, before)  # the photo itself stays as it is


def test_changes_do_what_their_names_say(photo):
    def colours(name: str) -> np.ndarray:
        return CHANGES[name](photo).mean(axis=(0, 1)) / photo.mean(axis=(0, 1))

    assert (colours("dark_mild") < 0.75).all()
    assert (colours("bright_mild") > 1.05).all()
    red, green, blue = colours("yellow_strong")
    assert red > 0.99 > green > blue
    np.testing.assert_allclose(colours("compressed_mild"), 1, atol=0.05)  # red stays red
    np.testing.assert_array_equal(CHANGES["tilt_strong"](photo), np.rot90(photo))
