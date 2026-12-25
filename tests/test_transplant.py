"""Checks how sores are put into photos of healthy mouths."""

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from oralcls.transplant import (  # noqa: E402
    BORDER,
    LARGEST,
    SPACE,
    cut,
    move_away,
    put,
    sore_of,
    twins,
    with_border,
)


@pytest.fixture()
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


def pink(value: int = 180) -> np.ndarray:
    """A photo of a healthy place: one colour with a little noise."""
    noise = np.random.default_rng(1).integers(-4, 5, (256, 256, 3))
    return np.clip(np.array([value, 110, 110]) + noise, 0, 255).astype(np.uint8)


def with_square(top: int, left: int, size: int) -> tuple[np.ndarray, np.ndarray]:
    """A photo with a white sore, and where it is."""
    image, sore = pink(), np.zeros((256, 256), dtype=bool)
    sore[top : top + size, left : left + size] = True
    image[sore] = 250
    return image, sore


def test_two_outlines_that_overlap_are_filled():
    square = [[0.2, 0.2], [0.6, 0.2], [0.6, 0.6], [0.2, 0.6]]
    other = [[0.4, 0.4], [0.8, 0.4], [0.8, 0.8], [0.4, 0.8]]
    sore = sore_of([square, other])
    assert sore.shape == (256, 256)
    assert sore[128, 128] and sore[60, 60] and sore[200, 200]
    assert not sore[60, 200]
    assert 0.27 < sore.mean() < 0.29


def test_the_border_moves_with_the_sore():
    _, sore = with_square(100, 100, 20)
    wide = with_border(sore)
    assert wide[100 - BORDER, 110] and not wide[100 - BORDER - 1, 110]
    assert (wide & sore).sum() == sore.sum()


def test_a_large_piece_is_made_smaller():
    image, sore = with_square(10, 20, 230)
    piece = cut(image, sore, sore)
    assert piece.shape.shape == (LARGEST, LARGEST) == piece.image.shape[:2]
    assert piece.shape.all() and piece.sore.all()
    image, sore = with_square(10, 20, 30)
    small = cut(image, with_border(sore), sore)
    assert small.image.shape[:2] == (30 + 2 * BORDER,) * 2
    assert small.sore.sum() == 900


def test_only_the_place_of_the_piece_changes(rng):
    image, sore = with_square(100, 100, 40)
    healthy = pink(150)
    photo, place = put(cut(image, with_border(sore), sore), healthy, rng)
    assert place.sum() == 1600
    around = with_border(place, BORDER + 2)
    np.testing.assert_array_equal(photo[~around], healthy[~around])
    brighter = photo[place].astype(int).sum(axis=1) - healthy[place].astype(int).sum(axis=1)
    assert (brighter > 60).mean() > 0.95
    rows, columns = np.nonzero(place)
    assert min(rows.min(), columns.min()) >= SPACE
    assert max(rows.max(), columns.max()) < 256 - SPACE


def test_the_colours_of_a_piece_fit_its_new_place(rng):
    dark, sore = np.full((256, 256, 3), 60, np.uint8), np.zeros((256, 256), dtype=bool)
    sore[100:140, 100:140] = True
    healthy = pink(190)
    photo, place = put(cut(dark, with_border(sore), sore), healthy, rng)
    assert np.abs(photo.astype(int) - healthy)[place].mean() < 20  # it isn't dark any more


def test_a_piece_goes_everywhere_even_if_it_is_as_large_as_possible(rng):
    image, sore = with_square(0, 0, 256)
    piece = cut(image, sore, sore)
    places = [put(piece, pink(), rng)[1] for _ in range(20)]
    corners = {tuple(np.argwhere(place)[0]) for place in places}
    assert len(corners) > 10


def test_a_place_without_a_sore_has_the_same_shape(rng):
    _, sore = with_square(30, 30, 60)
    shape = with_border(sore)
    moved = move_away(shape, sore, rng, tries=200)
    assert not (moved & sore).any()
    assert moved.sum() > 0.9 * shape.sum()
    assert move_away(shape, np.ones_like(sore), rng) is None


def test_every_healthy_photo_gets_a_twin_with_and_one_without_a_sore(rng):
    photos, sores = zip(with_square(60, 60, 30), with_square(150, 90, 20), strict=True)
    healthy = pink(140)
    (first, sore), (second, nothing) = twins(healthy, photos, sores, rng)
    assert sore.sum() in (900, 400)
    assert not nothing.any()
    for twin in (first, second):
        assert twin.shape == healthy.shape
        assert 0 < (twin != healthy).any(axis=2).mean() < 0.05
    bright = [(twin.astype(int).sum(axis=2) > 550).sum() for twin in (first, second)]
    assert bright[0] > 300
    assert bright[1] == 0


def test_a_sore_without_a_place_next_to_it_gives_one_twin(rng):
    image, sore = with_square(0, 0, 256)
    assert len(twins(pink(), [image], [sore], rng)) == 1
