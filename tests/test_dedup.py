import numpy as np
import pandas as pd
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("threadpoolctl")

from oralcls.data.dedup import (  # noqa: E402
    count_inliers,
    images_to_compare,
    pair_table,
    sift_features,
    sift_scores,
)


def _texture(seed: int) -> np.ndarray:
    """A 256x256 image with enough structure for local features."""
    rng = np.random.default_rng(seed)
    coarse = rng.integers(0, 255, (24, 24, 3), dtype=np.uint8)
    image = cv2.resize(coarse, (256, 256), interpolation=cv2.INTER_CUBIC)
    for _ in range(25):
        x, y, r = (int(v) for v in rng.integers(10, 246, 3))
        color = tuple(int(c) for c in rng.integers(0, 255, 3))
        cv2.circle(image, (x, y), 4 + r % 14, color, -1)
    return image


def _crop_and_stretch(image: np.ndarray) -> np.ndarray:
    """Like a photo saved again: cropped, squashed back to a square and brightened."""
    crop = image[20:220, 40:250]
    return cv2.resize(np.clip(crop * 1.15 + 8, 0, 255).astype(np.uint8), (256, 256))


def test_sift_finds_a_cropped_and_stretched_copy():
    a, b = _texture(1), _texture(2)
    same = count_inliers(sift_features(a), sift_features(_crop_and_stretch(a)))
    other = count_inliers(sift_features(a), sift_features(b))
    assert same >= 20
    assert other < 6


def test_sift_scores_also_find_a_mirrored_copy():
    a = _texture(3)
    scores = sift_scores([a, _crop_and_stretch(a)[:, ::-1].copy(), _texture(4)], workers=2)
    assert scores[0, 1] >= 20
    assert scores[0, 2] < 6
    assert (scores == scores.T).all()


def test_images_to_compare_keeps_copies_of_ids_without_an_original():
    index = pd.DataFrame(
        {
            "path": ["a_1.jpg", "a_1 - Copy.jpg", "a_1_0_1.jpg", "b_2_0_1.jpg", "b_2_0_2.jpg"],
            "source_id": ["a_1", "a_1", "a_1", "b_2", "b_2"],
            "is_original": [True, True, False, False, False],
            "file_hash": ["x", "x", "y", "z", "w"],
        }
    )
    assert images_to_compare(index)["path"].tolist() == ["a_1.jpg", "b_2_0_1.jpg", "b_2_0_2.jpg"]


def test_pair_table_keeps_the_best_score_of_each_pair():
    ids = ["b_2", "a_10", "a_9", "b_2"]
    sift = np.array([[0, 3, 1, 9], [3, 0, 2, 5], [1, 2, 0, 1], [9, 5, 1, 0]])
    table = pair_table(ids, sift, sift * 10)
    rows = {(a, b): (s, d) for a, b, s, d in table.itertuples(index=False)}
    assert rows == {("a_9", "a_10"): (2, 20), ("a_10", "b_2"): (5, 50), ("a_9", "b_2"): (1, 10)}
