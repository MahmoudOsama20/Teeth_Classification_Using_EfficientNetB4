"""Checks the heatmaps with a small network. Random weights, so that nothing is downloaded."""

import copy

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
torch = pytest.importorskip("torch")
pytest.importorskip("timm")
pytest.importorskip("albumentations")
pytest.importorskip("threadpoolctl")

from oralcls import heatmap  # noqa: E402
from oralcls.constants import MALIGNANT_INDICES, NUM_CLASSES  # noqa: E402
from oralcls.data.transforms import squash  # noqa: E402
from oralcls.heatmap import (  # noqa: E402
    FAST,
    NOTE,
    WAYS,
    against_the_rest,
    answers,
    explain,
    grad_cam,
    heatmaps,
    hottest,
    patch_map,
    prepare,
    spotlight,
)
from oralcls.models.pretrained import (  # noqa: E402
    PretrainedClassifier,
    describe_photos,
    save_classifier,
)
from oralcls.outside import ask_model  # noqa: E402

NETWORK, SIZE, PIECE = "deit_tiny_patch16_224.fb_in1k", 64, 16  # 4 x 4 pieces
CLASSES = [(0,), (2,), (3, 4)]


@pytest.fixture(scope="module")
def model() -> PretrainedClassifier:
    torch.manual_seed(0)
    model = PretrainedClassifier(NETWORK, SIZE, pretrained=False)
    torch.nn.init.normal_(model.head.weight, std=0.1)
    return model.eval().requires_grad_(False)


@pytest.fixture(scope="module")
def photos() -> torch.Tensor:
    return torch.rand(3, 3, SIZE, SIZE, generator=torch.Generator().manual_seed(1)) * 4 - 2


def noise(*shape: int) -> np.ndarray:
    return np.random.default_rng(0).integers(0, 256, shape, dtype=np.uint8)


# --- answers without a part of the photo ------------------------------------------------------


def test_the_answers_are_those_of_the_saved_model(model, tmp_path):
    save_classifier(model, tmp_path, {"network": NETWORK, "image_size": SIZE, "mirror": True})
    images = [noise(300, 200, 3), noise(100, 256, 3)]
    expected = ask_model([squash(image) for image in images], tmp_path, "cpu")
    np.testing.assert_allclose(answers(model, prepare(images, SIZE)), expected, atol=1e-6)


def test_a_piece_that_is_left_out_has_no_say(model, photos):
    hidden = torch.zeros(3, 4, 4, dtype=torch.bool)
    hidden[0, 1, 0] = hidden[1, 3, 2] = hidden[2, 0, 3] = True
    changed = photos.clone()
    changed[0, :, PIECE : 2 * PIECE, :PIECE] = 0
    changed[1, :, 3 * PIECE :, 2 * PIECE : 3 * PIECE] = 1
    changed[2, :, :PIECE, 3 * PIECE :] = -1
    without = answers(model, photos, hidden)
    torch.testing.assert_close(without, answers(model, changed, hidden))
    torch.testing.assert_close(without.sum(dim=1), torch.ones(3))
    for other in (answers(model, photos), answers(model, changed)):
        assert ((without - other).abs().sum(dim=1) > 1e-3).all()


def test_the_mirror_image_loses_the_same_piece(model, photos):
    hidden = torch.zeros(3, 4, 4, dtype=torch.bool)
    hidden[:, 1, 0] = True
    both = [
        answers(model, photos, hidden, mirror=False),
        answers(model, photos.flip(3), hidden.flip(2), mirror=False),
    ]
    torch.testing.assert_close(answers(model, photos, hidden), sum(both) / 2)


def test_every_photo_loses_equally_many_pieces_and_keeps_some(model, photos):
    before, hidden = answers(model, photos), torch.zeros(3, 4, 4, dtype=torch.bool)
    hidden[0, 0, 0] = True
    with pytest.raises(ValueError, match="equally many"):
        answers(model, photos, hidden)
    with pytest.raises(ValueError, match="not all"):
        answers(model, photos, torch.ones_like(hidden))
    torch.testing.assert_close(answers(model, photos), before)  # nothing is left behind


# --- the three ways ---------------------------------------------------------------------------


def test_a_number_that_every_class_gets_is_not_in_the_map():
    weights = against_the_rest(CLASSES)
    torch.testing.assert_close(weights.sum(dim=1), torch.zeros(3))
    np.testing.assert_allclose(weights[2] + 1 / NUM_CLASSES, [0, 0, 0, 0.5, 0.5, 0, 0], atol=1e-6)


def test_the_patch_map_adds_up_to_what_the_pieces_say(model, photos):
    weights, half = against_the_rest(CLASSES), model.body.num_features
    summary = describe_photos(model.body, photos)[:, :half]  # the class token
    rest = summary @ model.head.weight[:, :half].T + model.head.bias
    expected = ((model(photos) - rest) * weights).sum(dim=1)
    maps = patch_map(model, photos, weights)
    torch.testing.assert_close(maps.mean(dim=(1, 2)), expected, atol=1e-4, rtol=1e-4)


def test_grad_cam_is_the_signal_times_its_effect(model, photos):
    """The effect of every channel is measured here: add a little to it in all pieces at once."""
    model, photos = copy.deepcopy(model).double(), photos[:1].double()
    weights, little = against_the_rest(CLASSES[:1]).double(), 1e-4
    seen, add = [], [torch.zeros(model.body.num_features, dtype=torch.double)]

    def change(module, inputs, output):
        seen.append(output[0, 1:])
        output = output.clone()
        output[:, 1:] += add[0]
        return output

    maps = grad_cam(model, photos, weights)[0]
    model.body.blocks[-1].norm1.register_forward_hook(change)
    before, effects = (model(photos) * weights).sum(), []
    for channel in torch.eye(model.body.num_features, dtype=torch.double) * little:
        add[0] = channel
        effects.append(((model(photos) * weights).sum() - before) / little / 16)
    expected = (seen[0] @ torch.stack(effects)).view(4, 4)
    torch.testing.assert_close(maps, expected, rtol=1e-3, atol=1e-5)


def test_hiding_shows_how_much_less_sure_the_model_gets(model, photos):
    maps = heatmaps(model, photos, CLASSES, "hiding")
    hidden = torch.zeros(3, 4, 4, dtype=torch.bool)
    hidden[:, 2:, :2] = True
    fall = answers(model, photos) - answers(model, photos, hidden)
    expected = torch.stack(
        [row[list(chosen)].sum() for row, chosen in zip(fall, CLASSES, strict=True)]
    )
    torch.testing.assert_close(maps[:, 2:, :2], expected[:, None, None].expand(3, 2, 2))


@pytest.mark.parametrize("way", WAYS)
def test_the_mirror_image_gets_the_mirrored_map(model, photos, way):
    maps = heatmaps(model, photos, CLASSES, way)
    assert maps.shape == (3, 4, 4) and maps.flatten(1).std(dim=1).min() > 0
    mirrored = heatmaps(model, photos.flip(3), CLASSES, way)
    torch.testing.assert_close(mirrored, maps.flip(2), atol=1e-5, rtol=1e-3)


@pytest.mark.parametrize("way", WAYS)
def test_the_map_finds_the_piece_that_the_answer_comes_from(model, way):
    """The last layer is made to look for one bright piece, so that is where the map has to peak."""
    model, photo = copy.deepcopy(model), torch.zeros(1, 3, SIZE, SIZE)
    photo[:, :, PIECE : 2 * PIECE, 3 * PIECE :] = 2  # second row, last column
    pieces = model.body.forward_features(photo)[0, 1:]
    model.head.weight.zero_()
    direction = pieces[7] - pieces[[0, 1, 2, 8, 9, 10]].mean(dim=0)
    model.head.weight[5, -model.body.num_features :] = direction / direction.norm()
    maps = heatmaps(model, photo, [(5,)], way)
    if way == "hiding":  # its parts are 2 x 2 pieces
        assert hottest(maps, 4 / 16)[0, :2, 2:].all()
    else:
        assert maps.argmax() == 7


def test_the_hottest_fifth_has_the_highest_numbers():
    maps = torch.stack([torch.arange(25.0), -torch.arange(25.0)]).view(2, 5, 5)
    marked = hottest(maps, 0.2)
    assert marked.flatten(1).sum(dim=1).tolist() == [5, 5]
    assert marked[0, 4].all() and marked[1, 0].all()


# --- pictures ---------------------------------------------------------------------------------


def test_only_what_speaks_for_the_answer_stays_in_colour():
    image, heat = np.full((60, 90, 3), (200, 100, 60), np.uint8), -np.ones((6, 9))
    heat[:, 6:] = 5
    shown = spotlight(image, heat)
    assert shown.shape == image.shape and shown.dtype == np.uint8
    np.testing.assert_array_equal(shown[:, 75:], image[:, 75:])
    dark = shown[:, :45]
    assert (dark == dark[..., :1]).all() and dark.max() < 50  # gray, and far darker than before
    np.testing.assert_array_equal(spotlight(image, -np.ones((6, 9)))[:, 45:], dark)


def test_a_cancer_alarm_gets_a_map_of_both_cancer_classes(model):
    model, image = copy.deepcopy(model), noise(80, 80, 3)
    model.head.weight.zero_()
    model.head.bias.copy_(torch.tensor([0, 0, 1.0, 0.9, 0.9, 0, 0]))
    chances, classes, heat = explain(model, image, "patch_map", cancer_limit=0.35)
    assert chances.argmax() == 2 and classes == tuple(MALIGNANT_INDICES) and heat.shape == (4, 4)
    assert explain(model, image, "patch_map", cancer_limit=0.5)[1] == (2,)


def test_the_command_draws_a_picture_and_says_what_it_is_not(model, tmp_path, capsys):
    save_classifier(model, tmp_path / "app", {"network": NETWORK, "image_size": SIZE})
    cv2.imwrite(str(tmp_path / "mouth.jpg"), noise(1500, 2048, 3))
    config = tmp_path / "app.yaml"
    config.write_text("app: {heatmap: null, cancer_limit: 0.4}\n", encoding="utf-8")
    command = [str(tmp_path / "mouth.jpg"), "--model", str(tmp_path / "app")]
    command += ["--config", str(config), "--out", str(tmp_path / "maps")]
    with pytest.raises(SystemExit, match="No way"):
        heatmap.main(command)
    for way in FAST:
        assert heatmap.main([*command, "--way", way]) == 0
        said = capsys.readouterr().out
        assert NOTE in said and said.count("%") == 3
        picture = cv2.imread(str(tmp_path / "maps" / "mouth.png"))
        assert picture.shape == (750, 2048, 3)  # the photo at half its size, twice
        photo = cv2.imread(str(tmp_path / "mouth.jpg"))
        smaller = cv2.resize(photo, (1024, 750), interpolation=cv2.INTER_AREA)
        assert np.abs(picture[:, :1024].astype(int) - smaller).mean() < 2

    config.write_text("app: {heatmap: patch_map, cancer_limit: 0.0}\n", encoding="utf-8")
    assert heatmap.main(command) == 0
    assert "speaks for mouth cancer or oral cancer." in capsys.readouterr().out
