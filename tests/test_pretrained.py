"""Checks the networks that are trained further. Random weights, so that nothing is downloaded."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
timm = pytest.importorskip("timm")

from oralcls.compare import AVERAGE_OF, SIZES  # noqa: E402
from oralcls.config import load_config  # noqa: E402
from oralcls.constants import NUM_CLASSES  # noqa: E402
from oralcls.models.pretrained import (  # noqa: E402
    PretrainedClassifier,
    describe_photos,
    downloaded,
    learning_rate_groups,
    load_body,
    load_classifier,
    save_classifier,
)
from oralcls.train import predict  # noqa: E402

TRANSFORMER, CONVOLUTIONS = "deit_tiny_patch16_224.fb_in1k", "test_efficientnet.r160_in1k"


@pytest.fixture(scope="module", params=[TRANSFORMER, CONVOLUTIONS])
def model(request) -> PretrainedClassifier:
    torch.manual_seed(0)
    return PretrainedClassifier(request.param, 32, dropout=0.2, drop_path=0.1, pretrained=False)


def test_a_new_model_calls_every_class_equally_likely(model):
    chances = model(torch.rand(3, 3, 32, 32)).softmax(dim=1)
    np.testing.assert_allclose(chances.detach(), np.full((3, NUM_CLASSES), 1 / NUM_CLASSES))


def test_every_weight_learns_and_the_first_layers_learn_least(model):
    groups = learning_rate_groups(model, lr=1e-4, head_lr=1e-3, first_layer=0.03)
    weights = [id(w) for group in groups for w in group["params"]]
    assert sorted(weights) == sorted(id(w) for w in model.parameters())  # each exactly once
    rate = {id(w): group["lr"] for group in groups for w in group["params"]}
    names = dict(model.named_parameters())
    assert rate[id(names["head.weight"])] == rate[id(names["head.bias"])] == 1e-3
    body = [rate[id(w)] for name, w in names.items() if name.startswith("body.")]
    assert max(body) == pytest.approx(1e-4)
    assert min(body) == body[0] == pytest.approx(3e-6)
    # From the first to the last layer the rate grows by the same factor every time.
    steps = np.unique(np.round(np.log(body), 9))
    np.testing.assert_allclose(np.diff(steps), np.diff(steps)[0], atol=1e-6)


def test_weights_on_the_disk_are_used_without_asking_a_website(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    file, asked = str(tmp_path / "model.safetensors"), []
    torch.manual_seed(0)
    weights = load_body(TRANSFORMER, 32, pretrained=False).state_dict()
    save_file(weights, file)
    monkeypatch.setattr(
        "huggingface_hub.try_to_load_from_cache", lambda *about: asked.append(about) or file
    )
    again = load_body(TRANSFORMER, 32).state_dict()
    assert asked == [(f"timm/{TRANSFORMER}", "model.safetensors")]
    assert again.keys() == weights.keys()
    assert all(torch.equal(again[name], weights[name]) for name in weights)


@pytest.mark.parametrize("answer", [None, object()])  # never asked for, or known to be missing
def test_weights_that_are_not_on_the_disk(monkeypatch, answer):
    monkeypatch.setattr("huggingface_hub.try_to_load_from_cache", lambda *about: answer)
    assert downloaded("timm/something") is None and downloaded(None) is None


def test_a_transformer_gives_the_class_token_and_the_mean_patch():
    torch.manual_seed(0)
    body = load_body(TRANSFORMER, 32, pretrained=False).eval()
    photos = torch.rand(2, 3, 32, 32)
    tokens = body.forward_features(photos)
    assert tokens.shape == (2, 1 + 4, body.num_features)  # one class token, 2 x 2 patches
    numbers = describe_photos(body, photos)
    torch.testing.assert_close(numbers[:, : body.num_features], tokens[:, 0])
    torch.testing.assert_close(numbers[:, body.num_features :], tokens[:, 1:].mean(dim=1))


def test_a_photo_and_its_mirror_image_get_the_same_answer(model):
    torch.nn.init.normal_(model.head.weight)
    photos = torch.randint(0, 256, (4, 3, 32, 32), dtype=torch.uint8)
    labels, cpu = torch.zeros(4), torch.device("cpu")
    chances = predict(model, [(photos, labels)], cpu, mirror=True)
    mirrored = predict(model, [(photos.flip(3), labels)], cpu, mirror=True)
    np.testing.assert_allclose(chances, mirrored, atol=1e-5)
    np.testing.assert_allclose(chances.sum(axis=1), 1, atol=1e-5)
    assert not np.allclose(chances, predict(model, [(photos, labels)], cpu), atol=1e-3)


def test_networks_that_expect_other_colours_are_refused():
    with pytest.raises(ValueError, match="normalized in another way"):
        load_body("test_vit.r160_in1k", 32, pretrained=False)


def test_the_networks_of_the_config_exist_and_have_the_listed_sizes():
    config = load_config("configs/train/models.yaml")
    networks = {name: run["network"] for name, run in config["runs"].items()}
    networks[config["probe"]["name"]] = config["probe"]["network"]
    networks["dinov2"] = load_config("configs/train/baseline.yaml")["probe"]["network"]
    sizes = {}
    for network in set(networks.values()):
        assert timm.is_model_pretrained(network)
        with torch.device("meta"):  # only the shapes, no memory
            body = load_body(network, 252, pretrained=False)
        sizes[network] = sum(w.numel() for w in body.parameters()) / 1e6
    for name, size in SIZES.items():
        if name in networks:
            assert size == pytest.approx(sizes[networks[name]], abs=0.05)
    assert SIZES["average"] == pytest.approx(sum(SIZES[name] for name in AVERAGE_OF), abs=0.11)


def test_a_saved_model_gives_the_same_answers(model, request, tmp_path):
    torch.nn.init.normal_(model.head.weight)
    network = request.node.callspec.params["model"]
    save_classifier(model, tmp_path, {"network": network, "image_size": 32, "mirror": True})
    saved, about = load_classifier(tmp_path)
    assert (about["network"], about["image_size"], about["mirror"]) == (network, 32, True)
    photos = torch.rand(4, 3, 32, 32)
    torch.testing.assert_close(saved(photos), model.eval()(photos))
    # A model for other classes, or in another order, must never be used by accident.
    text = (tmp_path / "model.json").read_text(encoding="utf-8")
    (tmp_path / "model.json").write_text(text.replace('"CaS"', '"XXX"'), encoding="utf-8")
    with pytest.raises(ValueError, match="other classes"):
        load_classifier(tmp_path)
