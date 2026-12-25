"""Checks what the app says about a photo. The tests with a network use a small one with random
weights, so that nothing is downloaded."""

from dataclasses import replace

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from oralcls import safety  # noqa: E402
from oralcls.constants import CLASS_INFO, CLASS_NAMES, NUM_CLASSES  # noqa: E402
from oralcls.data.changes import CHANGES  # noqa: E402
from oralcls.safety import (  # noqa: E402
    ADVICE,
    OUTCOMES,
    WORDS,
    Knowledge,
    could_be,
    decide,
    describe,
    like_a_mouth,
    like_a_sore,
    likeness,
    sends_to_dentist,
    sharpness,
    words_for,
)

LIMITS = {"mouth": 0.7, "sharpness": 2.0, "sore": 1.0, "sure": 0.6}


def answer(**chances: float) -> np.ndarray:
    """The probabilities of the 7 classes. What is not named shares the rest."""
    rest = (1 - sum(chances.values())) / (NUM_CLASSES - len(chances))
    return np.array([chances.get(name, rest) for name in CLASS_NAMES])


def noise(*shape: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, shape, dtype=np.uint8)


# --- the decision -----------------------------------------------------------------------------

GOOD = {"mouth": 0.9, "sharpness": 5.0, "sore": 3.0}
CASES = [
    # what is wrong with the photo, what the model says, what comes out
    ({}, {"CaS": 0.9}, "answer"),
    ({}, {"CaS": 0.5}, "not sure"),
    ({"sore": 0.9}, {"CaS": 0.9}, "no sore"),
    ({"sore": 0.9}, {"CaS": 0.5}, "no sore"),
    ({"sore": 0.9}, {"MC": 0.5}, "cancer"),  # the alarm comes before the check for a sore
    ({}, {"MC": 0.2, "OC": 0.2, "OLP": 0.6}, "cancer"),  # both kinds of cancer count together
    ({}, {"MC": 0.2, "OC": 0.1, "OLP": 0.65}, "answer"),
    ({"sharpness": 1.0}, {"MC": 0.9}, "blurry"),
    ({"mouth": 0.6}, {"MC": 0.9}, "no mouth"),
    ({"mouth": 0.6, "sharpness": 1.0}, {"MC": 0.9}, "no mouth"),
]


@pytest.mark.parametrize(("wrong", "says", "outcome"), CASES)
def test_the_first_no_decides(wrong, says, outcome):
    scores = {name: np.array([value]) for name, value in {**GOOD, **wrong}.items()}
    assert decide(scores, answer(**says)[None], LIMITS, 0.3761).tolist() == [outcome]


def test_many_photos_are_decided_like_one_after_the_other():
    rows = [{**GOOD, **wrong} for wrong, _, _ in CASES]
    scores = {name: np.array([row[name] for row in rows]) for name in GOOD}
    chances = np.stack([answer(**says) for _, says, _ in CASES])
    assert decide(scores, chances, LIMITS, 0.3761).tolist() == [case[2] for case in CASES]


def test_a_score_at_the_limit_is_enough():
    scores = {name: np.array([LIMITS[name]]) for name in GOOD}
    assert decide(scores, answer(OT=0.6)[None], LIMITS, 0.3761)[0] == "answer"


def test_a_check_without_a_limit_is_not_used():
    scores = {name: np.array([-99.0]) for name in GOOD}
    chances = answer(OT=0.2)[None]
    assert decide(scores, chances, {}, 0.3761)[0] == "answer"
    assert decide(scores, chances, {"sore": 1.0}, 0.3761)[0] == "no sore"
    with pytest.raises(ValueError, match="No such check"):
        decide(scores, chances, {"mouht": 1.0}, 0.3761)


def test_who_is_sent_to_a_dentist():
    outcomes = np.array([*OUTCOMES, "answer"])
    chances = np.stack([answer(CaS=0.9)] * len(OUTCOMES) + [answer(OLP=0.9)])
    sent = dict(zip([*OUTCOMES, "lichen planus"], sends_to_dentist(outcomes, chances), strict=True))
    assert [name for name, yes in sent.items() if yes] == ["cancer", "not sure", "lichen planus"]


# --- the words --------------------------------------------------------------------------------


def test_there_are_words_for_everything_that_can_come_out():
    assert set(WORDS) | {"answer"} == set(OUTCOMES)
    assert set(ADVICE) == {info.code for info in CLASS_INFO if not info.malignant}
    for words in (*WORDS.values(), *ADVICE.values()):
        assert not words.title.endswith(".")
        assert words.text.endswith(".")
    for words in ADVICE.values():  # every named disease comes with a source and a way to help
        assert words.source.startswith("https://")
        assert (
            "See a do" in words.text or "see a dentist" in words.title or "See a de" in words.text
        )


def test_a_photo_without_a_sore_never_sounds_healthy():
    text = f"{WORDS['no sore'].title} {WORDS['no sore'].text}".lower()
    assert "doesn't mean that there is none" in text
    assert "dentist" in text
    assert "healthy" not in text


def test_the_words_fit_the_first_answer():
    assert words_for("answer", answer(OT=0.7)) == ADVICE["OT"]
    assert words_for("cancer", answer(OC=0.7)) == WORDS["cancer"]
    text = words_for("not sure", answer(CaS=0.3, OT=0.4)).text
    assert (
        text == "It could be oral thrush or canker sores. Please show it to a dentist or a doctor."
    )


@pytest.mark.parametrize(
    ("says", "names"),
    [
        ({"CaS": 0.55}, "canker sores"),
        (
            {"OLP": 0.4, "CaS": 0.25, "Gum": 0.2},
            "oral lichen planus, canker sores or gingivostomatitis",
        ),
        ({"MC": 0.18, "OC": 0.17, "OT": 0.5}, "oral thrush or cancer"),
        ({"MC": 0.12, "OC": 0.12, "OT": 0.5}, "oral thrush"),
        ({}, "canker sores"),  # all are equally likely
    ],
)
def test_what_it_could_be(says, names):
    assert could_be(answer(**says)) == names


# --- the scores -------------------------------------------------------------------------------


def test_only_the_most_similar_mouth_counts():
    mouths = np.array([[1, 0, 1, 0], [0, 1, 0, 1]], dtype=np.float32)
    photos = np.array([[1, 0, 1, 0], [0.6, 0.8, 0, 1], [-1, 0, 0, -1]], dtype=np.float32)
    np.testing.assert_allclose(likeness(photos, mouths), [1, 0.9, -0.5])


def test_a_photo_that_looks_like_something_else_is_less_like_a_mouth():
    mouths, others = np.array([[1, 0, 1, 0]]), np.array([[0, 1, 0, 1], [0.6, 0.8, 1, 0]])
    photos = np.array([[1, 0, 1, 0], [0, 1, 0, 1]])
    np.testing.assert_allclose(like_a_mouth(photos, mouths, others, 0.5), [1 - 0.4, 0 - 0.5])
    np.testing.assert_allclose(like_a_mouth(photos, mouths, others, 0), [1, 0])


def test_every_piece_gets_its_own_score():
    pieces = np.array([[[1, 0], [0, 1]], [[2, 2], [0, 0]]], dtype=np.float32)
    scores = like_a_sore(pieces, np.array([1, -1, 0.5], dtype=np.float32))
    np.testing.assert_allclose(scores, [[1.5, -0.5], [0.5, 0.5]])


def test_blurry_photos_are_less_sharp():
    image = noise(256, 256, 3)
    mild, strong = (sharpness(CHANGES[f"blur_{name}"](image)) for name in ("mild", "strong"))
    assert sharpness(image) > mild + 2 > strong + 3
    # The limit in the settings is a logarithm. A photo of one colour has a variance of zero.
    assert sharpness(np.zeros((256, 256, 3), np.uint8)) == pytest.approx(np.log(1e-3))


def test_what_was_learned_is_saved_and_loaded(tmp_path):
    mouths, others = np.eye(3, 4, dtype=np.float32), np.ones((2, 4), dtype=np.float32)
    known = Knowledge("a", 252, (8, 11), 5, 0.25, mouths, others, np.arange(5) / 3)
    known.save(tmp_path / "new" / "checks.npz")
    again = Knowledge.load(tmp_path / "new" / "checks.npz")
    assert (again.network, again.image_size, again.blocks) == ("a", 252, (8, 11))
    assert (again.hottest, again.against) == (5, 0.25)
    np.testing.assert_array_equal(again.mouths, mouths)
    np.testing.assert_array_equal(again.others, others)
    np.testing.assert_allclose(again.sore, known.sore, rtol=1e-6)


# --- with a network ---------------------------------------------------------------------------

NETWORK, SIZE = "deit_tiny_patch16_224.fb_in1k", 64  # 4 x 4 pieces


@pytest.fixture(scope="module")
def network():
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    pytest.importorskip("albumentations")
    from oralcls.models.pretrained import PretrainedClassifier

    torch.manual_seed(0)
    model = PretrainedClassifier(NETWORK, SIZE, pretrained=False)
    torch.nn.init.normal_(model.head.weight, std=0.1)
    return model.eval().requires_grad_(False)


def test_photos_and_pieces_are_described_like_the_network_sees_them(network):
    import torch

    from oralcls.heatmap import prepare

    images = [noise(256, 256, 3, seed=i) for i in range(2)]
    photos, pieces = describe(network.body, images, SIZE, (7, 11))
    assert photos.shape == (2, 2 * 192) and pieces.shape == (2, 16, 2 * 192)
    np.testing.assert_allclose((photos**2).sum(axis=1), 2, rtol=1e-5)
    with torch.no_grad():
        tokens = network.body.forward_features(prepare(images, SIZE)).numpy()
    np.testing.assert_allclose(pieces[..., 192:], tokens[:, 1:], atol=1e-4)
    first = tokens[:, 0] / np.linalg.norm(tokens[:, 0], axis=1, keepdims=True)
    np.testing.assert_allclose(photos[:, :192], first, atol=1e-5)
    mean = tokens[:, 1:].mean(axis=1)
    mean /= np.linalg.norm(mean, axis=1, keepdims=True)
    np.testing.assert_allclose(photos[:, 192:], mean, atol=1e-5)


@pytest.fixture()
def screener(network):
    """An app that knows one photo of a mouth, and that finds a sore everywhere."""
    from oralcls.data.transforms import squash

    known, _ = describe(network.body, [squash(noise(300, 200, 3))], SIZE, (7, 11))
    other, _ = describe(network.body, [np.zeros((256, 256, 3), np.uint8)], SIZE, (7, 11))
    sore = np.r_[np.zeros(384), 2.0]
    knowledge = Knowledge(NETWORK, SIZE, (7, 11), 3, 0.0, known, other, sore)
    app = {"limits": {**LIMITS, "mouth": 0.9999}, "cancer_limit": 1.0, "heatmap": "grad_cam"}
    return safety.Screener(network, network.body, knowledge, app)


def test_a_photo_of_any_size_gets_an_answer(network, screener):
    from oralcls.heatmap import answers, prepare

    outcome, chances = screener(noise(300, 200, 3))
    assert outcome == "not sure"
    expected = answers(network, prepare([noise(300, 200, 3)], SIZE))[0]
    np.testing.assert_allclose(chances, expected, atol=1e-6)
    assert screener(np.zeros((90, 80, 3), np.uint8))[0] == "no mouth"
    screener.app["limits"]["sure"] = chances.max() - 1e-4
    assert screener(noise(300, 200, 3))[0] == "answer"


def test_the_pieces_that_look_most_like_a_sore_count(network, screener):
    images = [noise(256, 256, 3, seed=i) for i in range(3)]
    row = np.random.default_rng(0).normal(size=385)
    screener.knowledge = replace(screener.knowledge, sore=row)
    scores, pieces = screener.scores(images)
    assert pieces.shape == (3, 16)
    expected = [sum(sorted(row)[-3:]) / 3 for row in pieces.tolist()]
    np.testing.assert_allclose(scores["sore"], expected, rtol=1e-5)
    _, numbers = describe(network.body, images, SIZE, (7, 11))
    np.testing.assert_allclose(pieces, numbers @ row[:-1] + row[-1], rtol=1e-4)


def test_both_kinds_of_known_photos_count(screener):
    from oralcls.data.transforms import squash

    images = [squash(noise(300, 200, 3)), np.zeros((256, 256, 3), np.uint8)]  # both are known
    alike = screener.scores(images)[0]["mouth"][1]
    screener.knowledge = replace(screener.knowledge, against=0.5)
    found = screener.scores(images)[0]["mouth"]
    np.testing.assert_allclose(found, [1 - 0.5 * alike, alike - 0.5], atol=1e-3)


def test_the_command_prints_what_the_app_says(network, screener, tmp_path, monkeypatch, capsys):
    from oralcls.models.pretrained import save_classifier

    save_classifier(network, tmp_path, {"network": NETWORK, "image_size": SIZE, "mirror": True})
    screener.knowledge.save(tmp_path / "checks.npz")
    monkeypatch.setattr("oralcls.models.pretrained.load_body", lambda *about: network.body)
    lines = [f"    {name}: {value}" for name, value in screener.app["limits"].items()]
    text = "app:\n  cancer_limit: 1.0\n  heatmap: grad_cam\n  limits:\n" + "\n".join(lines) + "\n"
    (tmp_path / "app.yaml").write_text(text, encoding="utf-8")
    photo = tmp_path / "my photo.png"
    photo.write_bytes(cv2.imencode(".png", noise(300, 200, 3)[..., ::-1])[1].tobytes())
    options = ["--model", str(tmp_path), "--checks", str(tmp_path / "checks.npz")]
    options += ["--config", str(tmp_path / "app.yaml"), "--out", str(tmp_path / "out")]
    assert safety.main([str(photo), *options]) == 0
    printed = capsys.readouterr().out
    assert printed.startswith("I'm not sure what this is\nIt could be ")
    assert safety.NOTE in printed
    heatmap = tmp_path / "out" / "my photo.png"
    assert heatmap.exists()

    # Without a sore there is no answer to explain.
    heatmap.unlink()
    (tmp_path / "app.yaml").write_text(text + "    sore: 1000\n", encoding="utf-8")
    assert safety.main([str(photo), *options]) == 0
    assert capsys.readouterr().out.startswith("I can't see a sore in this photo")
    assert not heatmap.exists()
