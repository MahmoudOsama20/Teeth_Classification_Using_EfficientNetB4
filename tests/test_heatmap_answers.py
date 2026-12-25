"""Checks the tests of the heatmaps with small random networks and made-up photos."""

import copy
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

cv2 = pytest.importorskip("cv2")
torch = pytest.importorskip("torch")
pytest.importorskip("timm")
pytest.importorskip("albumentations")
pytest.importorskip("threadpoolctl")

from oralcls import heatmap_answers, heatmap_rules  # noqa: E402
from oralcls.heatmap import (  # noqa: E402
    FAST,
    WAYS,
    answer_of,
    answers,
    heatmaps,
    hottest,
    prepare,
)
from oralcls.heatmap_answers import (  # noqa: E402
    agreement,
    ask,
    draw_others,
    draw_pairs,
    fifths,
    places,
    points,
    rank_correlation,
    same_place,
    shuffled,
)
from oralcls.metrics import PROBABILITY_COLUMNS  # noqa: E402
from oralcls.models.pretrained import PretrainedClassifier, save_classifier  # noqa: E402
from oralcls.outside import ask_model  # noqa: E402

NETWORK, SIZE = "deit_tiny_patch16_224.fb_in1k", 64  # 4 x 4 pieces
OPTIONS = {"hottest": 0.25, "others": 2, "shuffled": 1, "partners": 2}
PEOPLE = np.array(["ann", "bob", "cem", "dee", "eve", "eve"])
LIMIT = 0.475  # of the cancer alarm; with the first network, four of the six photos raise it


def network(seed: int) -> PretrainedClassifier:
    torch.manual_seed(seed)
    model = PretrainedClassifier(NETWORK, SIZE, pretrained=False)
    torch.nn.init.normal_(model.head.weight, std=0.1)
    return model.eval().requires_grad_(False)


@pytest.fixture(scope="module")
def model() -> PretrainedClassifier:
    return network(0)


@pytest.fixture(scope="module")
def photos() -> list[np.ndarray]:
    rng = np.random.default_rng(0)
    return [cv2.resize(rng.integers(0, 256, (5, 5, 3), dtype=np.uint8), (256, 256)) for _ in PEOPLE]


@pytest.fixture(scope="module")
def sores() -> np.ndarray:
    """The sore of every photo. The third one is large, the last two are at the same place."""
    marked = np.zeros((6, 4, 4), dtype=bool)
    marked[0, 0, 0] = marked[1, 3, 3] = marked[4, 1, 2] = marked[5, 1, 2] = True
    marked[2, 1:3, 1:3] = marked[3, 0, 2:] = True
    return marked


def test_the_rules_know_the_same_ways_to_make_a_heatmap():
    assert heatmap_rules.FAST == FAST and tuple(heatmap_rules.TITLES) == WAYS


def test_photos_that_hide_different_numbers_of_pieces_are_asked_in_groups(model, photos, sores):
    together = ask(model, photos, sores)
    for i, photo in enumerate(photos):
        alone = answers(model, prepare([photo], SIZE), torch.from_numpy(sores[i : i + 1]))
        np.testing.assert_allclose(together[i], alone[0], atol=1e-5)
    assert not np.allclose(together, ask(model, photos), atol=1e-3)


def test_photos_are_compared_with_other_people():
    others = draw_others(PEOPLE, 3, np.random.default_rng(0))
    assert others.shape == (6, 3)
    for person, drawn in zip(PEOPLE, others, strict=True):
        assert person not in PEOPLE[drawn] and len(set(drawn)) == 3


def test_the_first_test_leaves_out_the_hottest_pieces(model, photos):
    people = np.array([f"p{i}" for i in range(6)])
    table = fifths(model, photos, people, LIMIT, OPTIONS, seed=1)
    assert len(table) == 6 * len(WAYS)
    ready, chances = prepare(photos, SIZE), ask(model, photos)
    first = [answer_of(row, LIMIT) for row in chances]
    assert {len(classes) for classes in first} == {1, 2}
    for way in WAYS:
        rows, hot = table[table["way"] == way], hottest(heatmaps(model, ready, first, way), 0.25)
        assert hot.flatten(1).sum(dim=1).tolist() == [4] * 6
        after = answers(model, ready, hot).numpy()
        for column, numbers in (("own", after), ("sure", chances)):
            expected = [n[list(c)].sum() for n, c in zip(numbers, first, strict=True)]
            np.testing.assert_allclose(rows[column], expected, atol=1e-5)
        assert (rows["others"] - rows["own"]).abs().min() > 0
    # What hiding says is what happens, so on average its hottest fifth has to cost the most.
    lost = (table["sure"] - table["own"]).groupby(table["way"]).mean()
    assert lost["hiding"] >= lost[list(FAST)].max() - 1e-3


def test_a_shuffled_network_has_the_same_numbers_in_another_order(model):
    before = copy.deepcopy(model.state_dict())
    other, again, third = (shuffled(model, seed) for seed in (1, 1, 2))
    for name, weights in other.named_parameters():
        old = before[name]
        torch.testing.assert_close(weights.flatten().sort()[0], old.flatten().sort()[0])
        torch.testing.assert_close(model.state_dict()[name], old)  # the model itself is left alone
        torch.testing.assert_close(again.state_dict()[name], weights)
    assert not torch.equal(other.head.weight, model.head.weight)
    assert not torch.equal(other.head.weight, third.head.weight)


def test_the_agreement_is_that_of_the_ranks():
    rng = np.random.default_rng(0)
    a, b = torch.from_numpy(rng.random((2, 4, 4))), torch.from_numpy(rng.random((2, 4, 4)))
    pair = [pd.DataFrame({"a": x.flatten(), "b": y.flatten()}) for x, y in zip(a, b, strict=True)]
    expected = [table.rank().corr().loc["a", "b"] for table in pair]
    np.testing.assert_allclose(rank_correlation(a, b), expected)
    np.testing.assert_allclose(rank_correlation(a, a**3), 1)
    np.testing.assert_allclose(rank_correlation(a, -a), -1)


def test_every_heatmap_is_compared_with_shuffled_networks_and_the_second_answer(model, photos):
    table = agreement(model, photos, LIMIT, OPTIONS, seed=3)
    assert len(table) == 6 * len(FAST) * 2
    chances = ask(model, photos)
    first = [answer_of(row, LIMIT) for row in chances]
    rest = [np.delete(row, c).max() for row, c in zip(chances, first, strict=True)]
    second = [(row.tolist().index(best),) for row, best in zip(chances, rest, strict=True)]
    ready = prepare(photos, SIZE)
    maps = heatmaps(model, ready, first, "patch_map")
    expected = {
        "second answer": heatmaps(model, ready, second, "patch_map"),
        "shuffled 0": heatmaps(shuffled(model, 3), ready, first, "patch_map"),
    }
    for name, other in expected.items():
        rows = table[(table["way"] == "patch_map") & (table["compared"] == name)]
        np.testing.assert_allclose(rows["agreement"], rank_correlation(maps, other), atol=0.02)


def test_a_pair_shows_two_people_whose_sores_are_apart(sores):
    pairs = draw_pairs(sores, PEOPLE, partners=5, seed=0)
    fits = {
        (a, b)
        for a in range(6)
        for b in range(a + 1, 6)
        if PEOPLE[a] != PEOPLE[b] and not (sores[a] & sores[b]).any()
    }
    assert set(pairs) == fits and len(pairs) == len(fits) and (2, 4) not in pairs
    few = draw_pairs(sores, PEOPLE, partners=1, seed=0)
    assert set(few) < fits and {i for pair in few for i in pair} == set(range(6))

    # Two photos of one person are never a pair, also not if their sores are apart.
    corners = np.eye(16, dtype=bool)[:6].reshape(6, 4, 4)
    pairs = draw_pairs(corners, PEOPLE, partners=5, seed=0)
    assert set(pairs) == {(a, b) for a in range(6) for b in range(6) if a < b} - {
        (a, b) for a in range(6) for b in range(6) if PEOPLE[a] == PEOPLE[b]
    }


def test_the_change_is_measured_with_the_sore_and_without_it(model, photos, sores):
    row = places(model, photos, sores, [(0, 2), (1, 3)]).iloc[0]
    before = ask(model, photos)
    expected = {
        "a_with": (0, 0),  # photo, and the photo whose sore is at the hidden place
        "b_with": (2, 2),
        "a_free": (0, 2),
        "b_free": (2, 0),
    }
    for name, (photo, place) in expected.items():
        after = ask(model, [photos[photo]], sores[[place]])[0]
        change = np.abs(after - before[photo]).sum() / 2
        assert row[name] == pytest.approx(change, abs=1e-5) and change > 1e-3


def test_the_hottest_piece_is_looked_up_in_the_sore(model, photos):
    first = [answer_of(row, LIMIT) for row in ask(model, photos)]
    best = hottest(heatmaps(model, prepare(photos, SIZE), first, "patch_map"), 1 / 16).numpy()
    table = points(model, photos, best, PEOPLE, LIMIT, OPTIONS, seed=0)
    assert (table.loc[table["way"] == "patch_map", "own"] == 1).all()
    table = points(model, photos, ~best, PEOPLE, LIMIT, OPTIONS, seed=0)
    assert (table.loc[table["way"] == "patch_map", "own"] == 0).all()
    assert table["others"].isin([0, 0.5, 1]).all()


def test_the_same_model_uses_the_same_place(model, photos):
    cancer = [(3, 4)] * 6
    same = same_place(model, model, photos, PEOPLE, cancer, "patch_map", OPTIONS, seed=0)
    assert (same["same_place"] == 1).all()
    np.testing.assert_allclose(same["sure"], ask(model, photos)[:, 3:5].sum(axis=1), atol=1e-6)
    hot = hottest(heatmaps(model, prepare(photos, SIZE), cancer, "patch_map"), 0.25).numpy()
    without = ask(model, photos, hot)[:, 3:5].sum(axis=1)
    np.testing.assert_allclose(same["without"], without, atol=1e-6)
    other = same_place(network(5), model, photos, PEOPLE, cancer, "patch_map", OPTIONS, seed=0)
    assert other["same_place"].mean() < 0.8


# --- the commands, from the zip files to the tables -------------------------------------------


def png(image: np.ndarray) -> bytes:
    return cv2.imencode(".png", image[..., ::-1] if image.ndim == 3 else image)[1].tobytes()


@pytest.fixture
def setup(tmp_path, photos, sores) -> list[str]:
    """All files that the commands read, and the settings with their places."""
    files = {}  # collection: file names, kinds, people
    files["autooral"] = (
        [f"A/Val/data_val/{i}.png" for i in range(6)],
        ["Cancer", *["Mild canker sores"] * 5],
        PEOPLE,
    )
    files["bmiocd"] = (
        [f"B/{i}.png" for i in range(6)],
        [*["Cancer"] * 3, "No cancer", *["Cancer"] * 2],
        PEOPLE,
    )
    checksums = {}
    for name, (paths, _, _) in files.items():
        with zipfile.ZipFile(tmp_path / f"{name}.zip", "w") as archive:
            for i, path in enumerate(paths):
                archive.writestr(path, png(photos[i][:, ::-1] if name == "bmiocd" else photos[i]))
                mask = np.kron(sores[i], np.ones((8, 8))).astype(np.uint8) * 255
                archive.writestr(
                    path.replace("/data_", "/mask_") + ("" if "/data_" in path else ".mask"),
                    png(mask),
                )
        data = (tmp_path / f"{name}.zip").read_bytes()
        checksums[name] = "sha256:" + hashlib.sha256(data).hexdigest()

    sections = {}
    for section, run, seed in (("app", "new", 0), ("earlier", "old", 1)):
        about = {"network": NETWORK, "image_size": SIZE, "mirror": True}
        save_classifier(network(seed), tmp_path / run, about)
        (tmp_path / section / "outside").mkdir(parents=True)
        for name, (paths, kinds, people) in files.items():
            images = [p[:, ::-1] if name == "bmiocd" else p for p in photos]
            table = pd.DataFrame(
                ask_model(images, tmp_path / run, "cpu"), columns=PROBABILITY_COLUMNS
            )
            table = table.assign(collection=name, file=paths, kind=kinds, twin="", group_id=people)
            table.to_csv(tmp_path / section / "outside" / f"{name}.csv", index=False)
        sections[section] = {
            "picked": run,
            "predictions": (tmp_path / section).as_posix(),
            "cancer_limit": LIMIT,
        }

    names = [f"O/Images/o{i}.jpg" for i in range(6)]
    (tmp_path / "small").mkdir()
    for name, photo in zip(names, photos, strict=True):
        (tmp_path / "small" / Path(name).name).write_bytes(png(photo))
    corner = {"outlines": [[[0, 0], [0.2, 0], [0.2, 0.2]]]}
    (tmp_path / "outlines.json").write_text(json.dumps(dict.fromkeys(names, corner)), "utf-8")
    kinds = ["Leukoplakia"] * 4 + ["Lichen planus"] * 2
    splits = pd.DataFrame({"file": names, "kind": kinds, "group_id": PEOPLE})
    splits.to_csv(tmp_path / "splits.csv", index=False)

    oraltrid = {
        "new_to_both": ["Leukoplakia"],
        "list": (tmp_path / "splits.csv").as_posix(),
        "photos": (tmp_path / "small").as_posix(),
        "outlines": (tmp_path / "outlines.json").as_posix(),
    }
    config = {
        "seed": 42,
        "app": {**sections["app"], "heatmap": "patch_map"},
        "earlier": sections["earlier"],
        "outside": {name: {"checksum": checksum} for name, checksum in checksums.items()},
        "heatmap": {**OPTIONS, "oraltrid": oraltrid},
    }
    (tmp_path / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
    return ["--config", str(tmp_path / "config.yaml")]


def test_all_parts_from_the_photos_to_the_tables(setup, photos, sores, tmp_path, capsys):
    out = tmp_path / "answers"
    command = [*setup, "--out", str(out), "--model", str(tmp_path / "new")]
    command += ["--earlier", str(tmp_path / "old")]
    command += [
        "--autooral",
        str(tmp_path / "autooral.zip"),
        "--bmiocd",
        str(tmp_path / "bmiocd.zip"),
    ]
    rows = {
        "fifths": 10 * 3,  # people of both collections, ways
        "shuffled": 10 * 2 * 2,  # ways, compared with
        "places": None,
        "points": 6 * 2 * 2,  # ways, models
        "autooral": 6 * 2 * 2,  # models, with and without the sore
        "oraltrid": 6 * 2 + 4 * 2,  # the app's model has learned from the last two photos
        "bmiocd": 5,  # photos of mouths with cancer
    }
    for part, number in rows.items():
        assert heatmap_answers.main([part, *command]) == 0
        table = pd.read_csv(out / f"{part}.csv")
        assert number is None or len(table) == number
        assert not table.isna().any(axis=None)
    pairs = pd.read_csv(out / "places.csv")
    assert (pairs.groupby("run").size() == len(pairs) / 2).all()
    assert set(pairs["run"]) == {"new", "old"} and pairs["a"].str.startswith("A/Val/data_val").all()
    for part in ("autooral", "oraltrid"):
        said = pd.read_csv(out / f"{part}.csv").set_index(["run", "file", "sore"])
        there, left_out = (
            said[list(PROBABILITY_COLUMNS)].xs(sore, level="sore") for sore in ("there", "left out")
        )
        assert ((there - left_out).abs().sum(axis=1) > 0).all()
    said = pd.read_csv(out / "autooral.csv")
    for run, seed in (("new", 0), ("old", 1)):
        for sore, hidden in (("there", None), ("left out", sores)):
            rows = said[(said["run"] == run) & (said["sore"] == sore)]
            expected = ask(network(seed), photos, hidden)
            np.testing.assert_allclose(rows[list(PROBABILITY_COLUMNS)], expected, atol=1e-3)

    capsys.readouterr()
    assert heatmap_rules.main([*setup, "--predictions", str(out)]) == 0
    said = capsys.readouterr().out
    assert said.count("|---|") == 8  # one table per question, and three that show more of an answer
    assert said.count("By the rules") == 2 and "nan" not in said


def test_other_answers_than_before_are_an_error(setup, tmp_path):
    command = [
        "points",
        *setup,
        "--out",
        str(tmp_path),
        "--autooral",
        str(tmp_path / "autooral.zip"),
    ]
    with pytest.raises(RuntimeError, match="not those of Phase 5"):
        heatmap_answers.main(
            [*command, "--model", str(tmp_path / "old"), "--earlier", str(tmp_path / "old")]
        )
