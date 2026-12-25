"""Checks how the limits of the checks are set and how they learn. The last test learns from a few
made-up photos with a small network with random weights, so that nothing is downloaded."""

import json

import numpy as np
import pandas as pd
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("sklearn")

from oralcls import safety_training  # noqa: E402
from oralcls.constants import CLASS_NAMES  # noqa: E402
from oralcls.data.changes import compress  # noqa: E402
from oralcls.metrics import PROBABILITY_COLUMNS  # noqa: E402
from oralcls.safety import Knowledge, like_a_sore  # noqa: E402
from oralcls.safety_training import (  # noqa: E402
    FOLDS,
    halfway,
    highest_limit,
    learn_sores,
    make_twins,
    mouth_scores,
    sample,
    set_limits,
    sure_enough,
)

# --- the limits -------------------------------------------------------------------------------


def test_enough_photos_of_every_group_reach_the_limit():
    first, second = np.arange(1, 101) / 100, np.arange(11, 21) / 10
    limit = highest_limit([first, second], 0.9, 0.01)
    assert limit == 0.1  # 91 of 100 reach it, with 0.11 it would be 90 of 100 as well
    assert (first >= limit).mean() >= 0.9
    assert highest_limit([second], 0.9, 0.01) == 1.1
    assert highest_limit([np.array([-0.555])], 0.9, 0.01) == -0.56


def test_the_limit_for_sharpness_is_halfway_between_both_groups():
    assert halfway(np.linspace(0, 1, 101), np.linspace(3, 5, 201)) == pytest.approx(2.0, abs=0.01)
    outlier = np.r_[np.linspace(0, 1, 1000), 50]
    assert halfway(outlier, np.full(100, 3.0)) == pytest.approx(2.0, abs=0.02)


def run_of(right: list[bool], sure: list[float]) -> pd.DataFrame:
    """Answers of a model for photos with canker sores."""
    rows = []
    for is_right, chance in zip(right, sure, strict=True):
        rest = (1 - chance) / (len(CLASS_NAMES) - 1)
        says = "CaS" if is_right else "OT"
        rows.append({f"p_{name}": chance if name == says else rest for name in CLASS_NAMES})
    return pd.DataFrame(rows)[list(PROBABILITY_COLUMNS)].assign(label="CaS")


def test_the_model_is_sure_enough_if_most_of_these_answers_are_right():
    run = run_of([False, False, True, False, True, True, True], [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    assert sure_enough(run, 0.75) == 0.301  # 4 of the 5 answers above 0.3 are right
    assert sure_enough(run, 1.0) == 0.501
    with pytest.raises(ValueError, match="never sure enough"):
        sure_enough(run_of([False], [0.9]), 0.8)


def test_the_limits_come_from_our_own_photos():
    many = 200
    own = pd.DataFrame(
        {
            "collection": "own",
            "kind": np.repeat(["CaS", "CoS"], many // 2),
            "mouth": np.linspace(0.5, 1, many),
            "sharpness": 4.0,
            "sharpness_blurred": 1.0,
            "sore": np.r_[np.linspace(1, 2, many // 2), np.linspace(3, 4, many // 2)],
        }
    )
    others = own.assign(collection="code", mouth=0.0, sore=-5.0)
    things = own.assign(collection="caltech", mouth=0.0, sharpness=0.0, sharpness_blurred=0.0)
    run = run_of([True, False, True], [0.9, 0.3, 0.8])
    share = {"mouth": 0.99, "sore": 0.9, "sure": 0.8}
    limits = set_limits(pd.concat([own, others, things]), run, share)
    assert limits == {"mouth": 0.502, "sharpness": 2.5, "sore": 1.09, "sure": 0.301}


# --- learning ---------------------------------------------------------------------------------


def test_every_photo_gives_as_many_pieces_with_and_without_a_sore():
    pieces = np.arange(4 * 10 * 2, dtype=np.float16).reshape(4, 10, 2)
    sores = np.zeros((4, 10), bool)
    sores[0, :7], sores[1, 3] = True, True  # 7 and 1 pieces, and none in the others
    numbers, is_sore, photo = sample(pieces, sores, 3, np.random.default_rng(0))
    counts = pd.crosstab(photo, is_sore)
    assert counts[True].tolist() == [3, 1, 0, 0]
    assert counts[False].tolist() == [3, 3, 3, 3]
    place = (numbers[:, 0] / 2).astype(int) - 10 * photo
    np.testing.assert_array_equal(sores[photo, place], is_sore)
    assert len(set(numbers[:, 0])) == len(numbers)  # no piece twice


def test_the_weights_find_the_pieces_with_a_sore():
    rng = np.random.default_rng(0)
    pieces = rng.normal(5, [1, 10, 0.1], size=(4000, 3)).astype(np.float32)
    sores = pieces[:, 0] + rng.normal(0, 0.1, 4000) > 5.5
    row = learn_sores(pieces, sores, C=1.0)
    assert row.shape == (4,)
    scores = like_a_sore(pieces[None], row)[0]
    assert ((scores > 0) == sores).mean() > 0.95
    assert abs(row[1]) < 0.05 * abs(row[0])


def test_a_mouth_is_never_compared_with_the_same_person():
    rng = np.random.default_rng(0)
    tables, photos = {}, {}
    for name in ("own", "oraltrid", "code", "caltech", "isic"):
        numbers = np.repeat(rng.normal(size=(10, 32)), 2, axis=0)  # two photos of every person
        photos[name] = np.tile(numbers / np.linalg.norm(numbers, axis=1, keepdims=True), 2)
        people = np.repeat(np.arange(10), 2)
        tables[name] = pd.DataFrame({"fold": people % FOLDS, "use": "learn"})
    tables["code"].loc[18:, "use"] = "try"
    photos["own"][0] = photos["code"][18]  # a photo that nothing knows, because it is a `try`
    photos["own"][2] = photos["code"][4]  # another fold, so it is known
    before = {name: some.copy() for name, some in tables.items()}
    mouth_scores(photos, tables, against=0.0)
    np.testing.assert_allclose(tables["own"].loc[2, ["mouth", "mouth_elsewhere"]].tolist(), 1)
    alike = {n: np.flatnonzero(tables[n]["mouth"] > 0.99).tolist() for n in safety_training.MOUTHS}
    # Every person has two equal photos, but nobody is found because of that. The two people in
    # `code` find their photos in `own`.
    assert alike == {"own": [2], "oraltrid": [], "code": [4, 5, 18, 19]}

    photos["isic"][4] = photos["code"][4]  # now it looks like a photo without a mouth as well
    after = {name: some.copy() for name, some in before.items()}
    mouth_scores(photos, after, against=0.25)
    lost = tables["own"]["mouth"] - after["own"]["mouth"]
    assert lost.idxmax() == 2 and lost[2] == pytest.approx(0.25)
    # Without all photos of `isic`, only the things of `caltech` count against its photos.
    near = (photos["isic"] @ photos["caltech"].T).max(axis=1) / 2
    plain = tables["isic"]["mouth_elsewhere"] - 0.25 * near
    plain[4] = 1 - 0.25 * near[4]
    np.testing.assert_allclose(after["isic"]["mouth_elsewhere"], plain, atol=1e-6)


def test_a_sore_comes_from_a_photo_of_the_same_fold():
    rng = np.random.default_rng(0)
    healthy = [150 + rng.integers(0, 9, (256, 256, 3), np.uint8)]
    photos = [rng.integers(0, 256, (256, 256, 3), np.uint8) for _ in range(3)]
    empty = np.zeros((256, 256), np.uint8)
    sores = [cv2.circle(empty.copy(), (128, 128), size, 1, -1) > 0 for size in (20, 30, 40)]
    ones = np.array([1])
    images, places, folds = make_twins(healthy, ones, photos, np.array([0, 1, 0]), sores, 2, 0)
    assert len(images) == len(places) == len(folds) >= 2
    assert set(folds) == {1}
    size = sores[1].sum()
    assert all(place.sum() in (0, size) for place in places)
    assert any(place.sum() == size for place in places)


# --- everything together ----------------------------------------------------------------------


def test_the_command_learns_the_checks_and_scores_every_photo(tmp_path, monkeypatch, capsys):
    torch = pytest.importorskip("torch")
    timm = pytest.importorskip("timm")
    pytest.importorskip("albumentations")
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    network = "deit_tiny_patch16_224.fb_in1k"
    body = timm.create_model(network, pretrained=False, num_classes=0, img_size=64).eval()
    monkeypatch.setattr("oralcls.models.pretrained.load_body", lambda *about: body)

    def save(name: str, colour: int) -> None:
        image = np.clip(rng.normal(colour, 25, (256, 256, 3)), 0, 255).astype(np.uint8)
        file = tmp_path / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(cv2.imencode(file.suffix, image)[1].tobytes())

    folds = {f"fold_r{r}": [i % FOLDS for i in range(20)] for r in range(5)}
    own = pd.DataFrame({"path": [f"a_{i}.jpg" for i in range(20)], "label": ["CaS", "OT"] * 10})
    own = own.assign(group_id=own["path"], use_for_scoring=True, **folds)
    extra = pd.DataFrame({"file": [f"X/OBU-{i}.jpg" for i in range(20)], "kind": "Benign ulcers"})
    extra = extra.assign(group_id=extra["file"], **folds)
    others = pd.DataFrame(
        [(f"code_{i}", "code", "Healthy", "learn") for i in range(20)]
        + [("code_20", "code", "OPMD", "try")]
        + [(f"caltech_{i}", "caltech", "Thing", "learn") for i in range(10)]
        + [(f"isic_{i}", "isic", "Skin", "learn") for i in range(10)]
        + [("smart_om_0", "smart_om", "Healthy", "test")],  # there is no file, nobody may open it
        columns=["photo", "collection", "kind", "use"],
    )
    healthy = others["photo"].isin([f"code_{i}" for i in range(20)])
    pairs = [f"code_{i // 2}" for i in range(len(others))]  # two photos of every healthy person
    others["person"] = others["photo"].where(~healthy, pairs)
    for name in own["path"]:
        save(f"own/{name}", 120)
    for name in extra["file"]:
        save(f"small/{name[2:]}", 90)
    for name in others["photo"][:-1]:
        save(f"photos/{name}.png", 200 if name.startswith("caltech") else 140)
    square = [[0.3, 0.3], [0.6, 0.3], [0.6, 0.6], [0.3, 0.6]]
    outlines = {name: {"outlines": [square]} for name in extra["file"]}
    (tmp_path / "outlines.json").write_text(json.dumps(outlines), encoding="utf-8")
    for name, table in (("own", own), ("extra", extra), ("others", others)):
        table.to_csv(tmp_path / f"{name}.csv", index=False)
    run = pd.concat([run_of([True] * 20, [0.8] * 20)] * 5, ignore_index=True)
    monkeypatch.setattr("oralcls.report.load_picked", lambda *about: run)
    config = {
        "seed": 42,
        "app": {},
        "data": {"root": "nowhere", "splits_csv": str(tmp_path / "own.csv")},
        "safety": {
            "network": network,
            "image_size": 64,
            "blocks": [7, 11],
            "hottest": 2,
            "against": 0.25,
            "twins": 1,
            "pieces_per_photo": 4,
            "C": 0.01,
            "share": {"mouth": 0.99, "sore": 0.9, "sure": 0.8},
            "oraltrid": {
                "list": str(tmp_path / "extra.csv"),
                "photos": str(tmp_path / "small"),
                "outlines": str(tmp_path / "outlines.json"),
            },
            "photos": str(tmp_path / "others.csv"),
            "folder": str(tmp_path / "photos"),
        },
    }
    monkeypatch.setattr(safety_training, "load_config", lambda path: config)
    files = ["--out", str(tmp_path / "checks.npz"), "--scores", str(tmp_path / "learned.csv")]
    taught, scored, compressed = [], [], []

    def learn(pieces: np.ndarray, *rest) -> np.ndarray:
        taught.append((len(pieces), learn_sores(pieces, *rest)))
        return taught[-1][1]

    def score(pieces: np.ndarray, row: np.ndarray) -> np.ndarray:
        scored.append((len(pieces), row))
        return like_a_sore(pieces, row)

    def squeeze(image: np.ndarray, quality: int) -> np.ndarray:
        compressed.append(quality)
        return compress(image, quality)

    monkeypatch.setattr(safety_training, "learn_sores", learn)
    monkeypatch.setattr(safety_training, "like_a_sore", score)
    monkeypatch.setattr("oralcls.data.changes.compress", squeeze)
    assert safety_training.main(["--data-root", str(tmp_path / "own"), *files]) == 0

    # One row of weights comes from all folds, the others from all but one fold.
    (everything, row), *without = taught
    assert len(without) == FOLDS and sum(everything - some for some, _ in without) == everything
    assert max(some for some, _ in without) < everything
    # Our own photos taught nothing, so the first one scores them. The others are scored without
    # their fold.
    assert len(scored) == 3 * FOLDS
    for number, (_, used) in enumerate(scored):
        np.testing.assert_array_equal(used, row if number < FOLDS else without[number % FOLDS][1])
    # Healthy mouths and twins get the traces of a JPEG file, 20 + 40 at most.
    assert set(compressed) == {75} and 50 <= len(compressed) <= 60

    learned = pd.read_csv(tmp_path / "learned.csv")
    assert set(learned["use"][learned["collection"] == "own"]) == {"mouth"}
    folds_of = learned.set_index("photo")["fold"]
    assert all(folds_of[f"code_{i}"] == folds_of[f"code_{i + 1}"] for i in range(0, 20, 2))
    assert folds_of[[f"code_{i}" for i in range(20)]].nunique() > 1
    assert learned["collection"].value_counts().to_dict() == {
        "code": 21,
        "own": 20,
        "oraltrid": 20,
        "caltech": 10,
        "isic": 10,
    }
    assert not learned[learned["collection"].isin(safety_training.MOUTHS)].isna().any(axis=None)
    known = Knowledge.load(tmp_path / "checks.npz")
    assert known.mouths.shape == (60, 384)  # the photo `code_20` is only there to try
    assert known.others.shape == (20, 384)
    assert known.sore.shape == (385,)
    assert "sure: 0" in capsys.readouterr().out
