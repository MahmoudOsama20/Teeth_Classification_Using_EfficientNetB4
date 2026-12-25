"""Checks how the three rules for the heatmaps are applied, with made-up answers."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from oralcls.config import load_config
from oralcls.constants import CODE_TO_INDEX
from oralcls.heatmap_rules import (
    FAST,
    SECOND,
    TITLES,
    cancer_mouths,
    change_table,
    draw,
    effect,
    fifth_table,
    heatmap_table,
    hidden_sore_table,
    main,
    mouth_table,
    passes,
    pick_way,
    point_table,
    point_table_by_answer,
    range_of,
    similar,
    sore_counts,
    sore_rule,
    sore_table,
)
from oralcls.metrics import PROBABILITY_COLUMNS, draw_people

ROOT = Path(__file__).resolve().parents[1]
RUNS = {"earlier": "old", "app": "new"}


def draws(value: float, spread: float = 0.0) -> pd.Series:
    """A score, and draws that go from `spread` below it to `spread` above it."""
    return pd.Series([value, *np.linspace(value - spread, value + spread, 101)])


def cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip("|").split("|")]


# --- the first two rules ----------------------------------------------------------------------


def test_a_map_upside_down_still_agrees():
    tests = pd.DataFrame(
        {
            "photo": ["a", "a", "b", "b", "a", "b"],
            "way": "patch_map",
            "compared": ["shuffled 0", "shuffled 1"] * 2 + [SECOND] * 2,
            "agreement": [0.8, -0.8, 0.1, 0.3, -0.5, 0.1],
        }
    )
    other_way = tests.assign(way="grad_cam", agreement=0.0)
    found = similar(pd.concat([tests, other_way]), "patch_map", n_draws=20)
    assert found["shuffled"].iloc[0] == pytest.approx((0.8 + 0.2) / 2)
    assert found[SECOND].iloc[0] == pytest.approx(-0.2)  # here the sign means something


def test_the_effect_is_measured_against_the_maps_of_other_people():
    tests = pd.DataFrame(
        {
            "photo": ["b", "a", "a"],
            "way": ["patch_map", "patch_map", "hiding"],
            "sure": 0.9,
            "own": [0.5, 0.4, 0.0],
            "others": [0.7, 0.8, 0.8],
            "random": 0.8,
        }
    )
    found = effect(tests, "patch_map", n_draws=200)
    assert found.iloc[0] == pytest.approx(0.3)
    assert set(found.iloc[1:].round(6)) == {0.2, 0.3, 0.4}  # only b, both, only a


@pytest.mark.parametrize(
    ("agreement", "gain", "expected"),
    [
        (draws(0.49, 0.3), draws(0.1, 0.09), (True, True)),
        (draws(0.50, 0.3), draws(0.1, 0.09), (False, True)),
        (draws(0.10, 0.0), draws(0.1, 0.12), (True, False)),
        (draws(0.10, 0.0), draws(-0.1, 0.05), (True, False)),
    ],
)
def test_the_first_two_rules(agreement, gain, expected):
    assert passes(agreement, gain) == expected


def test_only_a_way_that_passes_is_used():
    effects = {"patch_map": draws(0.1), "grad_cam": draws(0.9)}
    assert pick_way({"patch_map": False, "grad_cam": False}, effects) is None
    assert pick_way({"patch_map": True, "grad_cam": False}, effects) == "patch_map"
    assert pick_way({"patch_map": False, "grad_cam": True}, effects) == "grad_cam"


@pytest.mark.parametrize(
    ("patch_map", "grad_cam", "winner"),
    [
        (draws(0.1, 0.05), draws(0.12, 0.05), "grad_cam"),  # ahead in every draw
        (draws(0.1, 0.05), draws(0.12, -0.05), "patch_map"),  # ahead, but not clearly
        (draws(0.2, 0.05), draws(0.1, 0.05), "patch_map"),
        (draws(0.1, 0.05), draws(0.1, 0.05), "patch_map"),
    ],
)
def test_the_patch_map_wins_without_a_clear_difference(patch_map, grad_cam, winner):
    good = dict.fromkeys(FAST, True)
    assert pick_way(good, {"patch_map": patch_map, "grad_cam": grad_cam}) == winner


# --- the third rule ---------------------------------------------------------------------------


def pair(a: str, b: str, a_with: float, b_with: float, a_free: float, b_free: float) -> dict:
    return {"a": a, "b": b, "a_with": a_with, "b_with": b_with, "a_free": a_free, "b_free": b_free}


PEOPLE = pd.Series({"p1": "ann", "p2": "ann", "p3": "bob", "p4": "cem", "p5": "dee"})


def test_neither_the_photo_nor_the_place_alone_is_a_sign_of_the_sore():
    photo, place = {"p1": 0.25, "p3": 0.0}, {"p1": 0.125, "p3": 0.5}
    same = pair(
        *("p1", "p3"),
        *(photo["p1"] + place["p1"], photo["p3"] + place["p3"]),
        *(photo["p1"] + place["p3"], photo["p3"] + place["p1"]),
    )
    assert sore_counts(pd.DataFrame([same]), PEOPLE, 10).iloc[0] == 0.5
    more = {**same, "a_with": same["a_with"] + 0.01}
    less = {**same, "a_with": same["a_with"] - 0.01}
    assert sore_counts(pd.DataFrame([more]), PEOPLE, 10).iloc[0] == 1
    assert sore_counts(pd.DataFrame([less]), PEOPLE, 10).iloc[0] == 0


def test_a_pair_counts_as_often_as_both_of_its_people_are_drawn():
    pairs = pd.DataFrame(
        [
            pair("p3", "p5", 0.1, 0.1, 0.3, 0.3),
            pair("p1", "p3", 0.3, 0.3, 0.1, 0.1),
            pair("p2", "p4", 0.3, 0.3, 0.1, 0.1),
        ]
    )
    found = sore_counts(pairs, PEOPLE, n_draws=50)
    assert found.iloc[0] == pytest.approx(2 / 3)
    ann, _, bob, cem, dee = draw_people(PEOPLE.to_numpy(), 50, seed=42).T
    yes = ann * bob + ann * cem
    with np.errstate(invalid="ignore"):  # a draw can miss every pair
        np.testing.assert_allclose(found, yes / (yes + bob * dee))


@pytest.mark.parametrize(
    ("new", "earlier", "holds"),
    [
        (draws(0.6, 0.05), draws(0.6, 0.05), True),
        (draws(0.6, 0.12), draws(0.6, 0.12), False),  # not clearly more often than by chance
        (draws(0.6, 0.05), draws(0.7, 0.05), False),  # clearly less often than before
        (draws(0.6, 0.05), draws(0.62, -0.05), True),  # less often, but not clearly
        (draws(0.4, 0.05), draws(0.3, 0.05), False),
    ],
)
def test_the_third_rule(new, earlier, holds):
    assert sore_rule(new, earlier) is holds


# --- the tables -------------------------------------------------------------------------------


def chances(**named: float) -> dict[str, float]:
    """The seven class probabilities. The classes that are not named share the rest."""
    rest = (1 - sum(named.values())) / (len(PROBABILITY_COLUMNS) - len(named))
    return {column: named.get(column[2:], rest) for column in PROBABILITY_COLUMNS}


@pytest.fixture
def fifths() -> pd.DataFrame:
    """Only the patch map finds the parts that matter, apart from the slow yardstick."""
    photos = [f"p{i}" for i in range(8)]
    return pd.concat(
        pd.DataFrame(
            {"photo": photos, "way": way, "sure": 0.9, "own": own, "others": 0.8, "random": 0.85}
        )
        for way, own in (("patch_map", 0.6), ("grad_cam", 0.8), ("hiding", 0.3))
    )


def test_the_table_of_the_heatmaps_names_the_one_that_the_app_uses(fifths):
    shuffled = pd.concat(
        pd.DataFrame({"photo": ["p0", "p1"], "way": way, "compared": name, "agreement": 0.1})
        for way in FAST
        for name in ("shuffled 0", SECOND)
    )
    table, way = heatmap_table(fifths, shuffled, n_draws=50)
    assert way == "patch_map"
    assert [cells(line)[0] for line in table[2:]] == list(TITLES.values())
    assert cells(table[2])[1:] == [
        *("0.10 (0.10 to 0.10)", "yes", "+20.0 points (+20.0 to +20.0)", "yes"),
    ]
    assert cells(table[3])[4] == "**no**"
    assert cells(fifth_table(fifths, n_draws=50)[4])[1:] == [
        *("90% (90 to 90)", "30% (30 to 30)", "80% (80 to 80)", "85% (85 to 85)"),
    ]


def test_the_chart_can_be_drawn(fifths, tmp_path):
    pytest.importorskip("matplotlib")
    chart = draw(fifths, tmp_path / "charts" / "fifths.png")
    assert chart.read_bytes().startswith(b"\x89PNG")


def test_the_table_of_the_sores_compares_both_models():
    new = pair("p1", "p3", 0.3, 0.1, 0.1, 0.1), pair("p4", "p5", 0.3, 0.2, 0.1, 0.1)
    old = pair("p1", "p3", 0.1, 0.1, 0.1, 0.3), pair("p4", "p5", 0.3, 0.2, 0.1, 0.1)
    pairs = pd.DataFrame([{**p, "run": "new"} for p in new] + [{**p, "run": "old"} for p in old])
    table, holds = sore_table(pairs, PEOPLE, RUNS, n_draws=200)
    assert cells(table[2])[1].startswith("50%") and cells(table[2])[2] == "100% (100 to 100)"
    assert holds and cells(table[2])[4] == "yes"
    changes = change_table(pairs, PEOPLE, RUNS)
    assert cells(changes[2])[0] == "Earlier model" and cells(changes[2])[1].startswith("18%")
    assert cells(changes[3])[1].startswith("22%") and cells(changes[3])[2].startswith("10%")


def test_the_table_of_the_hottest_pieces():
    points = pd.DataFrame(
        [
            {"run": run, "way": way, "photo": photo, "own": own, "others": 0.2}
            for run in RUNS.values()
            for way in FAST
            for photo, own in (("p1", 1), ("p3", int(run == "new")))
        ]
    )
    table = point_table(points, PEOPLE, RUNS)
    assert [cells(line)[1].split(" (")[0] for line in table[2:]] == ["50%", "50%", "100%", "100%"]
    assert cells(table[2])[2] == "20% (20 to 20)"


def test_the_hottest_pieces_are_also_shown_by_answer():
    said = [chances(OC=0.3, MC=0.2), chances(OC=0.3, OLP=0.4), chances(CaS=0.9), chances(Gum=0.9)]
    saved = pd.DataFrame(said).assign(path=["p1", "p3", "p4", "p5"], group_id=["a", "b", "c", "d"])
    points = pd.DataFrame({"photo": ["p5", "p4", "p3", "p1"], "own": [0, 0, 1, 1], "others": 0.2})
    table = [cells(line) for line in point_table_by_answer(points, saved, limit=0.4)[2:]]
    assert table == [
        ["Cancer (alarm)", "1", "100% (100 to 100)", "20% (20 to 20)"],
        ["Canker sores", "1", "0% (0 to 0)", "20% (20 to 20)"],
        ["Lichen planus", "1", "100% (100 to 100)", "20% (20 to 20)"],
        ["Something else", "1", "0% (0 to 0)", "20% (20 to 20)"],
    ]


def test_the_table_of_the_hidden_sores():
    rows = [
        {"file": "p1", "sore": "there", **chances(OLP=0.6)},
        {"file": "p1", "sore": "left out", **chances(OLP=0.6)},
        {"file": "p3", "sore": "left out", **chances(OLP=0.5)},
        {"file": "p3", "sore": "there", **chances(OC=0.5)},
    ]
    answers = pd.DataFrame(rows).assign(kind="Leukoplakia", run="new")
    answers = pd.concat([answers, answers.assign(run="old")])
    limits = {"earlier": 0.7, "app": 0.4}
    table = hidden_sore_table(answers, PEOPLE, RUNS, limits)
    shown = [[cell.split(" (")[0] for cell in cells(line)] for line in table[2:]]
    assert shown == [
        ["Leukoplakia", "Earlier", "50%", "100%", "50%", "0%", "0%"],
        ["Leukoplakia", "New", "50%", "100%", "50%", "50%", "0%"],
    ]


def test_the_mouths_that_lost_their_alarm_are_listed_one_by_one():
    said = {  # group: kind, earlier model, new model
        "m1": ("Cancer", chances(OC=0.8), chances(OC=0.7)),
        "m2": ("Cancer", chances(OC=0.8), chances(OLP=0.7)),
        "m3": ("Cancer", chances(CaS=0.5, MC=0.25, OC=0.2), chances(CaS=0.8)),  # below 0.5
        "m4": ("No cancer", chances(OC=0.8), chances(OC=0.8)),
    }
    config = {"earlier": {"cancer_limit": 0.5}, "app": {"cancer_limit": 0.4}}
    earlier, new = (
        pd.DataFrame(
            [
                {"path": f"{group}-{copy}", "group_id": group, "kind": answer[0], **answer[model]}
                for group, answer in said.items()
                for copy in range(2)
            ]
        )
        for model in (1, 2)
    )
    mouths = cancer_mouths(earlier, new, config).set_index("group_id")
    assert mouths.index.tolist() == ["m1", "m2", "m3"]
    assert mouths["alarm_earlier"].tolist() == [True, True, False]
    assert mouths["alarm_app"].tolist() == [True, False, False]
    expected = [CODE_TO_INDEX["OC"], CODE_TO_INDEX["OLP"], CODE_TO_INDEX["CaS"]]
    assert mouths["first_answer"].tolist() == expected

    same = pd.DataFrame(
        {
            "group_id": ["m1", "m1", "m2", "m2", "m3"],
            "same_place": [0.2, 0.4, 0.6, 0.8, 0.1],
            "sure": 0.7,
            "without": [0.5, 0.5, 0.3, 0.1, 0.7],
            "without_others": 0.6,
        }
    )
    table = [cells(line) for line in mouth_table(same, mouths.reset_index())[2:]]
    assert table == [
        ["Both raise the alarm", "1", "cancer", "30%", "70%", "50%", "60%"],
        ["Only the earlier model does", "1", "oral lichen planus", "70%", "70%", "20%", "60%"],
        ["None does", "1", "canker sores", "10%", "70%", "70%", "60%"],
        ["Lost mouth 1", "1", "oral lichen planus", "70%", "70%", "20%", "60%"],
    ]


def test_the_range_goes_with_the_score():
    row = range_of(draws(0.5, 0.2))
    assert row["value"] == 0.5 and row["low"] == pytest.approx(0.31) and row["high"] == 0.69


# --- the report -------------------------------------------------------------------------------


def without_ranges(text: str) -> str:
    return re.sub(r" \([-+]?[\d.]+ to [-+]?[\d.]+\)", "", text)


def test_the_report_matches_the_answers(monkeypatch, capsys):
    monkeypatch.chdir(ROOT)
    main([])
    lines = [without_ranges(line) for line in capsys.readouterr().out.splitlines()]
    written = without_ranges(Path("reports/heatmaps.md").read_text(encoding="utf-8"))
    tables = [line for line in lines if line.startswith("|")]
    rules = [line for line in lines if line.startswith("By the rules")]
    assert len(tables) > 40 and len(rules) == 2
    assert not [line for line in tables + rules if line not in written]

    # The app uses the heatmap that the rules name.
    way = load_config("configs/app.yaml")["app"]["heatmap"]
    assert rules[0] == f"By the rules, the app uses: {TITLES[way] if way else 'no heatmap'}."
