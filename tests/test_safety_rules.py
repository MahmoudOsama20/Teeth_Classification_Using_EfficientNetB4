"""Checks how the five rules for the checks of the app are applied, with made-up answers."""

import re
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("cv2")
pytest.importorskip("sklearn")

from oralcls import safety_rules  # noqa: E402
from oralcls.config import load_config  # noqa: E402
from oralcls.constants import CLASS_NAMES  # noqa: E402
from oralcls.metrics import PROBABILITY_COLUMNS  # noqa: E402
from oralcls.safety import CHECKS  # noqa: E402
from oralcls.safety_rules import (  # noqa: E402
    add_outcomes,
    chart_parts,
    check_rules,
    draw,
    ends,
    keep_checks,
    load_tests,
    lost_by,
    lost_table,
    none_lost,
    outcome_table,
    own_answers,
    own_table,
    per_person,
    rule_table,
    sick_above_healthy,
    sore_table,
    with_cancer,
)

ROOT = Path(__file__).resolve().parents[1]
LIMITS = {"mouth": 0.7, "sharpness": 2.0, "sore": 1.0, "sure": 0.6}
ALARM = 0.4
GOOD = {"mouth": 0.9, "sharpness": 5.0, "sharpness_blurred": 0.5, "sore": 3.0}


def photo(person: str, kind: str = "Healthy", says: str = "CaS", sure: float = 0.9, **scores):
    """One photo that passes all checks, unless `scores` says something else."""
    rest = (1 - sure) / (len(CLASS_NAMES) - 1)
    chances = {f"p_{name}": sure if name == says else rest for name in CLASS_NAMES}
    return {"photo": person, "kind": kind, "group_id": person, **GOOD, **scores, **chances}


def table(*photos: dict) -> pd.DataFrame:
    return pd.DataFrame(photos)


def good_tests() -> dict[str, pd.DataFrame]:
    """Answers with which every rule holds."""
    healthy = [photo(f"h{i}", sore=0.0) for i in range(30)]
    sick = [photo(f"o{i}", "OPMD", "OLP") for i in range(10)]
    cancer = [photo(f"c{i}", "Cancer", "OC") for i in range(5)]
    ulcers = [photo(f"u{i}", "Mild canker sores", on_sore=1, covered=0.1) for i in range(20)]
    tests = {
        "smart_om": table(*healthy, *sick, *cancer),
        "autooral": table(*ulcers, photo("u99", "Cancer", "MC", on_sore=1, covered=0.1)),
        "bmiocd": table(photo("b1", "Cancer", "MC"), photo("b2", "No cancer")),
        "caltech": table(*(photo(f"t{i}", "Thing", mouth=0.2) for i in range(20))),
        "isic": table(*(photo(f"s{i}", "Skin", mouth=0.4) for i in range(20))),
    }
    return {name: tests[name].assign(twin="") for name in tests}


def holds(tests: dict[str, pd.DataFrame]) -> list[tuple[int, bool]]:
    return [(rule, ok) for rule, *_, ok in check_rules(tests, LIMITS, ALARM, n_draws=200)]


# --- people -----------------------------------------------------------------------------------


def test_the_photos_of_a_person_share_one_vote():
    shares = per_person([True, False, False, True], ["a", "a", "a", "b"])
    assert shares.to_dict() == {"a": pytest.approx(1 / 3), "b": 1.0}


def test_the_app_without_checks_is_the_app_before():
    photos = table(
        photo("alarm", says="MC"),
        photo("planus", says="OLP", sure=0.5),
        photo("no sore", says="OLP", sore=0.0),
        photo("alarm without a sore", says="OC", sore=0.0),
        photo("unsure", says="CaS", sure=0.5),
        photo("named", says="CaS"),
        photo("blurry alarm", says="MC", sharpness=1.0),
    )
    found = add_outcomes(photos, LIMITS, ALARM).set_index("group_id")
    assert found["outcome"].to_dict() == {
        "alarm": "cancer",
        "planus": "not sure",
        "no sore": "no sore",
        "alarm without a sore": "cancer",
        "unsure": "not sure",
        "named": "answer",
        "blurry alarm": "blurry",
    }
    before, now = (set(found.index[found[column]]) for column in ("sent_before", "sent"))
    assert before == {"alarm", "planus", "no sore", "alarm without a sore", "blurry alarm"}
    assert now == {"alarm", "planus", "alarm without a sore", "unsure"}


# --- the rules --------------------------------------------------------------------------------


def test_all_rules_hold_for_good_checks():
    tests = good_tests()
    assert holds(tests) == [(rule, True) for rule in (1, 2, 3, 3, 4, 4, 4, 5, 5)]
    rows = check_rules(tests, LIMITS, ALARM, n_draws=200)
    assert keep_checks(rows, tests, LIMITS, ALARM) == list(CHECKS)


def change(tests: dict, name: str, column: str, value: float, count: int, kind: str = "") -> dict:
    """Give the first photos of a collection, or of one kind in it, another score."""
    some = tests[name].copy()
    rows = some.index[some["kind"] == kind] if kind else some.index
    some.loc[rows[:count], column] = value
    return {**tests, name: some}


@pytest.mark.parametrize(
    ("name", "column", "value", "kind", "enough", "too_many", "broken"),
    [
        ("smart_om", "sore", 3.0, "Healthy", 7, 12, 1),  # 77% are clearly more than half, 60% not
        ("autooral", "sore", 0.0, "", 2, 3, 2),  # of 21
        ("caltech", "mouth", 0.7, "", 1, 2, 4),  # a photo at the limit counts as a mouth
        ("isic", "mouth", 0.9, "", 2, 3, 5),
        ("smart_om", "mouth", 0.1, "Healthy", 1, 2, 6),  # 1 of 68 people is at most 2%
        ("smart_om", "sharpness_blurred", 2.0, "", 3, 4, 7),
        ("smart_om", "sharpness", 1.9, "Healthy", 3, 4, 8),
    ],
)
def test_a_rule_holds_up_to_its_limit(name, column, value, kind, enough, too_many, broken):
    tests = good_tests()
    found = [ok for _, ok in holds(change(tests, name, column, value, enough, kind))]
    assert found[broken]
    found = [ok for _, ok in holds(change(tests, name, column, value, too_many, kind))]
    assert not found[broken]


def test_copies_of_a_photo_dont_count_more():
    tests = good_tests()
    copies = table(*[photo("b2", "No cancer", mouth=0.1, sharpness=0.1)] * 50).assign(twin="")
    many = {**tests, "bmiocd": pd.concat([tests["bmiocd"], copies])}
    row = [r for r in check_rules(many, LIMITS, ALARM, n_draws=20) if r[1].startswith("Real")][0]
    assert row[2].startswith("1% ")  # 50 of 51 photos of one of 68 people


def test_sick_mouths_are_compared_with_healthy_ones():
    photos = table(
        photo("h1", sore=0.0),
        photo("h2", sore=2.0),
        photo("v", "Variation", sore=9.0),  # doesn't count
        photo("s1", "OPMD", sore=1.0),
        photo("s2", "Cancer", sore=3.0),
        photo("s2", "Cancer", sore=-1.0),  # shares the vote of the photo before
    )
    # s1 beats h1. One half of s2 beats both, the other none.
    assert sick_above_healthy(photos, n_draws=5).iloc[0] == pytest.approx((0.5 + 0.5) / 2)
    more = pd.concat([photos, photos[photos["group_id"] == "s2"]])
    assert sick_above_healthy(more, n_draws=5).iloc[0] == pytest.approx(0.5)


# --- no cancer gets lost ----------------------------------------------------------------------


def test_as_many_people_with_cancer_go_to_a_dentist_as_before():
    lost = photo("lost", "Cancer", "OLP", sore=0.0)
    won = photo("won", "Cancer", "CaS", sure=0.5)
    assert none_lost(add_outcomes(table(lost, won), LIMITS, ALARM))
    assert not none_lost(add_outcomes(table(lost), LIMITS, ALARM))
    half = [photo("half", "Cancer", "CaS", sure=0.5), photo("half", "Cancer", "CaS")]
    assert not none_lost(add_outcomes(table(lost, *half), LIMITS, ALARM))


def test_who_is_lost_by_which_check():
    photos = table(
        photo("a", "Cancer", "OLP", sore=0.0),
        photo("a", "Cancer", "OLP"),
        photo("b", "Cancer", "MC", mouth=0.1),
        photo("c", "Cancer", "MC", sharpness=0.1),
        photo("d", "Cancer", "CaS", sore=0.0),  # was not sent before either
    )
    found = lost_by(add_outcomes(photos, LIMITS, ALARM))
    assert found == {"mouth": 1.0, "sharpness": 1.0, "sore": 0.5}


def test_the_check_that_loses_the_most_people_stays_out():
    tests = good_tests()
    tests = change(tests, "smart_om", "mouth", 0.1, 1, "Cancer")
    planus = [photo(f"p{i}", "Cancer", "OLP", sore=0.0) for i in range(2)]
    tests["smart_om"] = pd.concat([tests["smart_om"], table(*planus).assign(twin="")])
    fine = [(1, "", "", "", False), *((rule, "", "", "", True) for rule in (2, 3, 4, 5))]
    assert keep_checks(fine, tests, LIMITS, ALARM) == ["sharpness", "sure"]
    unsure = [photo(f"n{i}", "Cancer", "CaS", sure=0.5) for i in range(1)]
    tests["smart_om"] = pd.concat([tests["smart_om"], table(*unsure).assign(twin="")])
    assert keep_checks(fine, tests, LIMITS, ALARM) == ["mouth", "sharpness", "sure"]


@pytest.mark.parametrize(
    ("rule", "kept"),
    [
        (2, ["mouth", "sharpness", "sure"]),
        (3, ["mouth", "sharpness", "sure"]),
        (4, ["sharpness", "sore", "sure"]),
        (5, ["mouth", "sore", "sure"]),
    ],
)
def test_a_check_that_breaks_its_rule_stays_out(rule, kept):
    rows = [(number, "", "", "", number != rule) for number in (1, 2, 3, 3, 4, 4, 4, 5, 5)]
    assert keep_checks(rows, good_tests(), LIMITS, ALARM) == kept


def test_only_photos_with_cancer_count_in_the_first_rule():
    found = with_cancer(good_tests(), LIMITS, ALARM)
    assert set(found["kind"]) == {"Cancer"}
    assert found["group_id"].nunique() == 7


# --- the tables -------------------------------------------------------------------------------


def cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip("|").split("|")]


def test_the_table_of_rules_shows_what_is_broken():
    tests = change(good_tests(), "isic", "mouth", 0.9, 10)
    lines = rule_table(check_rules(tests, LIMITS, ALARM, n_draws=20))
    skin = next(cells(line) for line in lines if "skin" in line)
    assert skin[1] == "4" and skin[2].startswith("50% (") and skin[4] == "**no**"
    assert sum("**no**" in line for line in lines) == 1


def test_the_table_of_lost_people_adds_up():
    tests = change(good_tests(), "bmiocd", "sharpness", 0.1, 1, "Cancer")
    rows = {cells(line)[0]: cells(line)[1:] for line in lost_table(tests, LIMITS, ALARM)[2:]}
    assert rows["bmiocd"] == ["1", "1.0", "0.0", "1.0", "0.0", "0.0", "0.0"]
    assert rows["all"] == ["7", "7.0", "0.0", "1.0", "0.0", "0.0", "6.0"]


def test_the_table_of_answers_counts_people():
    photos = table(photo("a"), photo("a", sore=0.0), photo("b", says="OLP"))
    line = outcome_table({"Some": add_outcomes(photos, LIMITS, ALARM)})[-1]
    assert cells(line) == ["Some", "2", "0%", "0%", "0%", "25%", "0%", "75%", "50% → 50%"]


def test_our_own_photos_are_joined_with_the_answers_of_the_model():
    learned = pd.DataFrame(
        {
            "collection": ["own", "own", "code"],
            "photo": ["x.jpg", "y.jpg", "x.jpg"],
            "mouth": [0.9, 0.9, 0.0],
            "sharpness": 5.0,
            "sore": [3.0, 0.0, 0.0],
        }
    )
    run = table(photo("1", says="CaS"), photo("1", says="OT"), photo("2", says="OT"))
    run = run[["group_id", *PROBABILITY_COLUMNS]]
    run = run.assign(path=["x.jpg", "x.jpg", "y.jpg"], label=["CaS", "CaS", "OT"])
    own = add_outcomes(own_answers(learned, run), LIMITS, ALARM)
    assert own["outcome"].tolist() == ["answer", "answer", "no sore"]
    lines = {cells(line)[0]: cells(line)[1:] for line in own_table(own)}
    assert lines["CaS"][-3:] == ["50%", "50%", "0% → 0%"]  # right, wrong, to a dentist
    assert lines["OT"][4] == "100%"  # no sore
    assert lines["all"][0] == "2"


def test_the_table_of_ulcers_says_where_the_check_looks():
    photos = [photo("a", "Injuries", on_sore=1, covered=0.2)]
    photos += [photo("b", "Injuries", sore=0.0, on_sore=0, covered=0.4)]
    lines = [cells(line) for line in sore_table(table(*photos), 1.0)[2:]]
    assert [line[:2] for line in lines] == [["Injuries", "2"], ["all", "2"]]
    assert lines[0][2].startswith("50% (") and lines[0][3].startswith("50% (")
    assert lines[0][4] == "30%"


def test_the_table_of_smart_om_shows_the_alarm_and_the_check_for_a_sore():
    lines = safety_rules.smart_om_table(
        table(
            photo("a", sore=0.0, says="OC"),
            photo("b", sore=0.0),
            photo("c", "Variation"),
            photo("d", "OPMD", says="MC"),
            photo("e", "Cancer", says="MC"),
        ),
        LIMITS["sore"],
        ALARM,
    )
    rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines[2:]]
    assert [row[:2] for row in rows][0] == ["Healthy", "2"]
    assert rows[0][2].startswith("50%") and rows[0][3].startswith("100%")
    assert rows[1][2].startswith("0%") and rows[2][2].startswith("100%")


def test_the_chart_says_what_everybody_gets_in_the_end():
    people = table(
        photo("a", mouth=0.1),
        photo("b", sharpness=0.0, says="OLP"),
        photo("c", sore=0.0),
        photo("d", says="OC", sore=0.0),
        photo("e", sure=0.5),
        photo("f", says="OLP"),
        *(photo(f"g{i}") for i in range(4)),
    )
    assert ends(add_outcomes(people, LIMITS, ALARM)) == pytest.approx([20, 10, 30, 40])
    # Without checks, cancer and lichen planus are sent to a dentist, others not.
    assert ends(add_outcomes(people, {}, ALARM)) == pytest.approx([0, 0, 30, 70])


def test_the_chart_shows_every_kind_of_photo(tmp_path):
    pytest.importorskip("matplotlib")
    parts = chart_parts(good_tests(), {"before": {}, "now": LIMITS}, ALARM)
    titles = list(parts)
    assert titles[0] == "Healthy mouths (30 people, SMART-OM)"
    assert titles[1] == "Harmless ulcers (20 people, Autooral)"
    assert titles[3] == "Cancer (7 people, all three collections)"
    assert parts[titles[0]] == {"before": [0, 0, 0, 100], "now": [0, 100, 0, 0]}
    assert parts[titles[4]]["now"] == [100, 0, 0, 0]
    chart = draw(parts, tmp_path / "charts" / "answers.png")
    assert chart.read_bytes().startswith(b"\x89PNG")


def test_a_mouth_with_both_labels_and_known_photos_are_left_out(tmp_path):
    tests = good_tests()
    tests["bmiocd"] = table(photo("b1", "Cancer"), photo("b1", "No cancer"), photo("b2", "Cancer"))
    tests["bmiocd"]["twin"] = ""
    tests["isic"].loc[0, "twin"] = "a_1.jpg"
    for name, some in tests.items():
        some.to_csv(tmp_path / f"{name}.csv", index=False)
    found = load_tests(tmp_path)
    assert found["bmiocd"]["group_id"].tolist() == ["b2"]
    assert len(found["isic"]) == 19


# --- the answers in this repository -----------------------------------------------------------


@pytest.fixture(scope="module")
def saved() -> Path:
    folder = ROOT / load_config(ROOT / "configs/safety.yaml")["app"]["predictions"]
    return folder.parent / "safety"


def test_the_limits_in_the_config_come_from_the_saved_scores(saved, monkeypatch):
    monkeypatch.chdir(ROOT)
    from oralcls.report import load_picked
    from oralcls.safety_training import set_limits

    config = load_config("configs/safety.yaml")
    splits = pd.read_csv(config["data"]["splits_csv"], keep_default_na=False)
    run = load_picked(config["app"], splits)
    limits = set_limits(pd.read_csv(saved / "learned.csv"), run, config["safety"]["share"])
    tests, alarm = load_tests(saved), config["app"]["cancer_limit"]
    kept = keep_checks(check_rules(tests, limits, alarm, n_draws=2000), tests, limits, alarm)
    assert config["app"]["limits"] == {name: limits[name] for name in kept}


def test_the_report_has_the_table_of_rules(saved, monkeypatch, capsys):
    monkeypatch.chdir(ROOT)
    assert safety_rules.main([]) == 0
    printed = capsys.readouterr().out
    text = (ROOT / "reports/safety.md").read_text(encoding="utf-8")
    card = (ROOT / "MODEL_CARD.md").read_text(encoding="utf-8")
    scores = re.findall(r"\d+% \(\d+ to \d+\)", printed.split("By the rules")[0])
    assert len(scores) >= 10
    assert not [score for score in scores if score not in text]
    alarm = re.search(r"Healthy \| 256 \| (\d+% \(\d+ to \d+\))", printed)[1]
    assert alarm in text and alarm in card
