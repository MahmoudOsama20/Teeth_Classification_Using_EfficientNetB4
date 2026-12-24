"""Checks the four rules of Phase 5 with made-up answers of a new model, and the report about it."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from oralcls.config import load_config
from oralcls.constants import CLASS_NAMES, NUM_CLASSES
from oralcls.decision import (
    CURRENT,
    NEW,
    TITLES,
    alarm_table,
    check_rules,
    load_answers,
    load_held_out,
    people_table,
    rule_table,
    verdict,
)
from oralcls.evaluation import answer_table, class_table
from oralcls.metrics import PROBABILITY_COLUMNS
from oralcls.report import load_predictions, score_table

ROOT = Path(__file__).parents[1]
LIMITS = {CURRENT: 0.5, NEW: 0.5}


def photos(kinds: list[str], cancer: list[float], people: list | None = None) -> pd.DataFrame:
    """Outside photos with this cancer score. The rest goes to lichen planus."""
    table = pd.DataFrame(0.0, index=range(len(kinds)), columns=list(PROBABILITY_COLUMNS))
    table["p_MC"], table["p_OLP"] = cancer, 1 - np.array(cancer)
    names = [f"{i:03}.jpg" for i in range(len(kinds))]
    return table.assign(repeat=0, path=names, kind=kinds, twin="", group_id=people or names)


@pytest.fixture(scope="module")
def run() -> pd.DataFrame:
    splits = pd.read_csv(ROOT / "splits/splits.csv", keep_default_na=False)
    return load_predictions(ROOT / "reports/predictions", splits)[CURRENT]


@pytest.fixture
def good(run) -> dict:
    """A new model that is as good as the current one everywhere, and better on ulcers."""
    ulcers = ["Benign ulcers"] * 60
    now = photos(ulcers, [0.9] * 30 + [0.1] * 30)
    # Five models per photo, like in the cross-validation.
    better = [photos(ulcers, [0.9] * 9 + [0.1] * 51).assign(repeat=r) for r in range(5)]
    sick = ["Cancer"] * 20 + ["No cancer"] * 20
    bmiocd = photos(sick, [0.8] * 20 + [0.2] * 20)
    sores = ["Cancer"] * 10 + ["Mild canker sores"] * 15 + ["Injuries"] * 5
    return {
        "own": {CURRENT: run, NEW: run},
        "oraltrid": {CURRENT: now, NEW: pd.concat(better)},
        "bmiocd": {CURRENT: bmiocd, NEW: bmiocd},
        "autooral": {
            CURRENT: photos(sores, [0.9] * 10 + [0.7] * 10 + [0.1] * 10),
            NEW: photos(sores, [0.9] * 10 + [0.7] * 9 + [0.1] * 11),
        },
    }


def decide(answers: dict) -> tuple[dict[int, bool], str]:
    rules = check_rules(answers, LIMITS, n_draws=200)
    return {n: all(holds for _, holds in rows) for n, rows in rules.items()}, verdict(rules)


def test_the_new_model_is_used_if_every_rule_holds(good):
    holds, text = decide(good)
    assert holds == {1: True, 2: True, 3: True, 4: True}
    assert text == "By the rules, the new model replaces the current one."


def test_fewer_ulcers_are_not_enough_if_it_could_be_luck(good):
    kinds = ["Benign ulcers"] * 60
    # 28 instead of 30 alarms, but on other photos: the range of the change includes zero.
    luck = photos(kinds, [0.1] * 20 + [0.9] * 28 + [0.1] * 12)
    good["oraltrid"][NEW] = luck
    holds, text = decide(good)
    assert holds == {1: False, 2: True, 3: True, 4: True}
    assert text == "By the rules, the current model stays, because of rule 1."


def worse(run: pd.DataFrame, rows: np.ndarray) -> pd.DataFrame:
    """These rows get the answer `cold sore` for sure."""
    run = run.copy()
    run.loc[rows, list(PROBABILITY_COLUMNS)] = np.eye(NUM_CLASSES)[CLASS_NAMES.index("CoS")]
    return run


def change(line: str) -> float:
    """The points in the column `Change` of a line of the table."""
    return float(line.split(" | ")[3].split(" points")[0])


# Just inside and just outside the limits.
@pytest.mark.parametrize(("share", "holds"), [(0.15, True), (0.2, False)])
def test_our_own_photos_may_lose_two_points(good, run, share, holds):
    rows = run.index[run["label"] == "OT"]
    good["own"][NEW] = worse(run, rows[: int(share * len(rows))])
    line = check_rules(good, LIMITS, n_draws=50)[2][0]
    assert "Macro-F1 |" in line[0]
    assert line[1] is holds
    assert -2.0 <= change(line[0]) < -1.5 if holds else -2.6 < change(line[0]) < -2.0


@pytest.mark.parametrize(("one_in", "holds"), [(14, True), (12, False)])
def test_our_own_cancer_photos_may_lose_five_points(good, run, one_in, holds):
    # Take photos of both classes, that the current model finds, evenly from all repeats.
    caught = run.index[run["label"].isin(["MC", "OC"]) & (run["p_MC"] + run["p_OC"] > 0.5)]
    good["own"][NEW] = worse(run, caught[::one_in])
    line = check_rules(good, LIMITS, n_draws=50)[2][1]
    assert "Cancer caught at 10% false alarms" in line[0]
    assert line[1] is holds
    assert -5.0 <= change(line[0]) < -4.5 if holds else -5.7 < change(line[0]) < -5.0


def test_cancer_from_another_country_must_still_be_found(good):
    kinds = ["Cancer"] * 20 + ["No cancer"] * 20
    scores = [0.8] * 15 + [0.1] * 5 + [0.2] * 20  # 15 of 20 are above all others: exactly 75%
    good["bmiocd"][NEW] = photos(kinds, scores)
    assert decide(good)[0][3]
    scores[0] = 0.1
    good["bmiocd"][NEW] = photos(kinds, scores)
    holds, text = decide(good)
    assert not holds[3]
    assert text.endswith("because of rule 3.")


def test_the_last_rule_has_two_parts(good):
    kinds = good["autooral"][CURRENT]["kind"].tolist()
    as_many = photos(kinds, [0.9] * 10 + [0.7] * 10 + [0.1] * 10)
    good["autooral"][NEW] = as_many
    assert not decide(good)[0][4]  # not fewer alarms
    lower = photos(kinds, [0.9] * 9 + [0.05] + [0.7] * 2 + [0.1] * 18)
    good["autooral"][NEW] = lower
    rows = check_rules(good, LIMITS, n_draws=50)[4]
    assert [holds for _, holds in rows] == [True, False]  # but cancer is told apart less well


def test_there_is_no_decision_before_every_rule_was_checked(good):
    del good["autooral"]
    assert decide(good)[1] == "No decision yet, not checked: rule 4."
    good["bmiocd"][NEW] = photos(["Cancer", "No cancer"], [0.1, 0.9])
    assert decide(good)[1] == "By the rules, the current model stays, because of rule 3."
    good["oraltrid"][NEW] = good["oraltrid"][CURRENT]
    assert decide(good)[1].endswith("because of rule 1 and rule 3.")


def test_the_tables_show_both_models(good):
    lines = rule_table(check_rules(good, LIMITS, n_draws=50))
    assert [line.split(" | ")[0] for line in lines[2:]] == [
        "| 1",
        "| 2",
        "| 2",
        "| 3",
        "| 4",
        "| 4",
    ]
    assert lines[2].startswith("| 1 | OralTriD: ulcers with an alarm | 50% (")
    assert "| -35.0 points (" in lines[2] and lines[2].endswith("| clearly fewer | yes |")
    alarms = alarm_table(good["autooral"], LIMITS, n_draws=50)
    assert [line.split(" | ")[:2] for line in alarms[2:]] == [
        ["| Cancer", "10"],
        ["| Mild canker sores", "15"],
        ["| Injuries", "5"],
    ]


def test_every_person_has_one_vote_in_the_last_table(good):
    # Two people with cancer, three with other sores. The last one has photos of two kinds.
    people = ["a"] * 5 + ["b"] * 5 + ["c"] * 10 + ["d"] * 4 + ["e"] * 6
    for table in good["autooral"].values():
        table["group_id"] = people
    now, new = good["autooral"].values()
    now["p_MC"] = [0.9] * 10 + [0.7] * 14 + [0.1] * 6
    new["p_MC"] = [0.9] * 5 + [0.3] * 5 + [0.7] * 10 + [0.1] * 10
    lines = [line.split(" | ") for line in people_table(good, LIMITS, n_draws=50)[2:]]
    assert [line[0].lstrip("| ") for line in lines[::3]] == [
        "BMIOCD, 20 with cancer and 20 without",
        "Autooral, 2 with cancer and 2 without",
        "Both, 22 with cancer and 22 without",
    ]
    shares = [[cell.split("%")[0] for cell in line[2:4]] for line in lines]
    assert shares[3:6] == [["100", "75"], ["100", "50"], ["100", "50"]]
    assert shares[7:] == [["100", "95"], ["9", "5"]]  # 22 and 21 of 22, then 2 and 1 of 22
    del good["autooral"]
    assert len(people_table(good, LIMITS, n_draws=50)) == 2 + 3


def test_a_class_can_count_like_an_alarm():
    kinds = ["Cancer"] * 4 + ["Injuries"] * 2
    table = photos(kinds, [0.9, 0.9, 0.2, 0.2, 0.2, 0.2])  # without cancer it is lichen planus
    table.loc[[3, 4], ["p_OLP", "p_OT"]] = [0.1, 0.7]
    both = {CURRENT: table, NEW: table}
    for also, cancer, injuries in ((None, 50, 0), ("OLP", 75, 50)):
        lines = alarm_table(both, LIMITS, n_draws=50, also=also)
        assert lines[2].startswith(f"| Cancer | 4 | {cancer}% (")
        assert lines[3].startswith(f"| Injuries | 2 | {injuries}% (")


def test_answers_are_only_used_with_the_right_folds(tmp_path):
    files = [f"{i}.jpg" for i in range(6)]
    extra = pd.DataFrame({"file": files, "kind": "Benign ulcers", "group_id": files})
    extra["fold_r0"] = [0, 1, 2, 0, 1, 2]
    table = extra.assign(repeat=0, fold=extra["fold_r0"], **dict.fromkeys(PROBABILITY_COLUMNS, 0.1))
    columns = ["repeat", "fold", "file", "kind", *PROBABILITY_COLUMNS]
    table[columns].to_csv(tmp_path / "right.csv", index=False)
    assert load_held_out(tmp_path / "right.csv", extra)["path"].tolist() == files
    table[columns].iloc[1:].to_csv(tmp_path / "missing.csv", index=False)
    with pytest.raises(ValueError, match="not every extra photo"):
        load_held_out(tmp_path / "missing.csv", extra)
    table.assign(fold=0)[columns].to_csv(tmp_path / "folds.csv", index=False)
    with pytest.raises(ValueError, match="not those of the split file"):
        load_held_out(tmp_path / "folds.csv", extra)


def without_ranges(text: str) -> str:
    """The scores alone, because their ranges can shift a little with the NumPy version."""
    return re.sub(r" \([-+]?[\d.]+ to [-+]?[\d.]+\)", "", text)


def test_the_report_matches_the_answers():
    config = load_config(ROOT / "configs/train/ulcers.yaml")
    config["data"]["splits_csv"] = ROOT / config["data"]["splits_csv"]
    config["extra"]["splits_csv"] = ROOT / config["extra"]["splits_csv"]
    answers, limits = load_answers(config, ROOT / "reports/predictions")
    # Both models were asked about the same outside photos, and the same ones count.
    for name in ("bmiocd", "autooral"):
        now, new = (answers[name][n][["path", "kind", "group_id"]] for n in (CURRENT, NEW))
        pd.testing.assert_frame_equal(now, new)

    # The first rule depends on the range of a change, but the change is far from zero.
    rules = check_rules(answers, limits, n_draws=200)
    lines = rule_table(rules) + people_table(answers, limits, n_draws=20)
    lines += score_table(answers["own"], TITLES, n_draws=20)
    lines += class_table(answers["own"][NEW], limits[NEW], n_draws=20)
    lines += alarm_table(answers["autooral"], limits, n_draws=20)
    for name in ("bmiocd", "autooral"):
        lines += alarm_table(answers[name], limits, n_draws=20, also="OLP")
    for name in ("oraltrid", "bmiocd", "autooral"):
        for model, table in answers[name].items():
            lines += answer_table(table, limits[model])
    written = (ROOT / "reports/ulcers.md").read_text(encoding="utf-8")
    for line in lines:
        assert without_ranges(line) in without_ranges(written)
    assert verdict(rules) in written

    # The app uses the model that the rules name, with its own limit.
    settings = load_config(ROOT / "configs/app.yaml")
    for model, name in (("app", NEW), ("earlier", CURRENT)):
        assert settings[model]["picked"] == name
        assert settings[model]["cancer_limit"] == limits[name]
    assert verdict(rules) == "By the rules, the new model replaces the current one."
