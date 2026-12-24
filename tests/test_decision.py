"""Checks the four rules of Phase 5 with made-up answers of a new model."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from oralcls.constants import CLASS_NAMES, NUM_CLASSES
from oralcls.decision import (
    CURRENT,
    NEW,
    alarm_table,
    cancer_table,
    check_rules,
    load_held_out,
    rule_table,
    verdict,
)
from oralcls.metrics import PROBABILITY_COLUMNS
from oralcls.report import load_predictions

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
    people = [0] * 5 + [1] * 5 + [2] * 15 + [3] * 5
    for table in good["autooral"].values():
        table["group_id"] = people
    table = cancer_table(good, LIMITS, n_draws=50)
    assert len(table) == 2 + 2 * 2 * 2
    assert table[2].startswith("| BMIOCD | Current model | 100% (")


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
