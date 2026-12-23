"""Checks the tables of the evaluation with made-up answers."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from oralcls.config import load_config
from oralcls.constants import CLASS_NAMES, CODE_TO_INDEX, NUM_CLASSES
from oralcls.data.changes import CHANGES
from oralcls.evaluation import (
    STOP_BELOW,
    answer_table,
    cancer_table,
    changed_table,
    class_table,
    goes_on,
    load_outside,
    right_answer_table,
)
from oralcls.metrics import PROBABILITY_COLUMNS
from oralcls.report import load_predictions

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="module")
def run() -> pd.DataFrame:
    splits = pd.read_csv(ROOT / "splits/splits.csv", keep_default_na=False)
    return load_predictions(ROOT / "reports/predictions", splits)["dinov2_small_tuned"]


def answers(kinds: list[str], classes: list[str], sure: float = 0.7) -> pd.DataFrame:
    """One outside photo per entry, with this first answer."""
    chances = np.full((len(kinds), NUM_CLASSES), (1 - sure) / (NUM_CLASSES - 1))
    chances[np.arange(len(kinds)), [CODE_TO_INDEX[name] for name in classes]] = sure
    table = pd.DataFrame(chances, columns=list(PROBABILITY_COLUMNS))
    names = [f"{i}.jpg" for i in range(len(kinds))]
    return table.assign(file=names, group_id=names, kind=kinds, twin="")


def saved(table: pd.DataFrame, folder: Path) -> pd.DataFrame:
    table.to_csv(folder / "answers.csv", index=False)
    return load_outside(folder / "answers.csv")


def test_photos_that_are_also_ours_do_not_count(tmp_path):
    table = answers(["Cancer"] * 3, ["MC", "OC", "OT"])
    table.loc[1, "twin"] = "mc_12"
    assert saved(table, tmp_path)["path"].tolist() == ["0.jpg", "2.jpg"]


def test_the_cancer_test_counts_both_cancer_classes(run, tmp_path):
    kinds = ["Cancer"] * 40 + ["No cancer"] * 60
    perfect = saved(answers(kinds, ["MC", "OC"] * 20 + ["OT", "CaS", "OLP"] * 20), tmp_path)
    lines, score = cancer_table(run, perfect, "Made up", limit=0.5, n_draws=50)
    assert score == 1
    assert lines[3] == "| Made up | 100% (100 to 100) | 100% (100 to 100) | 0% (0 to 0) |"
    # Our own photos: the numbers of the plan, 89%, and 10% false alarms at the limit of the app.
    limit = load_config(ROOT / "configs/app.yaml")["app"]["cancer_limit"]
    own = cancer_table(run, perfect, "Made up", limit, n_draws=50)[0][2]
    assert own.startswith("| Our own | 89% (")
    assert own.split(" | ")[3].startswith("10% (")
    # A model that says the opposite is as bad as it gets, and the app waits.
    wrong = saved(answers(kinds, ["OT"] * 40 + ["MC"] * 60), tmp_path)
    assert cancer_table(run, wrong, "Made up", 0.5, n_draws=50)[1] == 0


def test_the_app_waits_below_the_limit_of_the_plan():
    assert STOP_BELOW == 0.75
    assert [goes_on(score) for score in (0.7499, 0.75, 0.9)] == [False, True, True]


def test_the_answers_for_every_kind_are_counted(run, tmp_path):
    kinds = ["Lichen planus"] * 4 + ["Benign ulcers"] * 2 + ["Leukoplakia"] * 2
    table = saved(answers(kinds, ["OLP", "OLP", "OLP", "OC", "CaS", "OT", "MC", "OLP"]), tmp_path)
    lines = answer_table(table, 0.5)
    assert lines[2] == "| Lichen planus | 4 | 0% | 0% | 0% | 0% | 25% | 75% | 0% | 25% |"
    assert lines[4] == "| Leukoplakia | 2 | 0% | 0% | 0% | 50% | 0% | 50% | 0% | 50% |"
    expected = load_config(ROOT / "configs/outside.yaml")["outside"]["oraltrid"]["right_answers"]
    right = right_answer_table(run, table, expected, n_draws=50)
    assert right[2].startswith("| Lichen planus | OLP | 75% (")
    assert right[3].startswith("| Benign ulcers | CaS | 50% (")
    # The share on our own photos is the one of the model report.
    assert right[2].split(" | ")[3].startswith("68% (")


def test_worse_photos_are_compared_with_the_same_photos(run):
    same = {name: run for name in CHANGES}
    lines = changed_table(run, same, n_draws=50)
    assert all("| 0.0 points (0.0 to 0.0) |" in line for line in lines[3:])
    guess = run.assign(**dict.fromkeys(PROBABILITY_COLUMNS, 1 / NUM_CLASSES))
    lines = changed_table(run, {**same, "blur_strong": guess}, n_draws=50)
    lost = float(lines[3].split(" | ")[4].split(" points")[0])
    assert lost > 50


def test_every_class_has_a_row(run):
    lines = class_table(run, n_draws=50)
    assert [line.split(" | ")[0] for line in lines[2:]] == [f"| {name}" for name in CLASS_NAMES]
    olp = lines[2 + CLASS_NAMES.index("OLP")].split(" | ")
    assert (olp[1], olp[2][:3]) == ("92", "68%")
