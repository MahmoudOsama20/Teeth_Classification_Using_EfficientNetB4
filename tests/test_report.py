"""Checks the committed predictions against the folds, so a wrong or old file can't be reported."""

import re
from pathlib import Path

import pandas as pd
import pytest

from oralcls.compare import candidates, gain_table, pick, pick_for_every_fold
from oralcls.metrics import score_draws
from oralcls.report import (
    BASELINE,
    MODELS,
    RANDOM_LABELS,
    check_run,
    confusion_table,
    load_predictions,
    score_table,
)

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="module")
def splits() -> pd.DataFrame:
    return pd.read_csv(ROOT / "splits/splits.csv", keep_default_na=False)


@pytest.fixture(scope="module")
def runs(splits) -> dict[str, pd.DataFrame]:
    return load_predictions(ROOT / "reports/predictions", splits)


def test_random_labels_score_like_guessing(runs):
    checked = [name for name in RANDOM_LABELS if name in runs]
    assert checked
    for name in checked:
        score = score_draws(runs[name], n_draws=1).iloc[0]["balanced_accuracy"]
        assert 0.08 < score < 0.20, f"{name} scores {score:.2f}, guessing gives 0.14"


def test_wrong_predictions_are_refused(runs, splits):
    good = runs["dinov2"]
    check_run("dinov2", good, splits)
    with pytest.raises(ValueError, match="folds"):
        check_run("dinov2", good.assign(fold=(good["fold"] + 1) % 5), splits)
    with pytest.raises(ValueError, match="labels"):
        check_run("dinov2", good.assign(label="OT"), splits)
    with pytest.raises(ValueError, match="exactly once"):
        check_run("dinov2", good.iloc[1:], splits)
    with pytest.raises(ValueError, match="exactly once"):
        check_run("dinov2", pd.concat([good, good.iloc[:1]]), splits)


@pytest.fixture(scope="module")
def baseline(runs) -> dict[str, pd.DataFrame]:
    return {name: runs[name] for name in BASELINE}


def test_tables_have_a_row_for_every_run_and_class(runs, baseline):
    table = score_table(baseline, BASELINE, n_draws=20)
    assert len(table) == 2 + len(baseline)
    assert table[2].startswith(f"| {BASELINE['old_split']} |")
    matrix = confusion_table(runs["dinov2"])
    assert [line.split(" | ")[0] for line in matrix[2:]] == [
        f"| {name}" for name in ("CaS", "CoS", "Gum", "MC", "OC", "OLP", "OT")
    ]


def without_ranges(text: str) -> str:
    """The scores alone, because their ranges can shift a little with the NumPy version."""
    return re.sub(r" \([+-]?[\d.]+ to [+-]?[\d.]+\)", "", text)


def test_the_baseline_report_matches_the_predictions(runs, baseline):
    written = without_ranges((ROOT / "reports/baseline.md").read_text(encoding="utf-8"))
    for line in score_table(baseline, BASELINE, n_draws=20) + confusion_table(runs["dinov2"]):
        assert without_ranges(line) in written


@pytest.fixture(scope="module")
def models(runs) -> dict[str, pd.DataFrame]:
    return candidates(runs)


def test_the_models_report_matches_the_predictions(runs, models):
    written = without_ranges((ROOT / "reports/models.md").read_text(encoding="utf-8"))
    alarms = {name: runs[name] for name in MODELS if name in RANDOM_LABELS}
    assert len(alarms) == 2
    for line in score_table(models | alarms, MODELS, n_draws=20) + gain_table(models):
        assert without_ranges(line) in written
    for line in confusion_table(models[pick(models)]):
        assert line in written


def test_the_models_report_names_the_model_that_the_rule_picks(models):
    written = (ROOT / "reports/models.md").read_text(encoding="utf-8")
    assert f"**The rule picks: {MODELS[pick(models)]}.**" in written
    honest, _ = pick_for_every_fold(models, n_draws=300)
    score = 100 * score_draws(honest, n_draws=1)["macro_f1"][0]
    assert f"**{score:.0f}%" in written
