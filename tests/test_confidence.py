"""Checks the correction of the confidence and the cancer alarm."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from oralcls.confidence import (
    best_temperature,
    calibration_gap,
    cancer_limit,
    cancer_score,
    chances_of,
    confidence_table,
    correct,
    corrected_out_of_fold,
    helps,
    is_cancer,
    log_loss,
    log_loss_draws,
)
from oralcls.config import load_config
from oralcls.constants import CLASS_NAMES, CODE_TO_INDEX, NUM_CLASSES
from oralcls.metrics import PROBABILITY_COLUMNS, with_range
from oralcls.report import load_picked

ROOT = Path(__file__).parents[1]


def made_up(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Perfectly honest probabilities: the right class is drawn with exactly these chances."""
    rng = np.random.default_rng(seed)
    chances = rng.dirichlet(np.full(NUM_CLASSES, 0.3), size=n)
    true = (chances.cumsum(axis=1) < rng.random((n, 1))).sum(axis=1).clip(0, NUM_CLASSES - 1)
    return chances, true


def as_run(chances: np.ndarray, true: np.ndarray) -> pd.DataFrame:
    run = pd.DataFrame(chances, columns=list(PROBABILITY_COLUMNS))
    names = [f"photo_{i:05d}" for i in range(len(run))]
    labels = np.array(CLASS_NAMES)[true]
    return run.assign(
        repeat=0, fold=np.arange(len(run)) % 5, path=names, group_id=names, label=labels
    )


def test_the_correction_keeps_the_order_and_changes_how_sure_the_model_is():
    chances, _ = made_up(200)
    np.testing.assert_allclose(correct(chances, 1.0), chances, atol=1e-4)
    calmer, bolder = correct(chances, 2.0), correct(chances, 0.5)
    for changed in (calmer, bolder):
        np.testing.assert_allclose(changed.sum(axis=1), 1)
        np.testing.assert_array_equal(changed.argmax(axis=1), chances.argmax(axis=1))
    assert (calmer.max(axis=1) <= chances.max(axis=1) + 1e-4).all()
    assert (bolder.max(axis=1) >= chances.max(axis=1) - 1e-4).all()


def test_a_model_that_is_too_sure_is_found_and_corrected():
    honest, true = made_up(4000)
    assert best_temperature(honest, true) == pytest.approx(1, abs=0.07)
    boastful = correct(honest, 0.5)
    assert best_temperature(boastful, true) == pytest.approx(2, abs=0.14)
    run = as_run(boastful, true)
    corrected = corrected_out_of_fold(run)
    change = with_range(log_loss_draws(corrected, 300) - log_loss_draws(run, 300)).loc["log_loss"]
    assert helps(change)
    assert calibration_gap(run) > 0.1 > 0.03 > calibration_gap(corrected)
    # An honest model has nothing to gain, so nothing is corrected.
    run = as_run(honest, true)
    draws = log_loss_draws(corrected_out_of_fold(run), 300) - log_loss_draws(run, 300)
    assert not helps(with_range(draws).loc["log_loss"])


def test_a_fold_never_helps_to_set_its_own_correction():
    run = as_run(*made_up(300))
    before = corrected_out_of_fold(run).set_index("path")
    held_out = run["fold"] == 2
    other = run.assign(label=run["label"].where(~held_out, "OT"))
    after = corrected_out_of_fold(other).set_index("path")
    paths = run["path"][held_out]
    numbers = list(PROBABILITY_COLUMNS)
    pd.testing.assert_frame_equal(before.loc[paths, numbers], after.loc[paths, numbers])
    assert not before[numbers].equals(after[numbers])


def test_log_loss_punishes_a_wrong_answer():
    chances = np.array([[0.9, 0.1], [0.1, 0.9], [1.0, 0.0]])
    loss = log_loss(chances, np.array([0, 0, 1]))
    np.testing.assert_allclose(loss[:2], [-np.log(0.9), -np.log(0.1)])
    assert loss[1] < loss[2] < np.inf


def test_the_cancer_limit_is_the_lowest_one_with_few_enough_false_alarms():
    run = as_run(*made_up(1000))
    limit = cancer_limit(run)
    others = cancer_score(run)[~is_cancer(run)]
    assert (others > limit).mean() <= 0.10
    lower = np.sort(others)[::-1][int(0.10 * len(others)) + 1]
    assert (others > lower).mean() > 0.10


def test_the_table_counts_every_answer_once():
    run = as_run(*made_up(500))
    rows = [line.split(" | ") for line in confidence_table(run, run)[2:]]
    assert sum(int(row[1].rstrip("%")) for row in rows) == pytest.approx(100, abs=3)
    assert all(row[1] == row[3] and row[2] == row[4].rstrip(" |") for row in rows)


@pytest.mark.parametrize("model", ["app", "earlier"])
def test_the_settings_of_the_app_come_from_the_saved_predictions(model):
    config = load_config(ROOT / "configs/app.yaml")
    app = config[model]
    splits = pd.read_csv(ROOT / config["data"]["splits_csv"], keep_default_na=False)
    run = load_picked({**app, "predictions": ROOT / app["predictions"]}, splits)
    assert set(run["run"]) == {app["picked"]}
    assert app["cancer_limit"] == pytest.approx(cancer_limit(run), abs=1e-4)
    change = log_loss_draws(corrected_out_of_fold(run), 500) - log_loss_draws(run, 500)
    true = run["label"].map(CODE_TO_INDEX).to_numpy()
    used = helps(with_range(change).loc["log_loss"])
    assert app["temperature"] == (best_temperature(chances_of(run), true) if used else 1.0)
