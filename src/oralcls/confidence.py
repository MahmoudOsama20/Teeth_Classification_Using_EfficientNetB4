"""Check whether the confidence of the app's model can be trusted, and set the cancer alarm.

    python -m oralcls.confidence
    python -m oralcls.confidence --model earlier      (the app's model until Phase 5)

A model is well calibrated if it is right in 80% of the cases where it says 80%. If it is too sure
or not sure enough, one number can correct that: the temperature. All probabilities are raised to
the power of 1 / temperature and scaled back to a sum of 1. The order of the answers stays the same.

Everything here comes from photos that the models had not seen. The correction is tested on folds
that were not used to set it, and it is only used if it helps there: the whole 95% range of the
change in log loss has to be below zero.

The cancer alarm goes off if the probabilities of mouth cancer and oral cancer add up to more than a
limit, before any correction. The limit is set so that 10% of the other photos raise a false alarm.

Both numbers are kept in `configs/app.yaml`, and a test checks that they still match.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from oralcls.config import load_config
from oralcls.constants import CODE_TO_INDEX, MALIGNANT_INDICES
from oralcls.metrics import FALSE_ALARMS, PROBABILITY_COLUMNS, draw_people, with_range
from oralcls.report import load_picked

BINS = (0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
SMALLEST = 5e-6  # the files keep 5 digits, so a 0 there is anything below this


def chances_of(run: pd.DataFrame) -> np.ndarray:
    return run[list(PROBABILITY_COLUMNS)].to_numpy()


def cancer_score(run: pd.DataFrame) -> np.ndarray:
    """Probability of mouth cancer and oral cancer together."""
    return chances_of(run)[:, list(MALIGNANT_INDICES)].sum(axis=1)


def cancer_limit(run: pd.DataFrame, false_alarms: float = FALSE_ALARMS) -> float:
    """The lowest limit that keeps the false alarms on photos without cancer within the share."""
    others = np.sort(cancer_score(run)[~is_cancer(run)])[::-1]
    return float(others[int(false_alarms * len(others) + 1e-9)])


def is_cancer(run: pd.DataFrame) -> np.ndarray:
    return run["label"].map(CODE_TO_INDEX).isin(MALIGNANT_INDICES).to_numpy()


# --- temperature ------------------------------------------------------------------------------


def correct(chances: np.ndarray, temperature: float) -> np.ndarray:
    """The probabilities after the correction. Above 1 makes them less sure, below 1 more sure."""
    logs = np.log(np.maximum(chances, SMALLEST)) / temperature
    powers = np.exp(logs - logs.max(axis=1, keepdims=True))
    return powers / powers.sum(axis=1, keepdims=True)


def log_loss(chances: np.ndarray, true: np.ndarray) -> np.ndarray:
    """One number per photo: small if the right class got a high probability."""
    return -np.log(np.maximum(chances[np.arange(len(true)), true], SMALLEST))


def best_temperature(chances: np.ndarray, true: np.ndarray) -> float:
    """The temperature with the lowest log loss, to two digits."""
    options = np.round(np.arange(0.30, 3.001, 0.01), 2)
    return float(min(options, key=lambda t: log_loss(correct(chances, t), true).mean()))


def corrected_out_of_fold(run: pd.DataFrame) -> pd.DataFrame:
    """Every fold corrected with the temperature of the other four folds of its repeat."""
    parts = []
    for _, repeat in run.groupby("repeat"):
        for fold in sorted(repeat["fold"].unique()):
            others, held_out = repeat[repeat["fold"] != fold], repeat[repeat["fold"] == fold]
            true = others["label"].map(CODE_TO_INDEX).to_numpy()
            temperature = best_temperature(chances_of(others), true)
            better = correct(chances_of(held_out), temperature)
            parts.append(held_out.assign(**dict(zip(PROBABILITY_COLUMNS, better.T, strict=True))))
    return pd.concat(parts)


# --- scores -----------------------------------------------------------------------------------


def log_loss_draws(run: pd.DataFrame, n_draws: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Mean log loss for the data as it is (row 0) and for each draw of people."""
    draws = []
    for _, part in run.sort_values(["repeat", "path"]).groupby("repeat"):
        weights = draw_people(part["group_id"].to_numpy(), n_draws, seed)
        loss = log_loss(chances_of(part), part["label"].map(CODE_TO_INDEX).to_numpy())
        draws.append(weights @ loss / weights.sum(axis=1))
    return pd.DataFrame({"log_loss": np.mean(draws, axis=0)})


def helps(change: pd.Series) -> bool:
    """Whether the correction is used: the whole range of the change in log loss is below zero."""
    return bool(change["high"] < 0)


def top_answers(run: pd.DataFrame) -> pd.DataFrame:
    """How sure the model was of its first answer, and whether that was right."""
    chances = chances_of(run)
    right = chances.argmax(axis=1) == run["label"].map(CODE_TO_INDEX).to_numpy()
    return pd.DataFrame({"sure": chances.max(axis=1), "right": right})


def calibration_gap(run: pd.DataFrame, parts: int = 10) -> float:
    """Mean distance between how sure the model is and how often it is right.

    The answers are sorted by confidence and cut into equally large parts.
    """
    answers = top_answers(run).sort_values("sure", kind="stable")
    cut = [answers.iloc[i] for i in np.array_split(np.arange(len(answers)), parts)]
    gaps = [abs(part["sure"].mean() - part["right"].mean()) * len(part) for part in cut]
    return float(sum(gaps) / len(answers))


def confidence_table(before: pd.DataFrame, after: pd.DataFrame) -> list[str]:
    """Markdown lines: how often the first answer is right, by how sure the model is."""
    lines = [
        "| Confidence | Answers before | Right before | Answers after | Right after |",
        "|---|---:|---:|---:|---:|",
    ]
    tables = [top_answers(before), top_answers(after)]
    for low, high in zip(BINS[:-1], BINS[1:], strict=True):
        cells = []
        for table in tables:
            inside = (table["sure"] > low) & (table["sure"] <= high)
            cells.append(f"{inside.mean():.0%}")
            cells.append(f"{table['right'][inside].mean():.0%}" if inside.any() else "-")
        name = f"up to {high:.0%}" if low == 0 else f"{low:.0%} to {high:.0%}"
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the confidence, set the cancer alarm.")
    parser.add_argument("--config", default="configs/app.yaml")
    parser.add_argument("--model", default="app", choices=("app", "earlier"))
    args = parser.parse_args(argv)

    config = load_config(args.config)
    splits = pd.read_csv(config["data"]["splits_csv"], keep_default_na=False)
    run = load_picked(config[args.model], splits)
    tested = corrected_out_of_fold(run)
    change = with_range(log_loss_draws(tested) - log_loss_draws(run)).loc["log_loss"]
    print("\n".join(confidence_table(run, tested)), end="\n\n")
    print(f"Mean gap: {calibration_gap(run):.1%} before, {calibration_gap(tested):.1%} after")
    print(
        f"Log loss: {log_loss_draws(run, 1)['log_loss'][0]:.3f} before, change "
        f"{change['value']:+.3f} ({change['low']:+.3f} to {change['high']:+.3f})"
    )
    true = run["label"].map(CODE_TO_INDEX).to_numpy()
    best = best_temperature(chances_of(run), true)
    print(f"\nBest temperature: {best:.2f}. It helps: {'yes' if helps(change) else 'no'}")
    print(f"temperature: {best if helps(change) else 1.0:.2f}")
    print(f"cancer_limit: {cancer_limit(run):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
