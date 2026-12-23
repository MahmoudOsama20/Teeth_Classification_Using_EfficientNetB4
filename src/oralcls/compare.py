"""Compare the Phase 3 models with the current one, and pick one for the app.

    python -m oralcls.compare

The rule was fixed before any of these models was scored:

1. The current model stays, unless another one beats it: on the same photos, the whole 95% range of
   the difference in macro-F1 has to be above zero.
2. If several do, the highest macro-F1 wins. If others are within 2 points of it, the smallest of
   them wins.

The best of several models looks a little better than it is, because luck helps to pick it. So the
rule is also applied once for every fold, without the photos of that fold, and the model that it
picks is scored on that fold. That way, luck with a photo can't help the model that is scored on it.
"""

from __future__ import annotations

import argparse
from collections import Counter

import pandas as pd

from oralcls.config import load_config
from oralcls.metrics import PROBABILITY_COLUMNS, score_draws, with_range
from oralcls.report import MODELS, RANDOM_LABELS, confusion_table, load_predictions, score_table

CURRENT = "dinov2"
AVERAGE = "average"
AVERAGE_OF = ("dinov2_small_tuned", "dinov2_base")
CLOSE = 0.02  # models within 2 points of the best count as equally good

# Millions of weights, without the last layer.
SIZES = {
    "dinov2": 21.7,
    "efficientnet_b0_tuned": 4.0,
    "dinov2_small_tuned": 21.7,
    "convnext_tiny_tuned": 27.8,
    "dinov2_base": 85.8,
    "average": 107.4,
}


def average(first: pd.DataFrame, second: pd.DataFrame) -> pd.DataFrame:
    """A run with the mean of the probabilities of two runs, photo by photo."""
    keys, numbers = ["repeat", "fold", "path"], list(PROBABILITY_COLUMNS)
    first, second = first.sort_values(keys), second.sort_values(keys)
    if first[keys].to_numpy().tolist() != second[keys].to_numpy().tolist():
        raise ValueError("The two runs did not score the same photos in the same folds")
    mean = (first[numbers].to_numpy() + second[numbers].to_numpy()) / 2
    return first.assign(run=AVERAGE, **dict(zip(numbers, mean.T, strict=True)))


def pick(runs: dict[str, pd.DataFrame], n_draws: int = 2000) -> str:
    """The name of the model that the rule picks."""
    f1 = {name: score_draws(run, n_draws)["macro_f1"] for name, run in runs.items()}
    gain = {name: draws - f1[CURRENT] for name, draws in f1.items() if name != CURRENT}
    better = [name for name, draws in gain.items() if draws.iloc[1:].quantile(0.025) > 0]
    if not better:
        return CURRENT
    best = max(f1[name].iloc[0] for name in better)
    return min((n for n in better if best - f1[n].iloc[0] <= CLOSE), key=SIZES.__getitem__)


def pick_for_every_fold(
    runs: dict[str, pd.DataFrame], n_draws: int = 2000
) -> tuple[pd.DataFrame, Counter]:
    """Predictions of the models that the rule picks without the scored fold, and what it picked."""
    parts, picked = [], Counter()
    for (repeat, fold), scored in runs[CURRENT].groupby(["repeat", "fold"]):
        rest = {name: run[~run["path"].isin(scored["path"])] for name, run in runs.items()}
        winner = pick(rest, n_draws)
        picked[winner] += 1
        run = runs[winner]
        parts.append(run[(run["repeat"] == repeat) & (run["fold"] == fold)])
    return pd.concat(parts), picked


def gain_table(runs: dict[str, pd.DataFrame], n_draws: int = 2000) -> list[str]:
    """Markdown lines: every model against the current one, on the same photos."""
    current = score_draws(runs[CURRENT], n_draws)
    lines = [
        "| Model | Million weights | Macro-F1 against the current model | Beats it |",
        "|---|---:|---:|---|",
    ]
    for name, run in runs.items():
        if name == CURRENT:
            continue
        gain = 100 * with_range(score_draws(run, n_draws) - current).loc["macro_f1"]
        cell = f"{gain['value']:+.1f} points ({gain['low']:+.1f} to {gain['high']:+.1f})"
        beats = "yes" if gain["low"] > 0 else "no"
        lines.append(f"| {MODELS[name]} | {SIZES[name]:.0f} | {cell} | {beats} |")
    return lines


def candidates(runs: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """The current model, the new ones and the average, in the order of the report."""
    runs = {**runs, AVERAGE: average(*(runs[name] for name in AVERAGE_OF))}
    return {name: runs[name] for name in MODELS if name not in RANDOM_LABELS}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare the models and pick one.")
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--predictions", default="reports/predictions")
    args = parser.parse_args(argv)

    data = load_config(args.config)["data"]
    splits = pd.read_csv(data["splits_csv"], keep_default_na=False)
    everything = load_predictions(args.predictions, splits)
    runs = candidates(everything)
    alarms = {n: everything[n] for n in MODELS if n in RANDOM_LABELS and n in everything}
    print("\n".join(score_table(runs | alarms, MODELS)), end="\n\n")
    print("\n".join(gain_table(runs)), end="\n\n")

    winner = pick(runs)
    print(f"The rule picks: {MODELS[winner]}", end="\n\n")
    honest, picked = pick_for_every_fold(runs)
    score = (100 * with_range(score_draws(honest)).loc["macro_f1"]).round(1)
    print(
        f"Picked without the scored fold: macro-F1 {score['value']}% "
        f"({score['low']} to {score['high']})"
    )
    for name, times in picked.most_common():
        print(f"  {MODELS[name]}: {times} of {picked.total()} folds")
    print(f"\n{MODELS[winner]}:\n\n" + "\n".join(confusion_table(runs[winner])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
