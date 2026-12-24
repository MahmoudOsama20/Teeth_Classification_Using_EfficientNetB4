"""Turn the saved predictions into the tables of the reports.

    python -m oralcls.report

This prints the tables of `reports/baseline.md`. `oralcls.compare` does the same for the models of
Phase 3. Both read the CSV files in `reports/predictions/`. Before anything is scored, the
predictions are checked against `splits/splits.csv`: a run on the new folds has to hold every photo
once per repeat, in the fold where its person was kept out of the training, and with the right
label.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from oralcls.config import load_config
from oralcls.constants import CLASS_NAMES
from oralcls.metrics import PROBABILITY_COLUMNS, score_draws, with_range

# Runs in the order of each report. Runs with random labels come last.
BASELINE = {
    "old_split": "Small CNN, v1 recipe, old folders (leaks)",
    "leak_removed": "Small CNN, v1 recipe, new folds",
    "new_recipe": "Small CNN, new recipe, new folds",
    "dinov2": "DINOv2 with a simple classifier, new folds",
    "shuffled_labels": "Small CNN, random labels",
    "dinov2_shuffled": "DINOv2, random labels",
}
MODELS = {
    "dinov2": "DINOv2 small, frozen (current)",
    "dinov2_small_tuned": "DINOv2 small, fine-tuned",
    "convnext_tiny_tuned": "ConvNeXt-Tiny, fine-tuned",
    "efficientnet_b0_tuned": "EfficientNet-B0, fine-tuned",
    "dinov2_base": "DINOv2 base, frozen",
    "average": "Average of DINOv2 small, fine-tuned, and DINOv2 base, frozen",
    "dinov2_small_tuned_shuffled": "DINOv2 small, fine-tuned, random labels",
    "dinov2_base_shuffled": "DINOv2 base, frozen, random labels",
}
OLD_FOLDERS = "old_split"
RANDOM_LABELS = (
    "shuffled_labels",
    "dinov2_shuffled",
    "dinov2_small_tuned_shuffled",
    "dinov2_base_shuffled",
)
SCORES = {
    "macro_f1": "Macro-F1",
    "balanced_accuracy": "Balanced accuracy",
    "accuracy": "Accuracy",
    "macro_f1_merged": "Macro-F1, one cancer class",
    "cancer_recall": "Cancer caught at 10% false alarms",
}


def check_run(name: str, run: pd.DataFrame, splits: pd.DataFrame) -> None:
    """Raise an error if a run did not score the right photos in the right folds."""
    if name == OLD_FOLDERS:
        expected = splits[splits["path"].str.startswith("Testing/")]
    else:
        expected = splits[splits["use_for_scoring"]]
    expected = expected.set_index("path")
    for repeat, part in run.groupby("repeat"):
        if sorted(part["path"]) != sorted(expected.index):
            raise ValueError(f"{name}, repeat {repeat}: not every photo is scored exactly once")
        truth = expected.loc[part["path"]]
        if name == OLD_FOLDERS:
            continue
        if truth[f"fold_r{repeat}"].tolist() != part["fold"].tolist():
            raise ValueError(f"{name}, repeat {repeat}: the folds are not those of the split file")
        if name not in RANDOM_LABELS and truth["label"].tolist() != part["label"].tolist():
            raise ValueError(f"{name}, repeat {repeat}: the labels are not those of the split file")


def load_predictions(
    folder: str | Path, splits: pd.DataFrame, titles: dict[str, str] | None = None
) -> dict[str, pd.DataFrame]:
    """The checked predictions of every run, with the person that each photo shows.

    Only runs with a title are accepted, by default those of the baseline and the model report.
    """
    files = sorted(Path(folder).glob("*.csv"))
    if not files:
        raise ValueError(f"No predictions in {folder}")
    table = pd.concat([pd.read_csv(f, keep_default_na=False) for f in files], ignore_index=True)
    known = titles or BASELINE | MODELS
    if unknown := set(table["run"]) - set(known):
        raise ValueError(f"Runs without a title: {sorted(unknown)}")
    table = table.merge(splits[["path", "group_id", "is_original"]], on="path", how="left")
    runs = {name: table[table["run"] == name] for name in known if (table["run"] == name).any()}
    for name, run in runs.items():
        check_run(name, run, splits)
    return runs


def load_picked(model: dict, splits: pd.DataFrame) -> pd.DataFrame:
    """The same for one model of `configs/app.yaml`, which names its folder and its run."""
    titles = BASELINE | MODELS | {model["picked"]: "The model of the app"}
    return load_predictions(model["predictions"], splits, titles)[model["picked"]]


def score_table(
    runs: dict[str, pd.DataFrame], titles: dict[str, str], n_draws: int = 2000
) -> list[str]:
    """Markdown lines: one row per run, every score with its 95% range."""
    lines = [
        "| Run | " + " | ".join(SCORES.values()) + " |",
        "|---|" + "---:|" * len(SCORES),
    ]
    for name, run in runs.items():
        scores = (100 * with_range(score_draws(run, n_draws))).round().astype(int)
        cells = [f"{s.value}% ({s.low} to {s.high})" for s in scores.loc[list(SCORES)].itertuples()]
        lines.append(f"| {titles[name]} | " + " | ".join(cells) + " |")
    return lines


def confusion_table(run: pd.DataFrame) -> list[str]:
    """Markdown lines: where the photos of every class (row) went, in percent of the class."""
    best = run[list(PROBABILITY_COLUMNS)].to_numpy().argmax(axis=1)
    predicted = pd.Series(best, index=run.index).map(dict(enumerate(CLASS_NAMES)))
    share = pd.crosstab(run["label"], predicted, normalize="index")
    share = share.reindex(index=list(CLASS_NAMES), columns=list(CLASS_NAMES), fill_value=0)
    lines = [
        "| Real class | " + " | ".join(CLASS_NAMES) + " |",
        "|---|" + "---:|" * len(CLASS_NAMES),
    ]
    for name, row in (100 * share).round().astype(int).iterrows():
        cells = [f"**{v}%**" if c == name else f"{v}%" for c, v in row.items()]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print the tables of the baseline report.")
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--predictions", default="reports/predictions")
    args = parser.parse_args(argv)

    data = load_config(args.config)["data"]
    splits = pd.read_csv(data["splits_csv"], keep_default_na=False)
    everything = load_predictions(args.predictions, splits)
    runs = {name: everything[name] for name in BASELINE if name in everything}
    print("\n".join(score_table(runs, BASELINE)))
    for name, run in runs.items():
        if name not in RANDOM_LABELS:
            print(f"\n{BASELINE[name]}:\n\n" + "\n".join(confusion_table(run)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
