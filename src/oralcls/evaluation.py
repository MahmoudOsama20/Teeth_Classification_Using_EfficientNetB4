"""Turn the saved answers of the picked model into the tables of `reports/evaluation.md`.

    python -m oralcls.evaluation

This is the model that Phase 3 picked. Since Phase 5 the app uses another one, see
`oralcls.decision`.

1. Every class on our own photos, from the cross-validation.
2. The same photos made worse, see `oralcls.data.changes`.
3. Photos from other sources, see `oralcls.outside`. Photos that are also in our collection don't
   count.

How far the confidence can be trusted is in `oralcls.confidence`.

The rule for the app was fixed before any outside photo was opened: if a cancer photo of BMIOCD gets
a higher cancer score than another photo of BMIOCD in less than 75% of the cases, the app waits.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from oralcls.confidence import cancer_score, chances_of, is_cancer
from oralcls.config import load_config
from oralcls.constants import CLASS_NAMES, CODE_TO_INDEX
from oralcls.data.changes import CHANGES, KINDS, STRENGTHS
from oralcls.metrics import (
    PROBABILITY_COLUMNS,
    auc,
    confusion,
    draw_people,
    score_draws,
    share,
    with_range,
)
from oralcls.report import load_predictions

STOP_BELOW = 0.75
COLLECTIONS = ("bmiocd", "oraltrid")  # the outside photos of this report
CANCER_TEST = "bmiocd"  # its kind of photo with cancer has to be called `Cancer`


def percent(row: pd.Series) -> str:
    """A score with its 95% range, such as 70% (67 to 74)."""
    value, low, high = (100 * row[["value", "low", "high"]]).round().astype(int)
    return f"{value}% ({low} to {high})"


def draws_of(
    run: pd.DataFrame, scores: Callable[[pd.DataFrame, np.ndarray], dict], n_draws: int = 2000
) -> pd.DataFrame:
    """Scores for the data as it is (row 0) and for each draw of people, averaged over repeats.

    `scores` gets the photos of one repeat and the weights of the draws.
    """
    results = []
    for _, part in run.sort_values(["repeat", "path"]).groupby("repeat"):
        weights = draw_people(part["group_id"].to_numpy(), n_draws, seed=42)
        results.append(pd.DataFrame(scores(part, weights)))
    return sum(results) / len(results)


# --- our own photos ---------------------------------------------------------------------------


def class_table(run: pd.DataFrame, limit: float, n_draws: int = 2000) -> list[str]:
    """Markdown lines: how good the model is at every class, and how often it raises the alarm."""

    def scores(part: pd.DataFrame, weights: np.ndarray) -> dict:
        true, chances = part["label"].map(CODE_TO_INDEX).to_numpy(), chances_of(part)
        cells = confusion(true, chances.argmax(axis=1), weights)
        alarm = cancer_score(part) > limit
        table = {}
        for i, name in enumerate(CLASS_NAMES):
            right, labelled, said = cells[:, i, i], cells[:, i].sum(axis=1), cells[:, :, i].sum(1)
            table[name, "found"] = right / labelled
            table[name, "right"] = right / np.maximum(said, 1e-9)
            table[name, "f1"] = 2 * right / (labelled + said)
            table[name, "auc"] = auc(chances[:, i], true == i, weights)
            table[name, "alarm"] = share(alarm[true == i], weights[:, true == i])
        return table

    result = with_range(draws_of(run, scores, n_draws))
    photos = run.groupby("label")["path"].nunique()
    titles = {
        "found": "Found",
        "right": "Right when it says so",
        "f1": "F1",
        "auc": "Ranked above other photos",
        "alarm": "Cancer alarm",
    }
    lines = [
        "| Class | Photos | " + " | ".join(titles.values()) + " |",
        "|---|---:|" + "---:|" * len(titles),
    ]
    for name in CLASS_NAMES:
        cells = [percent(result.loc[(name, score)]) for score in titles]
        lines.append(f"| {name} | {photos[name]} | " + " | ".join(cells) + " |")
    return lines


def changed_table(
    run: pd.DataFrame, changed: dict[str, pd.DataFrame], n_draws: int = 2000
) -> list[str]:
    """Markdown lines: what is lost if the same photos are made worse, for the same models."""
    before = score_draws(run, n_draws)
    lines = [
        "| Photos | Macro-F1, mild | Lost | Macro-F1, strong | Lost |",
        "|---|---:|---:|---:|---:|",
        f"| As they are | {percent(with_range(before).loc['macro_f1'])} | | | |",
    ]
    for kind, title in KINDS.items():
        cells = []
        for strength in STRENGTHS:
            after = score_draws(changed[f"{kind}_{strength}"], n_draws)
            lost = 100 * with_range(before - after).loc["macro_f1"]
            cells.append(percent(with_range(after).loc["macro_f1"]))
            cells.append(f"{lost['value']:.1f} points ({lost['low']:.1f} to {lost['high']:.1f})")
        lines.append(f"| {title} | " + " | ".join(cells) + " |")
    return lines


# --- photos from other sources ----------------------------------------------------------------


def load_outside(path: str | Path) -> pd.DataFrame:
    """The answers for one collection, without photos that are also in our own collection."""
    table = pd.read_csv(path, keep_default_na=False)
    table = table[table["twin"] == ""]
    return table.rename(columns={"file": "path"}).assign(repeat=0)


def one_vote_each(outside: pd.DataFrame) -> pd.DataFrame:
    """One row per mouth, with the mean answer of all photos and copies that show it.

    A mouth whose photos have different labels is left out.
    """
    clear = outside.groupby("group_id")["kind"].transform("nunique") == 1
    photos = outside[clear].groupby(["group_id", "kind"], as_index=False)
    photos = photos[list(PROBABILITY_COLUMNS)].mean()
    return photos.assign(path=photos["group_id"], repeat=0)


def cancer_scores(limit: float, cancer: Callable[[pd.DataFrame], np.ndarray]) -> Callable:
    """How well cancer is told apart, and what the alarm does. `cancer` marks the cancer photos."""

    def scores(part: pd.DataFrame, weights: np.ndarray) -> dict:
        score, positive = cancer_score(part), cancer(part)
        alarm = score > limit
        return {
            "auc": auc(score, positive, weights),
            "caught": share(alarm[positive], weights[:, positive]),
            "false_alarms": share(alarm[~positive], weights[:, ~positive]),
        }

    return scores


def cancer_table(
    run: pd.DataFrame, outside: pd.DataFrame, title: str, limit: float, n_draws: int = 2000
) -> tuple[list[str], float]:
    """Markdown lines: the cancer test on our own and on outside photos. Also the outside AUC."""
    own = draws_of(run, cancer_scores(limit, is_cancer), n_draws)
    labelled = cancer_scores(limit, lambda part: (part["kind"] == "Cancer").to_numpy())
    other = draws_of(outside, labelled, n_draws)
    lines = [
        "| Photos | Cancer ranked above other photos | Cancer caught | False alarms |",
        "|---|---:|---:|---:|",
    ]
    for name, draws in (("Our own", own), (title, other)):
        result = with_range(draws)
        cells = [percent(result.loc[score]) for score in ("auc", "caught", "false_alarms")]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines, float(other["auc"][0])


def goes_on(outside_auc: float) -> bool:
    """The rule that was fixed before the test."""
    return outside_auc >= STOP_BELOW


def answer_table(outside: pd.DataFrame, limit: float) -> list[str]:
    """Markdown lines: the first answers for every kind of photo, in percent, and the alarms."""
    best = np.array(CLASS_NAMES)[chances_of(outside).argmax(axis=1)]
    lines = [
        "| Photos of | Number | " + " | ".join(CLASS_NAMES) + " | Cancer alarm |",
        "|---|---:|" + "---:|" * (len(CLASS_NAMES) + 1),
    ]
    alarm = cancer_score(outside) > limit
    for kind in outside["kind"].unique():
        here = (outside["kind"] == kind).to_numpy()
        shares = [f"{(best[here] == name).mean():.0%}" for name in CLASS_NAMES]
        photos = outside["path"][here].nunique()  # with several models, a photo has several rows
        lines.append(
            f"| {kind} | {photos} | " + " | ".join(shares) + f" | {alarm[here].mean():.0%} |"
        )
    return lines


def right_answer_table(
    run: pd.DataFrame, outside: pd.DataFrame, answers: dict[str, str], n_draws: int = 2000
) -> list[str]:
    """Markdown lines: how often the first answer is right, on outside photos and on our own.

    `answers` names the class that a kind of outside photo should get.
    """
    lines = [
        "| Outside photos of | Right answer | Mean confidence | Right | Right on our own photos |",
        "|---|---|---:|---:|---:|",
    ]
    for kind, name in answers.items():

        def right(part: pd.DataFrame, weights: np.ndarray, name: str = name) -> dict:
            return {"right": share(chances_of(part).argmax(1) == CODE_TO_INDEX[name], weights)}

        cells = [
            percent(with_range(draws_of(photos, right, n_draws)).loc["right"])
            for photos in (outside[outside["kind"] == kind], run[run["label"] == name])
        ]
        sure = chances_of(outside[outside["kind"] == kind]).max(axis=1).mean()
        lines.append(f"| {kind} | {name} | {sure:.0%} | " + " | ".join(cells) + " |")
    return lines


# --- all tables -------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print the tables of the evaluation report.")
    parser.add_argument("--config", default="configs/outside.yaml")
    parser.add_argument("--predictions", default="reports/predictions")
    args = parser.parse_args(argv)

    config, folder = load_config(args.config), Path(args.predictions)
    app = config["earlier"]
    splits = pd.read_csv(config["data"]["splits_csv"], keep_default_na=False)
    run = load_predictions(folder, splits)[app["picked"]]
    lines = class_table(run, app["cancer_limit"])
    print("Every class on our own photos:\n\n" + "\n".join(lines))

    if (folder / "changed").is_dir():
        titles = {name: name for name in (app["picked"], *CHANGES)}
        changed = load_predictions(folder / "changed", splits, titles)
        print(
            "\nPhotos made worse:\n\n"
            + "\n".join(changed_table(changed.pop(app["picked"]), changed))
        )
    for name in COLLECTIONS:
        collection = config["outside"][name]
        file, title = folder / "outside" / f"{name}.csv", collection["title"]
        if not file.exists():
            continue
        outside = load_outside(file)
        if name == CANCER_TEST:
            table, outside_auc = cancer_table(run, outside, title, app["cancer_limit"])
            each = f"{title}, one vote per mouth"
            table += cancer_table(run, one_vote_each(outside), each, app["cancer_limit"])[0][-1:]
            print(f"\nCancer in {title}:\n\n" + "\n".join(table))
            print(f"\nBy the rule, the app {'goes on' if goes_on(outside_auc) else 'waits'}.")
        if answers := collection.get("right_answers"):
            print(f"\n{title}:\n\n" + "\n".join(right_answer_table(run, outside, answers)))
        print("\n" + "\n".join(answer_table(outside, app["cancer_limit"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
