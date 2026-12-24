"""Decide whether the model that also learned from harmless ulcers replaces the current one.

    python -m oralcls.decision

The rules were fixed before the training. The new model replaces the current one only if all hold:

1. OralTriD, ulcers that the model has not seen: clearly fewer of them set off the cancer alarm. The
   whole 95% range of the change has to be below zero.
2. Our own photos: macro-F1 falls by no more than 2 points, and the share of the cancer photos that
   are caught at 10% false alarms by no more than 5 points.
3. BMIOCD: a cancer photo gets a higher cancer score than another photo in at least 75% of the
   cases.
4. Autooral: fewer harmless ulcers set off the alarm than with the current model, and a cancer photo
   gets a higher cancer score than a harmless ulcer at least as often.

Autooral is scored once, by both models, after the first three rules were checked.

The new model learned from photos of OralTriD, and none of them shows cancer. So it could pass the
first rule by learning that photos which look like OralTriD are never cancer. The last two rules use
photos from other places, where that would not help.

Both models raise the alarm above their own limit, and both limits are set in the same way: 10%
false alarms on our own photos, see `oralcls.confidence`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from oralcls.confidence import cancer_limit, cancer_score, chances_of
from oralcls.config import load_config
from oralcls.constants import CODE_TO_INDEX
from oralcls.evaluation import (
    STOP_BELOW,
    answer_table,
    cancer_scores,
    class_table,
    draws_of,
    load_outside,
    one_vote_each,
    percent,
)
from oralcls.metrics import score_draws, share, with_range
from oralcls.report import SCORES, load_predictions, score_table

CURRENT, NEW = "dinov2_small_tuned", "dinov2_small_ulcers"
TITLES = {CURRENT: "Current model", NEW: "New model"}
NEW_ANSWERS = "ulcers"  # the folder with the answers of the new model, laid out like its parent
F1_MAY_FALL, CANCER_MAY_FALL = 0.02, 0.05
CANCER_SCORES = {
    "auc": "Cancer ranked above the others",
    "caught": "Cancer caught",
    "false_alarms": "False alarms",
}

Answers = dict[str, pd.DataFrame]  # of both models, about the same photos
Row = tuple[str, bool]  # a line of the table of rules, and whether the rule holds


# --- the answers ------------------------------------------------------------------------------


def load_held_out(path: str | Path, extra: pd.DataFrame) -> pd.DataFrame:
    """What the models of the cross-validation say about the photos of OralTriD.

    `extra` has the folds. No model is asked about a group of photos that it learned from.
    """
    table = pd.read_csv(path, keep_default_na=False)
    table = table.merge(extra, on=["file", "kind"], how="left")
    for repeat, part in table.groupby("repeat"):
        if sorted(part["file"]) != sorted(extra["file"]):
            raise ValueError(f"Repeat {repeat}: not every extra photo is scored exactly once")
        if part["fold"].tolist() != part[f"fold_r{repeat}"].tolist():
            raise ValueError(f"Repeat {repeat}: the folds are not those of the split file")
    return table.rename(columns={"file": "path"})


def load_answers(config: dict, folder: str | Path) -> tuple[dict[str, Answers], dict[str, float]]:
    """The answers of both models for every collection that was scored, and their alarm limits."""
    folders = {CURRENT: Path(folder), NEW: Path(folder) / NEW_ANSWERS}
    splits = pd.read_csv(config["data"]["splits_csv"], keep_default_na=False)
    extra = pd.read_csv(config["extra"]["splits_csv"], keep_default_na=False)
    own = {CURRENT: load_predictions(folder, splits)[CURRENT]}
    own[NEW] = load_predictions(folders[NEW], splits, TITLES)[NEW]
    oraltrid = {
        CURRENT: load_outside(folders[CURRENT] / "outside/oraltrid.csv"),
        NEW: load_held_out(folders[NEW] / "outside/oraltrid.csv", extra),
    }
    for name, table in oraltrid.items():
        plan = extra.set_index("file").loc[table["path"], ["group_id", "visit_known"]]
        oraltrid[name] = table.assign(**{column: plan[column].to_numpy() for column in plan})
    answers = {"own": own, "oraltrid": oraltrid}
    for name in ("bmiocd", "autooral"):
        files = {n: path / "outside" / f"{name}.csv" for n, path in folders.items()}
        if all(file.exists() for file in files.values()):
            answers[name] = {n: load_outside(file) for n, file in files.items()}
    return answers, {n: round(cancer_limit(run), 4) for n, run in own.items()}


# --- the rules --------------------------------------------------------------------------------


def points(row: pd.Series) -> str:
    """A change with its 95% range, such as -30.1 points (-37.0 to -23.2)."""
    value, low, high = 100 * row[["value", "low", "high"]]
    return f"{value:+.1f} points ({low:+.1f} to {high:+.1f})"


def compare(draws: dict[str, pd.Series]) -> list[str]:
    """One score of the current model, of the new one, and the change on the same photos."""
    result = with_range(pd.DataFrame({**draws, "change": draws[NEW] - draws[CURRENT]}))
    return [*(percent(result.loc[name]) for name in TITLES), points(result.loc["change"])]


def rule(what: str, draws: dict[str, pd.Series], needed: str, holds: bool) -> Row:
    cells = [what, *compare(draws), needed, "yes" if holds else "**no**"]
    return "| " + " | ".join(cells) + " |", holds


def alarm_draws(
    answers: Answers, kind: str, limits: dict, n_draws: int, also: str | None = None
) -> dict[str, pd.Series]:
    """Share of this kind of photo that sets off the alarm of each model.

    With `also`, photos that get this class as the first answer count too.
    """
    result = {}
    for name, table in answers.items():

        def alarm(part: pd.DataFrame, weights: np.ndarray, limit: float = limits[name]) -> dict:
            hit = cancer_score(part) > limit
            if also:
                hit = hit | (chances_of(part).argmax(axis=1) == CODE_TO_INDEX[also])
            return {"alarm": share(hit, weights)}

        result[name] = draws_of(table[table["kind"] == kind], alarm, n_draws)["alarm"]
    return result


def cancer_draws(answers: Answers, limits: dict, n_draws: int) -> dict[str, pd.DataFrame]:
    """How well each model tells cancer apart on outside photos, and what its alarm does."""

    def cancer(part: pd.DataFrame) -> np.ndarray:
        return (part["kind"] == "Cancer").to_numpy()

    return {n: draws_of(t, cancer_scores(limits[n], cancer), n_draws) for n, t in answers.items()}


def check_rules(
    answers: dict[str, Answers], limits: dict[str, float], n_draws: int = 2000
) -> dict[int, list[Row]]:
    """The lines of every rule that can be checked with these answers."""

    def now(draws: dict[str, pd.Series], name: str) -> float:
        return draws[name].iloc[0]  # the first row is the data as it is

    ulcers = alarm_draws(answers["oraltrid"], "Benign ulcers", limits, n_draws)
    clearly = bool((ulcers[NEW] - ulcers[CURRENT]).iloc[1:].quantile(0.975) < 0)
    rules = {1: [rule("OralTriD: ulcers with an alarm", ulcers, "clearly fewer", clearly)]}

    own = {name: score_draws(run, n_draws) for name, run in answers["own"].items()}
    rules[2] = []
    for score, most in (("macro_f1", F1_MAY_FALL), ("cancer_recall", CANCER_MAY_FALL)):
        draws = {name: table[score] for name, table in own.items()}
        needed = f"at most {100 * most:.0f} points lower"
        holds = bool(now(draws, CURRENT) - now(draws, NEW) <= most)
        rules[2].append(rule(f"Our own photos: {SCORES[score]}", draws, needed, holds))

    if "bmiocd" in answers:
        tables = cancer_draws(answers["bmiocd"], limits, n_draws)
        draws = {name: table["auc"] for name, table in tables.items()}
        what, needed = "BMIOCD: cancer ranked above other photos", f"at least {STOP_BELOW:.0%}"
        rules[3] = [rule(what, draws, needed, bool(now(draws, NEW) >= STOP_BELOW))]

    if "autooral" in answers:
        tables = cancer_draws(answers["autooral"], limits, n_draws)
        alarm = {name: table["false_alarms"] for name, table in tables.items()}
        rank = {name: table["auc"] for name, table in tables.items()}
        fewer = bool(now(alarm, NEW) < now(alarm, CURRENT))
        as_often = bool(now(rank, NEW) >= now(rank, CURRENT))
        rules[4] = [
            rule("Autooral: harmless ulcers with an alarm", alarm, "fewer", fewer),
            rule("Autooral: cancer ranked above them", rank, "at least as often", as_often),
        ]
    return rules


def verdict(rules: dict[int, list[Row]]) -> str:
    """The decision in one sentence."""
    if broken := [f"rule {n}" for n, rows in rules.items() if not all(ok for _, ok in rows)]:
        return f"By the rules, the current model stays, because of {' and '.join(broken)}."
    if missing := [f"rule {n}" for n in (1, 2, 3, 4) if n not in rules]:
        return f"No decision yet, not checked: {' and '.join(missing)}."
    return "By the rules, the new model replaces the current one."


# --- the tables of the report -----------------------------------------------------------------


def rule_table(rules: dict[int, list[Row]]) -> list[str]:
    """Markdown lines: every rule with the scores of both models."""
    lines = [
        "| Rule | What | Current model | New model | Change | Needed | Holds |",
        "|---:|---|---:|---:|---:|---|---|",
    ]
    return lines + [f"| {number} {line}" for number, rows in rules.items() for line, _ in rows]


def alarm_table(
    answers: Answers, limits: dict[str, float], n_draws: int = 2000, also: str | None = None
) -> list[str]:
    """Markdown lines: how often each kind of outside photo sets off the alarm.

    With `also`, how often it does that or gets this class as the first answer.
    """
    lines = [
        "| Photos of | Number | Current model | New model | Change |",
        "|---|---:|---:|---:|---:|",
    ]
    for kind, photos in answers[CURRENT].groupby("kind", sort=False):
        cells = compare(alarm_draws(answers, kind, limits, n_draws, also))
        lines.append(f"| {kind} | {len(photos)} | " + " | ".join(cells) + " |")
    return lines


def people_table(
    answers: dict[str, Answers], limits: dict[str, float], n_draws: int = 2000
) -> list[str]:
    """Markdown lines: the cancer test on outside photos, with one vote per person.

    This was added after the answers were seen. It is not part of the rules.
    """
    votes = {
        title: {n: one_vote_each(table) for n, table in answers[name].items()}
        for name, title in (("bmiocd", "BMIOCD"), ("autooral", "Autooral"))
        if name in answers
    }
    if len(votes) == 2:
        votes["Both"] = {n: pd.concat([part[n] for part in votes.values()]) for n in TITLES}
    lines = [
        "| People | What | Current model | New model | Change |",
        "|---|---|---:|---:|---:|",
    ]
    for title, tables in votes.items():
        sick = int((tables[CURRENT]["kind"] == "Cancer").sum())
        people = f"{title}, {sick} with cancer and {len(tables[CURRENT]) - sick} without"
        draws = cancer_draws(tables, limits, n_draws)
        for score, what in CANCER_SCORES.items():
            cells = compare({n: table[score] for n, table in draws.items()})
            lines.append(f"| {people} | {what} | " + " | ".join(cells) + " |")
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Apply the four rules to the new model.")
    parser.add_argument("--config", default="configs/train/ulcers.yaml")
    parser.add_argument("--predictions", default="reports/predictions")
    args = parser.parse_args(argv)

    answers, limits = load_answers(load_config(args.config), args.predictions)
    rules = check_rules(answers, limits)
    print("\n".join(rule_table(rules)), end="\n\n")
    print(verdict(rules), end="\n\n")
    print("The alarm goes off above: ", end="")
    print(", ".join(f"{limits[name]:.4f} ({TITLES[name]})" for name in TITLES), end="\n\n")
    print("\n".join(score_table(answers["own"], TITLES)), end="\n\n")
    print("\n".join(class_table(answers["own"][NEW], limits[NEW])), end="\n\n")
    if "bmiocd" in answers:
        print("\n".join(people_table(answers, limits)), end="\n\n")
    known = {n: table[table["visit_known"]] for n, table in answers["oraltrid"].items()}
    print("OralTriD, only photos of which the visit is known (see oralcls.data.visits):\n")
    print("\n".join(alarm_table(known, limits)), end="\n\n")
    for collection in ("oraltrid", "autooral", "bmiocd"):
        if collection not in answers:
            continue
        print(f"{collection}:\n\n" + "\n".join(alarm_table(answers[collection], limits)))
        print("\nThe alarm, or lichen planus as the first answer:\n")
        print("\n".join(alarm_table(answers[collection], limits, also="OLP")))
        for name, table in answers[collection].items():
            print(f"\n{TITLES[name]}:\n\n" + "\n".join(answer_table(table, limits[name])))
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
