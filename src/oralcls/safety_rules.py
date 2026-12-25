"""Decide which checks the app uses, and show what it then says about every kind of photo.

    python -m oralcls.safety_rules

The rules were fixed before the test, and so were the limits of the checks, which come from other
photos (`oralcls.safety_training`). No check has learned from a photo of the test.

1. No cancer gets lost. With all checks, at least as many people with cancer are sent to a dentist
   as without them, in SMART-OM, Autooral and BMIOCD together. Without the checks, the app does that
   if the alarm goes off or if it says lichen planus. With them, also if it isn't sure.
2. Healthy mouths are noticed. For clearly more than half of the healthy people in SMART-OM, the app
   says that it sees no sore. "Clearly" means that the whole 95% range is above 50%.
3. Sores are still seen, in at least 90% of the photos of Autooral. And in SMART-OM, a sick mouth
   gets a higher score in this check than a healthy one in at least 75% of the cases.
4. Photos without a mouth are refused: at least 95% of the things, animals and faces, and at least
   90% of the close-ups of skin. But at most 2% of the real mouths are.
5. Very blurry photos are sent back: at least 95% of them, but at most 5% of the photos as they are.

A check that breaks its own rule stays out of the app: rule 4 is for the check for a mouth, rule 5
for the one for sharpness, rules 2 and 3 for the one for a sore. Then, if the first rule fails, the
check that lost the most people with cancer stays out as well.

The photos of one person share one vote, also in the rules about mouths and sharpness, because
BMIOCD has up to 19 copies of a photo. In the third rule, every photo of Autooral has one, as the
rule says.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from oralcls.confidence import chances_of
from oralcls.config import load_config
from oralcls.constants import CLASS_NAMES, CODE_TO_INDEX, MALIGNANT_INDICES
from oralcls.evaluation import load_outside, percent
from oralcls.heatmap_rules import Draws, lines_of, mean_draws, range_of, yes
from oralcls.metrics import auc, draw_people
from oralcls.report import load_picked
from oralcls.safety import CHECKS, decide, sends_to_dentist
from oralcls.safety_training import set_limits

HEALTHY_NOTICED = 0.50
SORES_SEEN, SICK_ABOVE_HEALTHY = 0.90, 0.75
THINGS_REFUSED, SKIN_REFUSED, MOUTHS_REFUSED = 0.95, 0.90, 0.02
BLURRY_REFUSED, SHARP_REFUSED = 0.95, 0.05

MOUTHS = ("smart_om", "autooral", "bmiocd")
NO_MOUTHS = ("caltech", "isic")
RULES_OF = {"mouth": (4,), "sharpness": (5,), "sore": (2, 3)}
STOPS = {"mouth": "no mouth", "sharpness": "blurry", "sore": "no sore"}
TITLES = {
    "mouth": "Is it a mouth?",
    "sharpness": "Is it sharp?",
    "sore": "Is there a sore?",
    "sure": "Is the model sure?",
}
SAYS = {
    "no mouth": "Not a mouth",
    "blurry": "Too blurry",
    "cancer": "Cancer alarm",
    "no sore": "Sees no sore",
    "not sure": "Not sure",
    "answer": "Names a disease",
}

ENDS = (  # what people get in the end, and its colour in the chart with that of the text on it
    ("Is asked for another photo", "#bdbdbd", "#191919"),
    ('"I can\'t see a sore"', "#1baf7a", "#191919"),
    ("Is sent to a dentist", "#1f6bc8", "white"),
    ("Gets the name of a disease and advice", "#eda100", "#191919"),
)

Tests = Mapping[str, pd.DataFrame]  # the answers about every collection of the test
# The rule, what it is about, the score, what is needed, and whether that holds.
Row = tuple[int, str, str, str, bool]


# --- the answers ------------------------------------------------------------------------------


def load_tests(folder: str | Path) -> dict[str, pd.DataFrame]:
    """The answers of `oralcls.safety_answers`, without photos that something has learned from.

    One mouth of BMIOCD has photos with cancer and photos without. It is left out.
    """
    tests = {name: load_outside(Path(folder) / f"{name}.csv") for name in (*MOUTHS, *NO_MOUTHS)}
    kinds = tests["bmiocd"].groupby("group_id")["kind"].transform("nunique")
    tests["bmiocd"] = tests["bmiocd"][kinds == 1]
    return tests


def add_outcomes(
    table: pd.DataFrame, limits: Mapping[str, float], cancer_limit: float
) -> pd.DataFrame:
    """What the app says with these limits, and whether it sends to a dentist, also before."""
    scores = {name: table[name].to_numpy() for name in STOPS}
    chances = chances_of(table)
    now = decide(scores, chances, limits, cancer_limit)
    before = decide(scores, chances, {}, cancer_limit)
    return table.assign(
        outcome=now,
        sent=sends_to_dentist(now, chances),
        sent_before=sends_to_dentist(before, chances),
    )


def per_person(hit: Sequence[bool], people: Sequence[str]) -> pd.Series:
    """The share of the photos of every person for which something is true."""
    return pd.Series(np.asarray(hit, dtype=float)).groupby(np.asarray(people)).mean()


def people_draws(hit: Sequence[bool], people: Sequence[str], n_draws: int = 2000) -> Draws:
    """The mean of `per_person`, for the data as it is and for each draw of people."""
    shares = per_person(hit, people)
    return mean_draws(shares, shares.index, n_draws)


# --- the rules --------------------------------------------------------------------------------


def with_cancer(tests: Tests, limits: Mapping[str, float], cancer_limit: float) -> pd.DataFrame:
    """The photos of all people with cancer, and what the app says about them."""
    parts = [tests[name] for name in MOUTHS if name in tests]
    photos = pd.concat([part[part["kind"] == "Cancer"] for part in parts])
    return add_outcomes(photos, limits, cancer_limit)


def none_lost(cancer: pd.DataFrame) -> bool:
    """The first rule."""
    now, before = (per_person(cancer[c], cancer["group_id"]).sum() for c in ("sent", "sent_before"))
    return bool(now >= before - 1e-9)


def lost_by(cancer: pd.DataFrame) -> dict[str, float]:
    """How many people with cancer every check keeps from a dentist."""
    lost = cancer["sent_before"] & ~cancer["sent"]
    return {
        check: per_person(lost & (cancer["outcome"] == stop), cancer["group_id"]).sum()
        for check, stop in STOPS.items()
    }


def sick_above_healthy(table: pd.DataFrame, n_draws: int = 2000) -> Draws:
    """How often a sick mouth gets a higher score in the check for a sore than a healthy one."""
    table = table[table["kind"].isin(["Healthy", "OPMD", "Cancer"])]
    photos = table["group_id"].map(table["group_id"].value_counts()).to_numpy()
    weights = draw_people(table["group_id"].to_numpy(), n_draws, seed=42) / photos
    return pd.Series(auc(table["sore"].to_numpy(), table["kind"].ne("Healthy").to_numpy(), weights))


def check_rules(
    tests: Tests, limits: Mapping[str, float], cancer_limit: float, n_draws: int = 2000
) -> list[Row]:
    """All rules, with all checks in use."""
    rows = []

    def add(rule: int, what: str, draws: Draws, needed: str, holds: bool) -> None:
        rows.append((rule, what, percent(range_of(draws)), needed, bool(holds)))

    cancer = with_cancer(tests, limits, cancer_limit)
    before, now = (
        people_draws(cancer[column], cancer["group_id"], n_draws)
        for column in ("sent_before", "sent")
    )
    needed = f"at least {percent(range_of(before))}, as before"
    add(1, "People with cancer sent to a dentist", now, needed, none_lost(cancer))

    healthy = tests["smart_om"][tests["smart_om"]["kind"] == "Healthy"]
    noticed = add_outcomes(healthy, limits, cancer_limit)["outcome"] == "no sore"
    draws = people_draws(noticed, healthy["group_id"], n_draws)
    clearly = range_of(draws)["low"] > HEALTHY_NOTICED
    needed = f"clearly more than {HEALTHY_NOTICED:.0%}"
    add(2, "Healthy people in SMART-OM: no sore seen", draws, needed, clearly)

    ulcers = tests["autooral"]
    draws = mean_draws(ulcers["sore"] >= limits["sore"], ulcers["group_id"], n_draws)
    seen = draws.iloc[0] >= SORES_SEEN
    add(3, "Photos of Autooral: a sore is seen", draws, f"at least {SORES_SEEN:.0%}", seen)
    draws = sick_above_healthy(tests["smart_om"], n_draws)
    above, needed = draws.iloc[0] >= SICK_ABOVE_HEALTHY, f"at least {SICK_ABOVE_HEALTHY:.0%}"
    add(3, "SMART-OM: a sick mouth scores above a healthy one", draws, needed, above)

    kinds = (
        ("caltech", "Things, animals and faces: refused", THINGS_REFUSED),
        ("isic", "Close-ups of skin: refused", SKIN_REFUSED),
    )
    for name, what, least in kinds:
        refused = tests[name]["mouth"] < limits["mouth"]
        draws = mean_draws(refused, tests[name]["group_id"], n_draws)
        add(4, what, draws, f"at least {least:.0%}", draws.iloc[0] >= least)
    mouths = pd.concat([tests[name] for name in MOUTHS])
    who = mouths["group_id"]
    draws = people_draws(mouths["mouth"] < limits["mouth"], who, n_draws)
    needed = f"at most {MOUTHS_REFUSED:.0%}"
    add(4, "Real mouths: refused", draws, needed, draws.iloc[0] <= MOUTHS_REFUSED)

    draws = people_draws(mouths["sharpness_blurred"] < limits["sharpness"], who, n_draws)
    needed = f"at least {BLURRY_REFUSED:.0%}"
    add(5, "Very blurry photos: sent back", draws, needed, draws.iloc[0] >= BLURRY_REFUSED)
    draws = people_draws(mouths["sharpness"] < limits["sharpness"], who, n_draws)
    needed = f"at most {SHARP_REFUSED:.0%}"
    add(5, "The same photos as they are: sent back", draws, needed, draws.iloc[0] <= SHARP_REFUSED)
    return rows


def keep_checks(
    rows: Sequence[Row], tests: Tests, limits: Mapping[str, float], cancer_limit: float
) -> list[str]:
    """The checks that the app may use."""
    broken = {rule for rule, *_, holds in rows if not holds}
    kept = [name for name in CHECKS if not broken & set(RULES_OF.get(name, ()))]
    while True:
        cancer = with_cancer(tests, {name: limits[name] for name in kept}, cancer_limit)
        if none_lost(cancer):
            return kept
        lost = lost_by(cancer)
        kept.remove(max(lost, key=lost.get))


# --- the tables of the report -----------------------------------------------------------------


def rule_table(rows: Sequence[Row]) -> list[str]:
    """Markdown lines: every rule and whether it holds."""
    header = ["What", "Rule", "Score", "Needed", "Holds"]
    return lines_of(header, [[what, str(n), s, need, yes(ok)] for n, what, s, need, ok in rows])


def lost_table(tests: Tests, limits: Mapping[str, float], cancer_limit: float) -> list[str]:
    """Markdown lines: which people with cancer are sent to a dentist, before and now."""
    rows = []
    for title, some in (*((name, {name: tests[name]}) for name in MOUTHS), ("all", tests)):
        table = with_cancer(some, limits, cancer_limit)
        who = table["group_id"]
        before, now = (per_person(table[c], who).sum() for c in ("sent_before", "sent"))
        lost = lost_by(table)
        won = per_person(table["sent"] & ~table["sent_before"], who).sum()
        numbers = [before, *lost.values(), won, now]
        rows.append([title, str(who.nunique()), *(f"{number:.1f}" for number in numbers)])
    header = ["People with cancer", "Number", "Sent to a dentist before"]
    header += [f'Lost by "{TITLES[check]}"' for check in STOPS]
    return lines_of([*header, "Won, because it isn't sure", "Sent with the checks"], rows)


def outcome_table(parts: Mapping[str, pd.DataFrame], says: Mapping[str, str] = SAYS) -> list[str]:
    """Markdown lines: what the app says about every kind of photo. Every person has one vote.

    `parts` has the tables of `add_outcomes`, and `says` the columns and the outcomes in them.
    """
    rows = []
    for title, table in parts.items():
        who = table["group_id"]
        cells = [f"{per_person(table['outcome'] == name, who).mean():.0%}" for name in says]
        before, now = (per_person(table[c], who).mean() for c in ("sent_before", "sent"))
        rows.append([title, str(who.nunique()), *cells, f"{before:.0%} → {now:.0%}"])
    return lines_of(["Photos of", "People", *says.values(), "Sent to a dentist"], rows)


def own_answers(learned: pd.DataFrame, run: pd.DataFrame) -> pd.DataFrame:
    """Our own photos: the scores of the checks next to the answers of the app's model.

    Both come from models that had not seen the person. The model has five answers for a photo.
    """
    scores = learned[learned["collection"] == "own"].set_index("photo")[[*STOPS]]
    return run.join(scores, on="path")


def own_table(own: pd.DataFrame) -> list[str]:
    """Markdown lines: what the app says about our own photos of every disease."""
    right = chances_of(own).argmax(axis=1) == own["label"].map(CODE_TO_INDEX).to_numpy()
    named = own["outcome"] == "answer"
    split = np.where(named & right, "right", np.where(named, "wrong", own["outcome"]))
    own = own.assign(outcome=split)
    says = {name: title for name, title in SAYS.items() if name != "answer"}
    says |= {"right": "Names the right disease", "wrong": "Names a wrong one"}
    parts = {name: own[own["label"] == name] for name in CLASS_NAMES}
    return outcome_table({**parts, "all": own}, says)


def learned_table(learned: pd.DataFrame, limits: Mapping[str, float]) -> list[str]:
    """Markdown lines: how the checks do on the photos that they could learn from.

    Every score comes from checks that had not seen the person.
    """
    rows = []
    for (name, kind), table in learned.groupby(["collection", "kind"], sort=False):
        cells = [f"{(table['mouth'] < limits['mouth']).mean():.0%}"]
        for column, check in (
            ("mouth_elsewhere", "mouth"),
            ("sharpness", "sharpness"),
            ("sore", "sore"),
        ):
            known = table[column].notna().all()
            cells.append(f"{(table[column] < limits[check]).mean():.0%}" if known else "")
        rows.append([f"{name}: {kind}", str(len(table)), *cells])
    header = ["Photos of", "Number", "Not a mouth", "The same, if only others are known"]
    return lines_of([*header, "Too blurry", "No sore"], rows)


def smart_om_table(photos: pd.DataFrame, limit: float, cancer_limit: float) -> list[str]:
    """Markdown lines: for every kind of mouth in SMART-OM, how often the alarm goes off, and how
    often the check sees no sore, whatever the alarm says."""
    alarm = chances_of(photos)[:, list(MALIGNANT_INDICES)].sum(axis=1) > cancer_limit
    photos, rows = photos.assign(alarm=alarm, unseen=photos["sore"] < limit), []
    for kind in ("Healthy", "Variation", "OPMD", "Cancer"):
        some = photos[photos["kind"] == kind]
        who = some["group_id"]
        cells = [percent(range_of(people_draws(some[c], who))) for c in ("alarm", "unseen")]
        rows.append([kind, str(who.nunique()), *cells])
    return lines_of(["SMART-OM", "People", "Cancer alarm", "The check sees no sore"], rows)


def sore_table(ulcers: pd.DataFrame, limit: float) -> list[str]:
    """Markdown lines: whether the check sees the ulcers of Autooral, and where it sees them."""
    rows = []
    for kind, table in [*ulcers.groupby("kind"), ("all", ulcers)]:
        who = table["group_id"]
        draws = [mean_draws(v, who) for v in (table["sore"] >= limit, table["on_sore"])]
        cells = [percent(range_of(d)) for d in draws]
        rows.append([kind, str(len(table)), *cells, f"{table['covered'].mean():.0%}"])
    header = ["Photos of", "Number", "A sore is seen", "The best piece is on it"]
    return lines_of([*header, "A random piece would be"], rows)


def ends(table: pd.DataFrame) -> list[float]:
    """How many percent of the people get each of `ENDS`. `table` comes from `add_outcomes`."""
    said, sent = table["outcome"], table["sent"]
    again, unseen = said.isin(["no mouth", "blurry"]), said == "no sore"
    hits = (again, unseen, sent, ~(again | unseen | sent))
    return [100 * per_person(hit, table["group_id"]).mean() for hit in hits]


def chart_parts(
    tests: Tests, choices: Mapping[str, Mapping[str, float]], cancer_limit: float
) -> dict[str, dict[str, list[float]]]:
    """For every kind of photo in the chart: what people get with each choice of checks.

    `choices` has the limits of the checks in use, under the name of the choice.
    """
    smart_om, autooral = tests["smart_om"], tests["autooral"]
    kinds = {
        "Healthy mouths ({} people, SMART-OM)": smart_om[smart_om["kind"] == "Healthy"],
        "Harmless ulcers ({} people, Autooral)": autooral[autooral["kind"] != "Cancer"],
        "Spots that can turn into cancer ({} people, SMART-OM)": smart_om[
            smart_om["kind"] == "OPMD"
        ],
        "Cancer ({} people, all three collections)": with_cancer(tests, {}, cancer_limit),
        "Things, animals and faces ({} kinds, Caltech-101)": tests["caltech"],
        "Close-ups of skin ({} people, ISIC)": tests["isic"],
    }
    return {
        title.format(table["group_id"].nunique()): {
            name: ends(add_outcomes(table, limits, cancer_limit))
            for name, limits in choices.items()
        }
        for title, table in kinds.items()
    }


def draw(parts: Mapping[str, Mapping[str, list[float]]], out: str | Path) -> Path:
    """A chart of `chart_parts`, with a bar for every choice of checks."""
    from matplotlib.figure import Figure

    rows = max(len(bars) for bars in parts.values()) + 1.4  # one more for the title and a gap
    size = (9, 0.6 + 0.25 * rows * len(parts))
    figure = Figure(figsize=size, dpi=160, facecolor="white", layout="constrained")
    axis, places, y = figure.subplots(), {}, 0.0
    for number, (title, bars) in enumerate(parts.items()):
        axis.text(0, y, title, color="#191919", fontsize=9, fontweight="bold", va="center")
        for i, (choice, shares) in enumerate(bars.items(), start=1):
            left, places[y + i] = 0.0, choice
            for (name, colour, ink), wide in zip(ENDS, shares, strict=True):
                label = name if number == 0 and i == 1 else None
                look = {"color": colour, "edgecolor": "white", "linewidth": 1.5}
                axis.barh(y + i, wide, 0.9, left, label=label, **look)
                if wide >= 4:
                    middle = {"ha": "center", "va": "center_baseline", "fontsize": 8.5}
                    axis.text(left + wide / 2, y + i, f"{wide:.0f}%", color=ink, **middle)
                left += wide
        y += rows
    axis.set_yticks(list(places), places.values())
    axis.set_ylim(y - 0.7, -0.6)  # the first kind at the top
    axis.set_xlim(0, 100)
    axis.set_xticks([])
    axis.tick_params(length=0, labelcolor="#191919", labelsize=9)
    axis.spines[:].set_visible(False)
    figure.legend(loc="outside upper left", ncols=2, frameon=False, fontsize=9)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Apply the five rules to the checks of the app.")
    parser.add_argument("--config", default="configs/safety.yaml")
    parser.add_argument("--predictions", default="reports/predictions/safety")
    parser.add_argument("--chart", default=None, help="also draw what the app says, to this file")
    args = parser.parse_args(argv)

    config, folder = load_config(args.config), Path(args.predictions)
    app, options = config["app"], config["safety"]
    splits = pd.read_csv(config["data"]["splits_csv"], keep_default_na=False)
    learned, run = pd.read_csv(folder / "learned.csv"), load_picked(app, splits)
    limits, alarm = set_limits(learned, run, options["share"]), app["cancer_limit"]
    print("The limits, from photos that are not in the test:")
    print(", ".join(f"{name} {limit:g}" for name, limit in limits.items()), end="\n\n")
    print("\n".join(learned_table(learned, limits)), end="\n\n")

    tests = load_tests(folder)
    rows = check_rules(tests, limits, alarm)
    print("\n".join(rule_table(rows)), end="\n\n")
    kept = keep_checks(rows, tests, limits, alarm)
    print("By the rules, the app asks: " + " ".join(TITLES[name] for name in kept), end="\n\n")
    print("\n".join(lost_table(tests, limits, alarm)), end="\n\n")
    print("\n".join(smart_om_table(tests["smart_om"], limits["sore"], alarm)), end="\n\n")
    print("\n".join(sore_table(tests["autooral"], limits["sore"])), end="\n\n")

    used = {name: limits[name] for name in kept}
    for heading, some in (("now", used), ("would say with all four checks", limits)):
        parts = {}
        for name, table in tests.items():
            title = {**config["outside"], **options["collections"]}[name]["title"]
            table = add_outcomes(table, some, alarm)
            parts |= {f"{title}: {kind}": part for kind, part in table.groupby("kind")}
        print(f"What the app says {heading}:" if some is used else f"What it {heading}:")
        print("\n" + "\n".join(outcome_table(parts)), end="\n\n")
    own = add_outcomes(own_answers(learned, run), used, alarm)
    print("Our own photos, now:\n\n" + "\n".join(own_table(own)), end="\n\n")
    if args.chart:
        choices = {"before": {}, "now": used, "with all four checks": limits}
        print(f"chart written to {draw(chart_parts(tests, choices, alarm), args.chart)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
