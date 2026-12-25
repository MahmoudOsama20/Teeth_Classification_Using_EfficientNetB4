"""Decide how the app makes its heatmap, and whether its model looks at the sore.

    python -m oralcls.heatmap_rules

The rules were fixed before the tests of `oralcls.heatmap_answers`. "Clearly" means that the whole
95% range is on one side.

1. The heatmap shows what the model learned. If the numbers of the network are shuffled, it has to
   become another one: the rank correlation of the two is weaker than 0.5, plus or minus.
2. The heatmap points at what matters in this photo. Without its hottest fifth the model gets
   clearly less sure of the answer than without the hottest fifth of another person's heatmap.
3. The sore counts. The place of a sore is left out in two photos, one with the sore and one without
   a sore there. The answer has to change more where the sore is: clearly more often than by chance,
   and not clearly less often than with the earlier model.

The app uses a way to make a heatmap only if it passes the first two rules. If both ways pass, the
one with the bigger effect in the second rule wins. Without a clear difference it is the patch map,
because it is free. If none passes, there is no heatmap. If the third rule fails, the app goes back
to the earlier model.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from oralcls.confidence import cancer_score, chances_of
from oralcls.config import load_config
from oralcls.constants import CLASS_INFO, CODE_TO_INDEX
from oralcls.evaluation import load_outside, one_vote_each, percent
from oralcls.metrics import draw_people, share, with_range

TOO_SIMILAR, CHANCE = 0.5, 0.5
TITLES = {"patch_map": "Patch map", "grad_cam": "Grad-CAM", "hiding": "Hiding parts (yardstick)"}
FAST = ("patch_map", "grad_cam")  # the ways that the app could use
SECOND = "second answer"

Draws = pd.Series  # one score for the data as it is (first) and for every draw of people


# --- scores -----------------------------------------------------------------------------------


def mean_draws(values: np.ndarray, people: np.ndarray, n_draws: int = 2000) -> Draws:
    """The mean over the photos, for the data as it is and for each draw of people."""
    weights = draw_people(np.asarray(people), n_draws, seed=42)
    return pd.Series(share(np.asarray(values, dtype=float), weights))


def range_of(draws: Draws) -> pd.Series:
    """The value and its 95% range."""
    return with_range(pd.DataFrame({"score": draws})).loc["score"]


def similar(tests: pd.DataFrame, way: str, n_draws: int = 2000) -> dict[str, Draws]:
    """How strongly a heatmap agrees with the one of a shuffled network, and with the one for the
    second answer. Without the sign: a map upside down still shows the same things."""
    table = tests[tests["way"] == way]
    result = {}
    for name, rows in table.groupby(table["compared"] == SECOND):
        strength = rows["agreement"] if name else rows["agreement"].abs()
        photos = strength.groupby(rows["photo"]).mean()
        result[SECOND if name else "shuffled"] = mean_draws(photos, photos.index, n_draws)
    return result


def effect(fifths: pd.DataFrame, way: str, n_draws: int = 2000) -> Draws:
    """How much surer the model is without the hottest fifth of others than without the own one."""
    rows = fifths[fifths["way"] == way].sort_values("photo")
    return mean_draws(rows["others"] - rows["own"], rows["photo"], n_draws)


def sore_counts(pairs: pd.DataFrame, people: pd.Series, n_draws: int = 2000) -> Draws:
    """Share of the pairs in which the answers change more where the sore is.

    Each of the two places is left out once with the sore in it and once without. Each of the two
    photos loses its own sore once and an empty place once. So neither the place nor the photo can
    explain a difference. A pair counts as often as both of its people are drawn.
    """
    pairs = pairs.sort_values(["a", "b"])
    photos = sorted(set(pairs["a"]) | set(pairs["b"]))
    weights = draw_people(people.loc[photos].to_numpy(), n_draws, seed=42)
    at = {photo: i for i, photo in enumerate(photos)}
    weights = weights[:, pairs["a"].map(at)] * weights[:, pairs["b"].map(at)]
    more = (pairs["a_with"] + pairs["b_with"] - pairs["a_free"] - pairs["b_free"]).to_numpy()
    return pd.Series(share((more > 0) + 0.5 * (more == 0), weights))


# --- the rules --------------------------------------------------------------------------------


def passes(agreement: Draws, gain: Draws) -> tuple[bool, bool]:
    """The first two rules for one way to make a heatmap."""
    return bool(agreement.iloc[0] < TOO_SIMILAR), bool(range_of(gain)["low"] > 0)


def pick_way(good: dict[str, bool], effects: dict[str, Draws]) -> str | None:
    """The way that the app uses, or None."""
    if not all(good.values()):
        return next((way for way in FAST if good[way]), None)
    clearly = range_of(effects["grad_cam"] - effects["patch_map"])["low"] > 0
    return "grad_cam" if clearly else "patch_map"


def sore_rule(new: Draws, earlier: Draws) -> bool:
    """The third rule."""
    return bool(range_of(new)["low"] > CHANCE and range_of(new - earlier)["high"] >= 0)


def cancer_mouths(earlier: pd.DataFrame, new: pd.DataFrame, config: dict) -> pd.DataFrame:
    """The mouths with cancer of BMIOCD: which alarm goes off, and what the new model says first.

    Like in Phase 5, all photos of a mouth have one vote together.
    """
    votes = {}
    for name, table in (("earlier", earlier), ("app", new)):
        vote = one_vote_each(table)
        votes[name] = vote[vote["kind"] == "Cancer"].set_index("group_id")
    result = pd.DataFrame(
        {
            f"alarm_{name}": cancer_score(vote) > config[name]["cancer_limit"]
            for name, vote in votes.items()
        },
        index=votes["app"].index,
    )
    return result.assign(first_answer=chances_of(votes["app"]).argmax(axis=1)).reset_index()


# --- the tables of the report -----------------------------------------------------------------


def plain(draws: Draws) -> str:
    """A score between 0 and 1 with its 95% range, such as 0.12 (0.10 to 0.15)."""
    row = range_of(draws)
    return f"{row['value']:.2f} ({row['low']:.2f} to {row['high']:.2f})"


def in_points(draws: Draws) -> str:
    """A difference with its 95% range, such as +12.1 points (+8.0 to +16.4)."""
    value, low, high = 100 * range_of(draws)[["value", "low", "high"]]
    return f"{value:+.1f} points ({low:+.1f} to {high:+.1f})"


def yes(holds: bool) -> str:
    return "yes" if holds else "**no**"


def lines_of(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    """Markdown lines of a table. The first column holds words, the others numbers."""
    align = "|---|" + "---:|" * (len(header) - 1)
    return ["| " + " | ".join(header) + " |", align] + ["| " + " | ".join(r) + " |" for r in rows]


def heatmap_table(
    fifths: pd.DataFrame, shuffled: pd.DataFrame, n_draws: int = 2000
) -> tuple[list[str], str | None]:
    """Markdown lines: the first two rules for every way. Also the way that the app uses."""
    good, rows = {}, []
    effects = {way: effect(fifths, way, n_draws) for way in TITLES}
    for way in FAST:
        agreement = similar(shuffled, way, n_draws)["shuffled"]
        first, second = passes(agreement, effects[way])
        good[way] = first and second
        rows.append(
            [TITLES[way], plain(agreement), yes(first), in_points(effects[way]), yes(second)]
        )
    rows.append([TITLES["hiding"], "", "", in_points(effects["hiding"]), ""])
    header = ["Heatmap", "Agrees with a shuffled network", "Rule 1", "Effect", "Rule 2"]
    return lines_of(header, rows), pick_way(good, effects)


def fifth_table(fifths: pd.DataFrame, n_draws: int = 2000) -> list[str]:
    """Markdown lines: how sure the model is of its answer, as it is and without a fifth."""
    rows = []
    for way, title in TITLES.items():
        table = fifths[fifths["way"] == way].sort_values("photo")
        cells = [
            percent(range_of(mean_draws(table[column], table["photo"], n_draws)))
            for column in ("sure", "own", "others", "random")
        ]
        rows.append([title, *cells])
    header = [
        "Heatmap",
        "As it is",
        "Without its hottest fifth",
        "Without that of another person",
        "Without a random fifth",
    ]
    return lines_of(header, rows)


def sore_table(
    pairs: pd.DataFrame, people: pd.Series, runs: dict[str, str], n_draws: int = 2000
) -> tuple[list[str], bool]:
    """Markdown lines: the third rule. Also whether it holds. `runs` names both models."""
    draws = {
        name: sore_counts(pairs[pairs["run"] == run], people, n_draws) for name, run in runs.items()
    }
    holds = sore_rule(draws["app"], draws["earlier"])
    cells = [percent(range_of(draws[name])) for name in ("earlier", "app")]
    row = ["The answers change more where the sore is", *cells]
    header = ["In how many pairs of photos", "Earlier model", "New model", "Change", "Rule 3"]
    return lines_of(header, [[*row, in_points(draws["app"] - draws["earlier"]), yes(holds)]]), holds


def change_table(pairs: pd.DataFrame, people: pd.Series, runs: dict[str, str]) -> list[str]:
    """Markdown lines: how much the seven percentages change on average, by what is left out."""
    rows = []
    for name, title in (("earlier", "Earlier model"), ("app", "New model")):
        table = pairs[pairs["run"] == runs[name]]
        photos = {}
        for what in ("with", "free"):
            both = [table[["a", f"a_{what}"]], table[["b", f"b_{what}"]]]
            long = pd.concat([part.set_axis(["photo", "change"], axis=1) for part in both])
            photos[what] = long.groupby("photo")["change"].mean()
        cells = [percent(range_of(mean_draws(v, people.loc[v.index]))) for v in photos.values()]
        rows.append([title, *cells])
    return lines_of(["Model", "Without the sore", "Without the same place, no sore there"], rows)


def point_table(points: pd.DataFrame, people: pd.Series, runs: dict[str, str]) -> list[str]:
    """Markdown lines: how often the hottest piece of a photo is on the sore."""
    rows = []
    for name, model in (("earlier", "earlier model"), ("app", "new model")):
        for way in FAST:
            table = points[(points["run"] == runs[name]) & (points["way"] == way)]
            who = people.loc[table["photo"]]
            cells = [percent(range_of(mean_draws(table[c], who))) for c in ("own", "others")]
            rows.append([f"{TITLES[way]}, {model}", *cells])
    return lines_of(["Heatmap", "Hottest piece on the sore", "That of another person"], rows)


def point_table_by_answer(points: pd.DataFrame, saved: pd.DataFrame, limit: float) -> list[str]:
    """Markdown lines: the same for one model and one heatmap, by what the model says.

    `saved` has the answers of the model, and `limit` is that of its cancer alarm.
    """
    names = {"CaS": "Canker sores", "OLP": "Lichen planus"}
    first = [names.get(CLASS_INFO[i].code, "Something else") for i in chances_of(saved).argmax(1)]
    said = pd.Series(np.where(cancer_score(saved) > limit, "Cancer (alarm)", first), saved["path"])
    people, rows = saved.set_index("path")["group_id"], []
    for title in ("Cancer (alarm)", *names.values(), "Something else"):
        table = points[points["photo"].map(said) == title]
        if len(table):
            who = people.loc[table["photo"]]
            cells = [percent(range_of(mean_draws(table[c], who))) for c in ("own", "others")]
            rows.append([title, str(len(table)), *cells])
    header = ["The model says", "Photos", "Hottest piece on the sore", "That of another person"]
    return lines_of(header, rows)


def hidden_sore_table(
    answers: pd.DataFrame, groups: pd.Series, runs: dict[str, str], limits: dict[str, float]
) -> list[str]:
    """Markdown lines: what the models say about photos with and without the sore."""
    rows = []
    for kind, photos in answers.groupby("kind"):
        for name, title in (("earlier", "Earlier"), ("app", "New")):
            table = photos[photos["run"] == runs[name]]
            if table.empty:  # the new model learned from these photos
                continue
            parts = [
                table[table["sore"] == sore].set_index("file") for sore in ("there", "left out")
            ]
            seen, left = parts[0], parts[1].loc[parts[0].index]
            who = groups.loc[seen.index]
            planus = [chances_of(t).argmax(axis=1) == CODE_TO_INDEX["OLP"] for t in (seen, left)]
            same = chances_of(seen).argmax(axis=1) == chances_of(left).argmax(axis=1)
            alarm = [cancer_score(t) > limits[name] for t in (seen, left)]
            cells = [percent(range_of(mean_draws(v, who))) for v in (*planus, same, *alarm)]
            rows.append([f"{kind} ({len(seen)})", title, *cells])
    header = [
        "Photos of",
        "Model",
        "Called lichen planus",
        "Without the sore",
        "Same first answer without it",
        "Cancer alarm",
        "Without the sore",
    ]
    return lines_of(header, rows)


def mouth_table(same: pd.DataFrame, mouths: pd.DataFrame) -> list[str]:
    """Markdown lines: whether the new model uses the place where the earlier one sees cancer."""
    per_mouth = same.groupby("group_id")[["same_place", "sure", "without", "without_others"]].mean()
    table = mouths.set_index("group_id").join(per_mouth)
    kinds = {
        "Both raise the alarm": table["alarm_earlier"] & table["alarm_app"],
        "Only the earlier model does": table["alarm_earlier"] & ~table["alarm_app"],
        "Only the new model does": ~table["alarm_earlier"] & table["alarm_app"],
        "None does": ~table["alarm_earlier"] & ~table["alarm_app"],
    }
    rows = []

    def add(title: str, number: str, part: pd.DataFrame) -> None:
        said = {
            "cancer" if m.alarm_app else CLASS_INFO[m.first_answer].in_a_sentence
            for m in part.itertuples()
        }
        columns = ("same_place", "sure", "without", "without_others")
        rows.append(
            [title, number, ", ".join(sorted(said)), *(f"{part[c].mean():.0%}" for c in columns)]
        )

    for title, chosen in kinds.items():
        if chosen.any():
            add(title, str(chosen.sum()), table[chosen])
    for i, (_, mouth) in enumerate(table[kinds["Only the earlier model does"]].iterrows(), start=1):
        add(f"Lost mouth {i}", "1", mouth.to_frame().T.infer_objects())
    header = [
        "Mouths with cancer",
        "Number",
        "The new model says",
        "Hottest fifth in common",
        "Sure of it",
        "Without the place where the earlier model sees cancer",
        "Without that place of other mouths",
    ]
    return lines_of(header, rows)


def draw(fifths: pd.DataFrame, out: str | Path) -> Path:
    """A chart: how sure the model still is without the hottest fifth of its own and other maps."""
    from matplotlib.figure import Figure

    figure = Figure(figsize=(9, 3.4), dpi=160, facecolor="white", layout="constrained")
    axis = figure.subplots()
    series = (("own", "o", "#257de0", "Without the hottest fifth"),)
    series += (("others", "s", "#666666", "Without the hottest fifth of another person's heatmap"),)
    for y, way in enumerate(TITLES):
        table = fifths[fifths["way"] == way]
        for column, marker, colour, label in series:
            row = 100 * range_of(mean_draws(table[column], table["photo"]))
            axis.hlines(y, row["low"], row["high"], color=colour, linewidth=2)
            title = label if y == 0 else None
            axis.plot(row["value"], y, marker, color=colour, markersize=9, label=title)
            axis.annotate(
                f"{row['value']:.0f}%",
                (row["value"], y),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                color="#191919",
                fontsize=9,
            )
    one = fifths[fifths["way"] == "hiding"]
    lines = (("sure", "The whole photo"), ("random", "Without a random fifth"))
    for (column, label), side in zip(lines, ("left", "right"), strict=True):
        x = 100 * one[column].mean()
        axis.axvline(x, color="#999999", linewidth=1, linestyle=":")
        text = f" {label}: {x:.0f}% "
        axis.text(x, len(TITLES) - 0.45, text, ha=side, color="#666666", fontsize=9)
    axis.set_yticks(range(len(TITLES)), TITLES.values())
    axis.set_ylim(len(TITLES) - 0.35, -0.6)  # the first way at the top
    axis.set_xlabel("How sure the model is of its answer (mean, 95% range)", color="#191919")
    axis.xaxis.set_major_formatter("{x:.0f}%")
    axis.tick_params(length=0, labelcolor="#191919", labelsize=9)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color("#cccccc")
    figure.legend(loc="outside upper left", ncols=2, frameon=False, fontsize=9)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out)
    return out


# --- all together -----------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Apply the three rules for the heatmaps.")
    parser.add_argument("--config", default="configs/heatmap.yaml")
    parser.add_argument("--predictions", default="reports/predictions/heatmaps")
    parser.add_argument("--chart", default=None, help="also draw the second rule, to this file")
    args = parser.parse_args(argv)

    config, folder = load_config(args.config), Path(args.predictions)
    tests = {file.stem: pd.read_csv(file) for file in sorted(folder.glob("*.csv"))}
    models = ("earlier", "app")
    runs = {name: config[name]["picked"] for name in models}
    limits = {name: config[name]["cancer_limit"] for name in models}
    saved = {
        c: {n: load_outside(Path(config[n]["predictions"]) / f"outside/{c}.csv") for n in models}
        for c in ("autooral", "bmiocd")
    }
    people = saved["autooral"]["app"].set_index("path")["group_id"]

    if {"fifths", "shuffled"} <= set(tests):
        table, way = heatmap_table(tests["fifths"], tests["shuffled"])
        print("\n".join(table), end="\n\n")
        print(f"By the rules, the app uses: {TITLES[way] if way else 'no heatmap'}.\n")
        both = [effect(tests["fifths"], way) for way in FAST]
        print(f"Grad-CAM has {in_points(both[1] - both[0])} more effect than the patch map.\n")
        print("\n".join(fifth_table(tests["fifths"])), end="\n\n")
        for way in FAST:
            second = plain(similar(tests["shuffled"], way)[SECOND])
            print(f"{TITLES[way]}: agrees with the one for the second answer by {second}")
    if args.chart:
        print(f"chart written to {draw(tests['fifths'], args.chart)}")
    if "places" in tests:
        table, holds = sore_table(tests["places"], people, runs)
        pairs = tests["places"][["a", "b"]].drop_duplicates()
        used = len(set(pairs["a"]) | set(pairs["b"]))
        print(f"\n{len(pairs)} pairs of {used} of the {len(people)} photos of Autooral:\n")
        print("\n".join(table), end="\n\n")
        print(f"By the rules, the {'new' if holds else 'earlier'} model is used.\n")
        print("\n".join(change_table(tests["places"], people, runs)))
    if "points" in tests:
        points = tests["points"]
        print("\n" + "\n".join(point_table(points, people, runs)))
        chosen = (points["run"] == runs["app"]) & (points["way"] == config["app"]["heatmap"])
        if chosen.any():
            answers = saved["autooral"]["app"]
            table = point_table_by_answer(points[chosen], answers, limits["app"])
            print("\n" + "\n".join(table))
    if {"autooral", "oraltrid"} <= set(tests):
        splits = pd.read_csv(config["heatmap"]["oraltrid"]["list"], keep_default_na=False)
        groups = pd.concat([people, splits.set_index("file")["group_id"]])
        kinds = "OralTriD: " + tests["oraltrid"]["kind"].str.lower()
        both = [
            tests["autooral"].assign(kind="Autooral: all"),
            tests["oraltrid"].assign(kind=kinds),
        ]
        print("\n" + "\n".join(hidden_sore_table(pd.concat(both), groups, runs, limits)))
    if "bmiocd" in tests:
        mouths = cancer_mouths(saved["bmiocd"]["earlier"], saved["bmiocd"]["app"], config)
        print("\n" + "\n".join(mouth_table(tests["bmiocd"], mouths)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
