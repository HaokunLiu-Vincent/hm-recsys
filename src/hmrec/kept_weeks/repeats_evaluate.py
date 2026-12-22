"""What R12's repeats change on V4, and decision 4 (v2-s6-m3, part C3; the part `evaluate`).

For every variant that has V4's lists, against V4's record:

    repeats_values.csv     seq_dot (correlation, mean and largest difference), the panel (its pairs
                           kept, its recall at 300), both arms' scores on the rows both panels hold,
                           the five orders' MAP@12, and the share of buyers whose Top-12 is the
                           record's, in order and as a set
    repeats_spread.csv     per order: the MAP@12 of the updates made as today, their spread relative
                           to the record, beside the LightGBM arm's seed noise (pooled over V1-V4,
                           what decision 4's 0.5% goes by, and on V4 alone, both from the same three
                           seeds of configs/v2/rank.lock.yaml)
    repeats_decision.csv   decision 4 of the user's task of 2026-12-22: its three conditions, and
                           whether all hold

A part of this kind measures: nothing is selected from it but the setting decision 4 names, and the
part ends without an error whichever way the conditions fall (if one does not hold, v2-s6-m3 stops
and asks). V4's label sets are read here once, recorded first.

One of the package's two modules that import a metric (the other: repeats_compare). It imports
neither torch nor lightgbm.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

from hmrec.csv_records import read_rows
from hmrec.final_test.predictions import ORDERS, order_folder
from hmrec.kept_weeks.answers import repeats_answers
from hmrec.kept_weeks.history_context import write_once
from hmrec.kept_weeks.repeats_compare import KEYS, SCORE, order_sums, recorded_sums
from hmrec.kept_weeks.repeats_context import RepeatRun
from hmrec.kept_weeks.repeats_job import (
    EVALUATE_PART,
    TENSOR_COLUMNS,
    TRAINED,
    update_row,
    with_checkpoint,
)
from hmrec.kept_weeks.repeats_settings import AS_TODAY, DETERMINISTIC, DecisionRule
from hmrec.logging_utils import get_logger
from hmrec.preranking.answers import WeekAnswers
from hmrec.ranking.baselines import slice_labels
from hmrec.tick_v2.compare import NO, YES
from hmrec.tick_v2.compare_k import Correlation, top12_agreement
from hmrec.tick_v2.read_once import read_columns
from hmrec.tick_v2.recall_sums import stage_sums

LOGGER = get_logger("kept_weeks.repeats_evaluate")

SEQ_DOT, MAP = "seq_dot", "map_at_12"
RECORD = "record"
READERS = 4  # files read at a time; the result does not depend on it
VALUES_COLUMNS = ("variant", "update", "measure", "name", "value")
SPREAD_COLUMNS = (
    "order", "record", "lowest", "highest", "mean", "spread_relative", "largest_change_relative",
    "seed_spread_pooled", "seed_spread_week",
)  # fmt: skip
DECISION_COLUMNS = ("condition", "rule", "measured", "holds")


# ---------------------------------------------------------------- the measures


def column_agreement(mine: pl.DataFrame, theirs: pl.DataFrame, column: str) -> dict[str, float]:
    """How one column of two runs agrees on the rows both hold.

    Args:
        mine: query_id, article_idx, the column: one run's rows.
        theirs: The record's rows.
        column: The column compared; a missing value is NaN.

    Returns:
        "correlation", "mean_abs_relative" (mean |a - b| / mean |b|), "largest_abs", "rows" (both
        present) and "missing_in_one" (a value one run has and the other has not).
    """
    if mine.select(KEYS).equals(theirs.select(KEYS)):
        a, b = mine[column].to_numpy(), theirs[column].to_numpy()
    else:
        both = theirs.join(mine, on=KEYS, how="inner", suffix="_mine")
        a, b = both[f"{column}_mine"].to_numpy(), both[column].to_numpy()
    running = Correlation()
    running.add(a, b)
    correlation, mean_abs = running.values()
    gaps = np.abs(a.astype(np.float64) - b.astype(np.float64))
    present = gaps[~np.isnan(gaps)]
    return {"correlation": correlation, "mean_abs_relative": mean_abs,
            "largest_abs": float(present.max()) if present.size else float("nan"),
            "rows": float(running.n), "missing_in_one": float(running.mismatched)}  # fmt: skip


def panel_values(mine: pl.DataFrame, theirs: pl.DataFrame, answers: WeekAnswers) -> (
    dict[str, float]
):  # fmt: skip
    """The share of the record's panel pairs kept, and the panel's recall at 300 by query."""
    kept = theirs.join(mine, on=KEYS, how="semi").height
    sums = stage_sums(mine, answers.labels)
    return {"pairs_kept": kept / max(theirs.height, 1),
            "recall_300": sums["recall_sum"] / sums["queries"]}  # fmt: skip


def map_values(sums: Mapping[str, tuple[float, int]]) -> dict[str, float]:
    """Order -> MAP@12: the AP@12 sum over the buyers."""
    return {order: total / count for order, (total, count) in sums.items()}


@dataclass(frozen=True)
class RecordTables:
    """V4's record, read once: the table's seq_dot, the panel's pairs, both arms' scores."""

    dots: pl.DataFrame
    panel: pl.DataFrame
    scores: Mapping[str, pl.DataFrame]


ARM_FOLDERS = {"lightgbm": "final_test/lgb_scores", "dcnv2": "final_test/dcn_scores"}


def read_tables(folder_of: Any, week: str) -> RecordTables:
    """The compared tables of one run (folder_of: a key below its state -> the folder)."""
    return RecordTables(
        dots=read_columns(folder_of(f"prerank/{week}/table"), [*KEYS, SEQ_DOT], READERS),
        panel=read_columns(folder_of(f"prerank_search/m0-panels/{week}"), KEYS, READERS),
        scores={arm: read_columns(folder_of(f"{folder}/{week}"), [*KEYS, SCORE], READERS)
                for arm, folder in ARM_FOLDERS.items()},
    )  # fmt: skip


def named(measure: str, values: Mapping[str, float]) -> dict[tuple[str, str], float]:
    """Give (measure, name) -> value from name -> value."""
    return {(measure, name): value for name, value in values.items()}


def variant_values(
    run: RepeatRun, variant: str, record: RecordTables, answers: WeekAnswers
) -> dict[tuple[str, str], float]:
    """(measure, name) -> value of one variant (see the module docstring)."""
    view, week = run.views[variant], run.settings.week
    mine = read_tables(lambda key: view.paths.state_root / key, week)
    values = named(SEQ_DOT, column_agreement(mine.dots, record.dots, SEQ_DOT))
    values |= named("panel", panel_values(mine.panel, record.panel, answers))
    for arm, frame in mine.scores.items():
        values |= named(f"score:{arm}", column_agreement(frame, record.scores[arm], SCORE))
    for order in ORDERS:
        columns = [*KEYS, "rank"]
        theirs = run.record_folder(f"final_test/top12-{order}/{week}")
        agreement = top12_agreement(
            read_columns(order_folder(view, order, week), columns, READERS),
            read_columns(theirs, columns, READERS),
        )
        buyers = max(agreement.queries, 1)
        values |= {("identical_in_order", order): agreement.in_order / buyers,
                   ("identical_as_sets", order): agreement.as_sets / buyers,
                   ("mean_shared_articles", order): agreement.mean_shared}  # fmt: skip
    labels = slice_labels(answers, week, "all")
    return values | named(MAP, map_values(order_sums(run, view, labels)))


# ---------------------------------------------------------------- the spread and the decision


def seed_spreads(lock: Mapping[str, Any], week_position: int) -> tuple[float, float]:
    """The LightGBM arm's seed spread: (pooled over V1-V4, on one week), relative to seed 42.

    Both are (highest - lowest) / seed 42's over the same three seeds of the lock's evidence.
    """
    arm = lock["measured"]["lightgbm"]
    of_week = [float(arm[name]["weeks"][week_position])
               for name in arm if name != "spread"]  # fmt: skip
    served = float(arm["S2-f1"]["weeks"][week_position])
    return float(arm["spread"]["relative"]), (max(of_week) - min(of_week)) / served


def spread_rows(
    maps: Mapping[str, Mapping[str, float]], record: Mapping[str, float],
    seeds: tuple[float, float],
) -> list[dict[str, str]]:  # fmt: skip
    """repeats_spread.csv from the MAP@12 of the updates made as today (variant -> order -> MAP)."""
    rows = []
    for order, reference in record.items():
        values = [of_variant[order] for of_variant in maps.values()]
        change = max(abs(value / reference - 1.0) for value in values)
        numbers = (reference, min(values), max(values), sum(values) / len(values),
                   (max(values) - min(values)) / reference, change, *seeds)  # fmt: skip
        texts = [order, *(repr(number) for number in numbers)]
        rows.append(dict(zip(SPREAD_COLUMNS, texts, strict=True)))
    return rows


def tensors_condition(run: RepeatRun, updates: Mapping[str, Mapping[str, str]]) -> (
    tuple[str, bool]
):  # fmt: skip
    """The two deterministic checkpoints' tensors are all equal: (what was measured, holds)."""
    first, second = run.settings.updated(DETERMINISTIC)
    refused = [name for name in (first, second) if updates[name]["outcome"] != TRAINED]
    if refused:
        return f"torch refused {refused}: {updates[refused[0]]['message']}", False
    rows = [row for row in read_rows(run.table_file("tensors"), TENSOR_COLUMNS)
            if (row["first"], row["second"]) == (first, second)]  # fmt: skip
    if len(rows) != 1:
        raise ValueError(f"repeats_tensors.csv holds {len(rows)} rows of {first} against {second}")
    row = rows[0]
    measured = (f"{row['equal']} of {row['total']} tensors equal; largest difference "
                f"{row['largest_difference']}")  # fmt: skip
    return measured, row["equal"] == row["total"]


def time_condition(
    updates: Mapping[str, Mapping[str, str]], names: tuple[Sequence[str], Sequence[str]],
    rule: DecisionRule,
) -> tuple[str, bool]:  # fmt: skip
    """The slower deterministic update against the mean of those made as today, on both clocks.

    Args:
        updates: Variant -> its update's row.
        names: (the variants made as today, the deterministic ones).
        rule: Decision 4's rule.
    """
    as_today, deterministic = names
    if any(updates[name]["outcome"] != TRAINED for name in deterministic):
        return "a deterministic update was refused", False
    ratios = {}
    for clock in ("seconds", "fit_seconds"):
        today = sum(float(updates[name][clock]) for name in as_today) / len(as_today)
        slower = max(float(updates[name][clock]) for name in deterministic)
        ratios[clock] = (slower / today, slower, today)
    measured = "; ".join(f"{clock}: {slower:.2f} s against {today:.2f} s, ratio {ratio!r}"
                         for clock, (ratio, slower, today) in ratios.items())  # fmt: skip
    return measured, all(ratio <= rule.max_time_ratio for ratio, _, _ in ratios.values())


def map_condition(mine: float | None, record: float, rule: DecisionRule) -> tuple[str, bool]:
    """The served order's MAP@12 with the deterministic update against the record's."""
    if mine is None:
        return "no lists: the deterministic update was refused", False
    change = mine / record - 1.0
    return f"{mine!r} against {record!r}: {change!r}", change >= -rule.max_relative_loss


def decision_rows(
    conditions: Mapping[str, tuple[str, bool]], rule: DecisionRule
) -> list[dict[str, str]]:
    """repeats_decision.csv: the three conditions, then whether all hold."""
    rules = {
        "tensors": "the two deterministic runs give equal tensors",
        "time": f"at most {rule.max_time_ratio!r} times the update made as today, on both clocks",
        "map": f"the {rule.order}'s MAP@12 at most {rule.max_relative_loss!r} below the record",
    }
    rows = [{"condition": name, "rule": rules[name], "measured": conditions[name][0],
             "holds": YES if conditions[name][1] else NO} for name in rules]  # fmt: skip
    adopted = all(holds for _, holds in conditions.values())
    rows.append({"condition": "adopted", "rule": "all three hold; otherwise stop and ask",
                 "measured": "", "holds": YES if adopted else NO})  # fmt: skip
    return rows


# ---------------------------------------------------------------- the part


def value_row(variant: str, update: str, key: tuple[str, str], value: float) -> dict[str, str]:
    """One row of repeats_values.csv."""
    return dict(zip(VALUES_COLUMNS, (variant, update, *key, repr(value)), strict=True))


def write_decision(
    run: RepeatRun, maps: Mapping[str, Mapping[str, float]], record: Mapping[str, float]
) -> None:
    """repeats_spread.csv and repeats_decision.csv."""
    settings = run.settings
    as_today, deterministic = settings.updated(AS_TODAY), settings.updated(DETERMINISTIC)
    updates = {name: update_row(run, name) for name in (*as_today, *deterministic)}
    any_view = run.views[settings.control]
    position = [fold.name for fold in run.manifest.folds if fold.phase == "V"].index(settings.week)
    seeds = seed_spreads(any_view.lock, position)
    today_maps = {name: maps[name] for name in as_today}
    write_once(run.table_file("spread"), SPREAD_COLUMNS, spread_rows(today_maps, record, seeds))
    rule = settings.decision
    served = maps.get(deterministic[0], {}).get(rule.order)
    conditions = {
        "tensors": tensors_condition(run, updates),
        "time": time_condition(updates, (as_today, deterministic), rule),
        "map": map_condition(served, record[rule.order], rule),
    }
    rows = decision_rows(conditions, rule)
    write_once(run.table_file("decision"), DECISION_COLUMNS, rows)
    for row in rows:
        LOGGER.info("decision 4, %s: %s (%s)", row["condition"], row["holds"], row["measured"])


def run_evaluate(run: RepeatRun, _: str) -> None:
    """The three tables of the module docstring."""
    settings, week = run.settings, run.settings.week
    names = [name for name in with_checkpoint(run, tuple(settings.variants))
             if settings.variants[name].has_week and name != settings.control]  # fmt: skip
    answers = repeats_answers(run.own, week, EVALUATE_PART)
    record = read_tables(run.record_folder, week)
    record_maps = map_values(recorded_sums(run))
    rows = [value_row(RECORD, "", (MAP, order), value)
            for order, value in record_maps.items()]  # fmt: skip
    maps: dict[str, dict[str, float]] = {}
    for name in names:
        values = variant_values(run, name, record, answers)
        maps[name] = {order: values[MAP, order] for order in ORDERS}
        rows += [value_row(name, settings.variants[name].update, key, value)
                 for key, value in values.items()]  # fmt: skip
        LOGGER.info("%s: MAP@12 %s", name, maps[name])
    write_once(run.table_file("values"), VALUES_COLUMNS, rows)
    write_decision(run, maps, record_maps)
