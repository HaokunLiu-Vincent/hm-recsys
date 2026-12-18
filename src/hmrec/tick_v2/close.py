"""The close half's evaluation, c2-evaluate (docs/mlops_v2.md §4.2); c3-samples is close_samples.

The tick at anchor a closes the week before it, whose release lies in the previous release's work
state ("prev"). Both tasks read that week's label sets through stage 6's door
(hmrec.tick_v2.answers), each read recorded first. On a state's first tick there is nothing to
close: the tasks record that and end.

    c2-evaluate  MAP@12 of each order the release made (blend, lightgbm, dcnv2, prerank, rrf) on
                 the three slices, and the union's and the panel's recall, by the code and the
                 definitions of stage 5's evaluation (hmrec.final_test.evaluate, as rewritten for
                 a door of its own by hmrec.depth_followup.evaluate): ranking.baselines' ap_sum
                 and slice_labels, the stage sums of the union at depth 800 and of the panel.
                 The rows have the columns of stage 5's result table (week, kind, name, slice,
                 count, total, value). They verify the pipeline; they are not a new evaluation.
    c3-samples   the closed week's pre-ranker and ranker samples by the locks' sampling (seed 42,
                 40 negatives), from the closed week's table and wide table, into the closing
                 tick's work state: v2-s5-m2's samples-T4 (hmrec.kaggle.samples), unchanged, on
                 the door of stage 6. In buyers mode the closed week's tables hold its buyers, so
                 no row is moved; full-customer mode first moves the buyers' rows from the shards
                 into the closing tick's work state (hmrec.tick_v2.buyers_view, §7, v2-s6-m2), and
                 c2-evaluate then reads that buyers' view, so it runs after c3-samples.

This module imports neither torch nor lightgbm.
"""

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from hmrec.eval.hit_value import hit_value
from hmrec.final_test.context import week_view
from hmrec.paths import RecallDiagnosisPaths
from hmrec.preranking.answers import WeekAnswers
from hmrec.preranking.columns import QUERY_ID
from hmrec.preranking.context import PrerankRun
from hmrec.preranking.samples import label_flags
from hmrec.r6_search.records import verified_folder
from hmrec.ranking.baselines import ap_sum, slice_labels
from hmrec.ranking.columns import ARTICLE_IDX
from hmrec.ranking.context import RankingRun
from hmrec.ranking.steps import PANELS_RUN
from hmrec.recall_search.measure import WeekLabels
from hmrec.tick_v2.answers import closed_purchase_values, closed_week_answers
from hmrec.tick_v2.view import PREV, TickView
from hmrec.union_search.pairs import LABEL_KEY_BITS
from hmrec.union_search.parts import part_files

K = 12
ORDERS = ("blend", "lightgbm", "dcnv2", "prerank", "rrf")
SLICES = ("all", "new_article", "no_history")
KEYS = [QUERY_ID, ARTICLE_IDX]
TABLE = "table"
VALUE_COLUMNS = ("week", "kind", "name", "slice", "count", "total", "value")


def closed_week(view: TickView) -> str:
    """The week the tick closes: its window's last week."""
    return view.settings.windows[view.tick.week][-1]


def closed_state(view: TickView) -> RecallDiagnosisPaths:
    """The previous release's work state (the closed week's release)."""
    return view.state(PREV)


def closed_view(view: TickView) -> tuple[RankingRun, PrerankRun]:
    """Stage 4's and stage 3's contexts of the closed week, reading the previous work state."""
    week = closed_week(view)
    ranking, prerank = week_view(view, week)
    closed = closed_state(view)
    stage3 = replace(ranking.stage3, candidates=closed)
    return replace(ranking, stage3=stage3), replace(prerank, paths=closed, candidates=closed)


# ---------------------------------------------------------------- c2-evaluate


def evaluated_state(view: TickView, full: bool) -> RecallDiagnosisPaths:
    """Where c2-evaluate reads the closed week.

    The previous release's work state (buyers mode), or the buyers' view c3-samples moved into
    this tick's work state (full-customer mode).
    """
    return view.paths if full else closed_state(view)


def read_parts(folder: Path, columns: list[str]) -> pl.DataFrame:
    """Every part of a committed folder (checked against its record), concatenated."""
    return pl.concat(
        [pl.read_parquet(path, columns=columns) for path in part_files(verified_folder(folder))]
    )


def ratio(numerator: float, denominator: float) -> float:
    """Numerator / denominator, NaN when the denominator is 0."""
    return numerator / denominator if denominator else float("nan")


def stage_sums(keys: pl.DataFrame, labels: WeekLabels) -> dict[str, float]:
    """The sums of a pair set (the union at depth 800, or the panel), as stage 5's evaluation."""
    query_ids = keys[QUERY_ID].to_numpy()
    hit = label_flags(query_ids, keys[ARTICLE_IDX].to_numpy(), labels)
    rows = np.searchsorted(labels.query_ids, query_ids[hit])
    weights = 1.0 / labels.labels_per_query.astype(np.float64)[rows]
    articles = keys[ARTICLE_IDX].to_numpy()[hit].astype(np.int64)
    pair_keys = (query_ids[hit].astype(np.int64) << LABEL_KEY_BITS) | articles
    found = np.searchsorted(labels.label_keys, pair_keys)
    no_history = labels.no_history[rows]
    return {
        "queries": float(labels.query_ids.size),
        "recall_sum": float(weights.sum()),
        "new_hits": float(labels.new_article[found].sum()),
        "new_labels": float(labels.new_article.sum()),
        "nohist_recall_sum": float(weights[no_history].sum()),
        "nohist_queries": float(labels.no_history.sum()),
    }


def stage_values(union: dict[str, float], panel: dict[str, float]) -> dict[str, dict[str, float]]:
    """Each stage's value by slice: recall and no-history pooled by query, new-article by label."""

    def by_slice(sums: dict[str, float]) -> dict[str, float]:
        return {
            "all": ratio(sums["recall_sum"], sums["queries"]),
            "new_article": ratio(sums["new_hits"], sums["new_labels"]),
            "no_history": ratio(sums["nohist_recall_sum"], sums["nohist_queries"]),
        }

    union_values, panel_values = by_slice(union), by_slice(panel)
    retention = {name: ratio(panel_values[name], union_values[name]) for name in SLICES}
    return {
        "union_recall_800": union_values,
        "panel_recall_300": panel_values,
        "retention": retention,
    }


def value_row(
    week: str, key: tuple[str, str, str], numbers: tuple[float, float, float]
) -> dict[str, str]:
    """One row with stage 5's columns. key: (kind, name, slice); numbers: (count, total, value)."""
    kind, name, slice_name = key
    count, total, value = numbers
    return {
        "week": week,
        "kind": kind,
        "name": name,
        "slice": slice_name,
        "count": repr(count),
        "total": repr(total),
        "value": repr(value),
    }


def order_rows(
    week: str, closed: RecallDiagnosisPaths, answers: WeekAnswers
) -> list[dict[str, str]]:
    """MAP@12 of each order of the closed week's release on the three slices."""
    rows = []
    for order in ORDERS:
        folder = order_folder(closed, order, week)
        if folder is None:
            continue  # a degraded release made only the LightGBM order (docs/mlops_v2.md §10)
        top = read_parts(folder, [*KEYS, "rank"])
        for name in SLICES:
            total, queries = ap_sum(top, slice_labels(answers, week, name), K)
            rows.append(
                value_row(
                    week,
                    ("order", order, name),
                    (float(queries), float(total), ratio(total, queries)),
                )
            )
    return rows


def stage_rows(week: str, closed: RecallDiagnosisPaths, labels: WeekLabels) -> list[dict[str, str]]:
    """The union's (the table at depth 800) and the panel's sums and values."""
    union = stage_sums(read_parts(closed.prerank_output_dir(week, TABLE), KEYS), labels)
    panel = stage_sums(read_parts(closed.prerank_search_dir(PANELS_RUN, week), KEYS), labels)
    rows = []
    for name, sums in (("union", union), ("panel", panel)):
        rows += [
            value_row(week, ("stage_sum", name, key), (0.0, total, total))
            for key, total in sums.items()
        ]
    for stage, by_slice in stage_values(union, panel).items():
        rows += [
            value_row(week, ("stage", stage, name), (0.0, value, value))
            for name, value in by_slice.items()
        ]
    return rows


def order_folder(closed: RecallDiagnosisPaths, order: str, week: str) -> Path | None:
    """The Top-12 folder of an order of the closed week's release, or None if it made none.

    The LightGBM order of a degraded release is the folder o5-shard writes on its own.
    """
    folder = closed.final_test_dir(f"top12-{order}", week)
    if RecallDiagnosisPaths.r6_record_file(folder).exists():
        return folder
    alone = closed.final_test_dir("top12-lightgbm-alone", week)
    if order == "lightgbm" and RecallDiagnosisPaths.r6_record_file(alone).exists():
        return alone
    return None


def channel_rows(
    week: str, closed: RecallDiagnosisPaths, labels: WeekLabels, channels: list[str]
) -> list[dict[str, str]]:
    """Each locked channel's recall at its quota on the three slices (v2-s6-m2, §12.1).

    The channel's folder holds its list at the lock's quota; its sums are stage_sums', so the
    definition is the union's and the panel's (pooled by query; new articles by label).
    """
    rows = []
    for channel in channels:
        sums = stage_sums(read_parts(closed.search_week_dir(week) / channel, KEYS), labels)
        values = stage_values(sums, sums)["union_recall_800"]
        rows.append(value_row(week, ("channel", channel, "all"),
                              (sums["queries"], sums["recall_sum"], values["all"])))  # fmt: skip
        for name in SLICES[1:]:
            rows.append(value_row(week, ("channel", channel, name), (0.0, values[name],
                                                                     values[name])))  # fmt: skip
    return rows


def hit_value_row(
    week: str, closed: RecallDiagnosisPaths, answers: WeekAnswers, served: tuple[str, Any]
) -> dict[str, str]:
    """The hit value of the served order of the closed week's release (recorded only, §12.1).

    served: (the served order, what every buyer paid for each article: the door's).
    """
    order, purchase_values = served
    folder = order_folder(closed, order, week)
    if folder is None:
        raise ValueError(f"the closed week's release made no {order} order")
    top = read_parts(folder, KEYS)
    total = hit_value(top, answers.queries, purchase_values)
    queries = float(answers.queries.height)
    return value_row(week, ("hit_value", order, "all"), (queries, total, total))


def evaluate_closed_week(view: TickView, full: bool, served: str) -> list[dict[str, str]]:
    """c2-evaluate's rows (see the module docstring); `full` for a full-customer state.

    served: the order the closed week's release served (its manifest's ranker_served).
    """
    week = closed_week(view)
    ranking, prerank = closed_view(view)
    closed = evaluated_state(view, full)
    answers = closed_week_answers(view, ranking, "c2-evaluate", (closed, False))
    purchase_values = closed_purchase_values(view, ranking)
    channels = list(prerank.lock.quotas)
    return [
        *order_rows(week, closed, answers),
        *stage_rows(week, closed, answers.labels),
        *channel_rows(week, closed, answers.labels, channels),
        hit_value_row(week, closed, answers, (served, purchase_values)),
    ]
