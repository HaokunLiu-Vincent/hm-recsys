"""The recall sums of a pair set, by the definitions of stage 5's evaluation (v2-s6-m1; v2-s6-m3).

c2-evaluate (hmrec.tick_v2.close) gives them for the union, the panel, each channel and each score
source's order; the kept weeks' history (hmrec.kept_weeks, v2-s6-m3, part D) for the score sources:
one code, so a tick's value and its history mean the same. Recall is pooled by query (every query of
the week in the denominator), the new articles' by label.

A row has the columns of stage 5's result table (VALUE_COLUMNS). The labels are passed in: this
module opens none. It imports neither torch nor lightgbm.
"""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl

from hmrec.preranking.columns import DEPTH, QUERY_ID
from hmrec.preranking.samples import label_flags
from hmrec.ranking.columns import ARTICLE_IDX
from hmrec.recall_search.measure import WeekLabels
from hmrec.tick_v2.score_sources import top_rows
from hmrec.union_search.pairs import LABEL_KEY_BITS

SLICES = ("all", "new_article", "no_history")
KEYS = [QUERY_ID, ARTICLE_IDX]
VALUE_COLUMNS = ("week", "kind", "name", "slice", "count", "total", "value")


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


def strength_rows(
    week: str,
    parts: Sequence[Path],
    labels: WeekLabels,
    columns: Sequence[str],
    k: int,
    depth: int | None = None,
) -> list[dict[str, str]]:
    """Recall@k of a week's candidates ordered by each column alone, on the three slices (part D).

    The order is stage 3's R6 order for any column (hmrec.tick_v2.score_sources.top_rows) and the
    sums are stage_sums', so the value is defined as the union's and the panel's recall.

    Args:
        week: The week.
        parts: The parts of its pre-ranking table; the caller checked them against their record.
        labels: Its label sets.
        columns: The score columns.
        k: The K of the recall (300).
        depth: The table's rows with depth <= this are the candidates (None: every row).
    """
    tops: dict[str, list[pl.DataFrame]] = {column: [] for column in columns}
    for part in parts:  # a part holds whole queries, so the first k rows can be taken part by part
        rows = pl.read_parquet(part, columns=[*KEYS, *columns, *([] if depth is None else [DEPTH])])
        kept = rows if depth is None else rows.filter(pl.col(DEPTH) <= depth)
        for column in columns:
            tops[column].append(top_rows(kept, column, k))
    result = []
    for column, frames in tops.items():
        top = pl.concat(frames)
        if top.group_by(QUERY_ID).len().filter(pl.col("len") > k).height:
            raise ValueError(f"{week}: a query's rows lie in more than one part of the table")
        sums = stage_sums(top, labels)
        values = stage_values(sums, sums)["union_recall_800"]
        numbers = {"all": (sums["queries"], sums["recall_sum"], values["all"]),
                   **{name: (0.0, values[name], values[name]) for name in SLICES[1:]}}  # fmt: skip
        result += [value_row(week, ("strength", column, name), numbers[name]) for name in SLICES]
    return result
