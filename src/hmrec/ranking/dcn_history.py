"""The histories of phase B's attention (A3): each query's last purchases (v2-s4-m2).

docs/proposal.md §5.12; configs/v2/ranking_dcnv2_search.yaml (history, attention).

THE TIME RULE: a row of week w (a training week or the target) gets its query customer's last
`length` (20) purchases BEFORE w's OWN anchor, read by R6's function
(hmrec.data.histories.recent_purchase_histories: one purchase per (customer, day, article), most
recent day first, ascending article_idx within a day, padded at the end; every date filter in
hmrec.data.asof). A training row of F1 therefore never sees a purchase of F1 or later, even when
the target is V1. The week's query list (query_id -> customer_idx) is the candidates' state's.

The purchases are mapped to the item ID's table (hmrec.ranking.dcn_ids): each article to its row
(the unknown row outside the vocabulary), an empty slot to row 0 (the padding, masked by the
attention).

This module imports neither torch nor lightgbm.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
import polars as pl

from hmrec.data.histories import recent_purchase_histories
from hmrec.ranking.columns import QUERY_ID
from hmrec.ranking.dcn_ids import PADDING_ROW, Vocabulary

CUSTOMER_IDX = "customer_idx"


@dataclass(frozen=True)
class WeekHistories:
    """The histories of a week's queries.

    Attributes:
        week: The week (its anchor is the histories' end, excluded).
        anchor: The week's anchor.
        query_ids: int32 [Q], ascending.
        articles: int32 [Q, L]: slot 0 the most recent purchase; empty slots hold the padding index.
        mask: bool [Q, L]: True for a filled slot.
    """

    week: str
    anchor: date
    query_ids: np.ndarray
    articles: np.ndarray
    mask: np.ndarray

    def stats(self) -> tuple[int, int, float]:
        """(queries, queries without any purchase, the mean of the filled slots)."""
        filled = self.mask.sum(axis=1)
        mean = float(filled.mean()) if filled.size else 0.0
        return int(filled.size), int((filled == 0).sum()), mean


def week_histories(
    transactions: pl.LazyFrame, queries: pl.DataFrame, when: tuple[str, date, date],
    shape: tuple[int, int],
) -> WeekHistories:  # fmt: skip
    """The last purchases before the week's anchor of each query's customer.

    Args:
        transactions: The processed transactions (lazy); only t_dat < anchor is read.
        queries: One row per query of the week: query_id, customer_idx (int32).
        when: (the week, its anchor, day 0 of t_dat_day).
        shape: (the history's length L, the padding index: n_articles, not a real article).

    Raises:
        ValueError: If a customer has two queries in the week.
    """
    week, anchor, day_zero = when
    length, padding_idx = shape
    ordered = queries.select(QUERY_ID, CUSTOMER_IDX).sort(QUERY_ID)
    customers = ordered[CUSTOMER_IDX].to_numpy().astype(np.int32)
    if np.unique(customers).size != customers.size:
        raise ValueError(f"{week}: a customer has more than one query")
    articles, mask = recent_purchase_histories(transactions, customers, anchor, day_zero, length,
                                               padding_idx)  # fmt: skip
    return WeekHistories(week, anchor, ordered[QUERY_ID].to_numpy().astype(np.int32), articles,
                         mask)  # fmt: skip


def table_rows(histories: WeekHistories, vocabulary: Vocabulary) -> np.ndarray:
    """int64 [Q, L]: each slot's row of the table (row 0 for an empty slot)."""
    rows = vocabulary.rows_of(histories.articles.ravel()).reshape(histories.articles.shape)
    return np.where(histories.mask, rows, PADDING_ROW).astype(np.int64)


def positions(histories: WeekHistories, query_ids: np.ndarray) -> np.ndarray:
    """int64 [n]: the position of each query among the week's histories.

    Raises:
        ValueError: If a query is not one of the week's.
    """
    found = np.searchsorted(histories.query_ids, query_ids)
    inside = found < histories.query_ids.size
    known = np.zeros(query_ids.shape, dtype=np.bool_)
    known[inside] = histories.query_ids[found[inside]] == query_ids[inside]
    if not known.all():
        raise ValueError(f"{histories.week}: {int((~known).sum())} rows of queries outside the "
                         "week's query list")  # fmt: skip
    return found.astype(np.int64)


@dataclass(frozen=True)
class RowHistories:
    """Histories for rows: the table rows of every history, and each row's history.

    Attributes:
        rows: int64 [H, L]: the histories' table rows (the weeks' histories one after another).
        index: int64 [N]: each row's history among them.
    """

    rows: np.ndarray
    index: np.ndarray


def row_histories(
    weeks: Sequence[tuple[WeekHistories, np.ndarray]], vocabulary: Vocabulary
) -> RowHistories:
    """The histories of rows of several weeks, each row with its own week's history.

    Args:
        weeks: (a week's histories, the query_id of each of its rows), in the rows' order.
        vocabulary: The target's vocabulary.
    """
    tables, indexes, offset = [], [], 0
    for histories, query_ids in weeks:
        tables.append(table_rows(histories, vocabulary))
        indexes.append(positions(histories, query_ids) + offset)
        offset += histories.query_ids.size
    return RowHistories(np.concatenate(tables), np.concatenate(indexes))
