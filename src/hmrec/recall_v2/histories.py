"""A customer's last purchases before the anchor WITH their days (v2-s2-m0).

The content history of R7 and R9 decays each purchase by its age, so it needs the day of
every slot, not only the article. The slots are those of hmrec.data.histories (the
history R6 predicts with): one purchase per (customer, day, article), strictly before
the anchor, most recent first, ascending article_idx within a day, padded at the end.

Ported from the reference repository (hm_recsys_v2, commit 1de8da3,
src/hmrec/data/histories.py: recent_purchase_history_days, _histories_with_days,
purchase_history_bounds). The reference changed data/histories.py; here that v1 module
is not edited and this module calls its public functions (load_customer_lines_before,
daily_purchases, check_below_padding). Dates are filtered only through hmrec.data.asof
(inside load_customer_lines_before).

This module imports neither torch nor lightgbm.
"""

from datetime import date

import numpy as np
import polars as pl

from hmrec.data.asof import TRANSACTION_DAY
from hmrec.data.day_index import date_to_day_index
from hmrec.data.histories import (
    DAY_KEY_SPAN,
    check_below_padding,
    daily_purchases,
    load_customer_lines_before,
)
from hmrec.data.id_maps import ARTICLE_IDX, CUSTOMER_IDX


def event_keys(customer_idx: np.ndarray, day: np.ndarray) -> np.ndarray:
    """int64 key that sorts by customer, then day: customer_idx * 2**16 + day."""
    return customer_idx.astype(np.int64) * DAY_KEY_SPAN + day.astype(np.int64)


def sorted_events(events: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Events as arrays (keys int64, article_idx int32, day int32), sorted for reading back.

    Sorted by customer, day ascending, article_idx DESCENDING within a day: read backwards
    from a position, that is most recent day first and ascending article_idx within a day.
    """
    ordered = events.sort(
        [CUSTOMER_IDX, TRANSACTION_DAY, ARTICLE_IDX], descending=[False, False, True]
    )
    day = ordered[TRANSACTION_DAY].to_numpy().astype(np.int32)
    article = ordered[ARTICLE_IDX].to_numpy().astype(np.int32)
    return event_keys(ordered[CUSTOMER_IDX].to_numpy(), day), article, day


def history_bounds(
    events: pl.DataFrame, query_customer: np.ndarray, query_day: np.ndarray, padding_idx: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The events in reading order, and each query's slice [start, end) of them.

    A slice holds only the customer's purchases strictly before the query day.

    Raises:
        ValueError: If an article is not below padding_idx, or a slice reaches the
            query day (a leak).
    """
    keys, articles, days = sorted_events(events)
    check_below_padding("events", articles, padding_idx)
    start = np.searchsorted(keys, event_keys(query_customer, np.zeros_like(query_day)), "left")
    end = np.searchsorted(keys, event_keys(query_customer, query_day), "left")
    warm = end > start
    if np.any(days[end[warm] - 1] >= query_day[warm]):
        raise ValueError("a history contains a purchase on or after its query day")
    return articles, days, start, end


def histories_with_days(
    events: pl.DataFrame,
    query_customer: np.ndarray,
    query_day: np.ndarray,
    history_length: int,
    padding_idx: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The last history_length events of each query with their days.

    Returns:
        (articles int32 [Q, L] padded with padding_idx, days int32 [Q, L] padded with
        -1, filled bool [Q, L]); slot 0 is the most recent purchase.

    Raises:
        ValueError: If a filled slot is not strictly before its query day.
    """
    articles, days, start, end = history_bounds(events, query_customer, query_day, padding_idx)
    n_queries = query_customer.shape[0]
    history = np.full((n_queries, history_length), padding_idx, dtype=np.int32)
    history_day = np.full((n_queries, history_length), -1, dtype=np.int32)
    filled = np.zeros((n_queries, history_length), dtype=np.bool_)
    if not articles.size:
        return history, history_day, filled
    for slot in range(history_length):
        # Slot k holds the (k+1)-th most recent event: position end - 1 - k.
        position = end - 1 - slot
        present = position >= start
        safe = np.where(present, position, 0)  # any valid index; masked anyway
        history[:, slot] = np.where(present, articles[safe], padding_idx)
        history_day[:, slot] = np.where(present, days[safe], -1)
        filled[:, slot] = present
    leaked = filled & (history_day >= query_day.astype(np.int32)[:, None])
    if leaked.any():
        raise ValueError("a history slot is on or after its query day")
    return history, history_day, filled


def recent_purchase_history_days(
    transactions: pl.LazyFrame,
    customer_idx: np.ndarray,
    anchor: date,
    day_zero: date,
    history_length: int,
    padding_idx: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The last history_length purchases of each customer before the anchor, with days.

    Args:
        transactions: Processed transactions (lazy); only t_dat < anchor is read.
        customer_idx: int32 [Q], in query order (repeats allowed).
        anchor: First day of the label week; the anchor day is NOT included.
        day_zero: Day 0 of t_dat_day.
        history_length: L, e.g. 20.
        padding_idx: Value of empty slots: n_articles, not a real article.

    Returns:
        (articles int32 [Q, L], days int32 [Q, L] with -1 for padding, filled bool [Q, L]),
        newest purchase first.
    """
    lines = load_customer_lines_before(transactions, customer_idx, anchor, day_zero)
    anchor_day = date_to_day_index(anchor, day_zero)
    query_day = np.full(customer_idx.shape, anchor_day, dtype=np.int32)
    return histories_with_days(
        daily_purchases(lines), customer_idx, query_day, history_length, padding_idx
    )
