"""The training examples and the histories of R12 (v2-s2-m2; docs/proposal.md §5.5).

Ported from the reference repository (hm_recsys_v2, commit 1de8da3,
src/hmrec/recall/sequential/data.py).

An example is one target purchase: one row per (customer, day, article) of the target
window [end - window_days, end), the deduplication of R6 (v1's build_samples, with its
group per (customer, day)). Its history is the customer's distinct earlier purchases, one
per (day, article), strictly before the target day, oldest first, at most L; within one
day the articles are in descending article_idx (the reverse of R6's most-recent-first
order, which has ascending article_idx within a day). A target without an earlier
purchase is skipped. The histories may reach before the target window.

The histories are not stored as an [N, L] matrix: each example keeps the slice
[start, end) of one sorted array of events, and a minibatch gathers its [B, L] matrix.

Dates are filtered only through hmrec.data.asof (history_window, and inside
load_customer_lines_before and recent_purchase_histories). The reference's
purchase_history_bounds is hmrec.recall_v2.histories.history_bounds here (v2-s2-m0).

This module imports neither torch nor lightgbm.
"""

from dataclasses import dataclass
from datetime import date

import numpy as np
import polars as pl

from hmrec.data.asof import TRANSACTION_DAY, history_window
from hmrec.data.histories import (
    check_below_padding,
    daily_purchases,
    load_customer_lines_before,
    recent_purchase_histories,
)
from hmrec.data.id_maps import ARTICLE_IDX, CUSTOMER_IDX
from hmrec.recall.twotower.data import GROUP_ID, build_samples
from hmrec.recall.twotower.loss import article_log_q
from hmrec.recall_v2.histories import history_bounds


@dataclass(frozen=True)
class SequenceSamples:
    """The examples of one training window: one row per (customer, day, target article).

    Only examples with at least one earlier purchase are kept. Rows are in the order of
    v1's build_samples: (day, customer, article), so a (customer, day) group is
    consecutive.

    Attributes:
        customer_idx: int32 [N].
        t_dat_day: int16 [N], the target day.
        article_idx: int32 [N], the target article.
        group_id: int32 [N], one value per (customer, day).
        event_articles: int32 [E], every event of the examples' customers before the
            window's end: by customer, day ascending, article_idx descending in a day.
        start, end: int32 [N], the example's history is event_articles[start:end]
            (at most history_length events, all before the target day).
        history_length: L.
        padding_idx: n_articles: the value of an empty slot.
        log_q: float32 [n_articles], log of each article's share of the targets (0 for an
            article that is no target; a fit computes it again over its own rows).
    """

    customer_idx: np.ndarray
    t_dat_day: np.ndarray
    article_idx: np.ndarray
    group_id: np.ndarray
    event_articles: np.ndarray
    start: np.ndarray
    end: np.ndarray
    history_length: int
    padding_idx: int
    log_q: np.ndarray

    @property
    def n_samples(self) -> int:
        """Number of examples."""
        return int(self.article_idx.size)

    def histories(self, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The examples' histories, oldest first, padded on the right.

        Args:
            indices: int [B], rows of the examples.

        Returns:
            (article_idx int32 [B, L] with padding_idx in empty slots, filled bool [B, L]).
        """
        offsets = self.start[indices, None] + np.arange(self.history_length)
        mask = offsets < self.end[indices, None]
        history = np.full(mask.shape, self.padding_idx, dtype=np.int32)
        history[mask] = self.event_articles[offsets[mask]]
        return history, mask


def build_sequence_samples(
    transactions: pl.LazyFrame,
    end_anchor: date,
    day_zero: date,
    window_days: int,
    history_length: int,
    n_articles: int,
) -> SequenceSamples:
    """The examples of the target window [end_anchor - window_days, end_anchor).

    The histories use every purchase of the examples' customers before end_anchor, and
    each example only those before its own day: a purchase on the target day or later is
    never in its history (checked in history_bounds).

    Args:
        transactions: Processed transactions (lazy).
        end_anchor: The window's exclusive end (D1's anchor for the base; the first day
            after the trained week for an update).
        day_zero: Day 0 of t_dat_day.
        window_days: Length of the target window.
        history_length: L.
        n_articles: Real articles; the padding index.

    Raises:
        ValueError: If a size is not positive, or an article is not below n_articles.
    """
    if min(history_length, n_articles, window_days) <= 0:
        raise ValueError("history_length, n_articles and window_days must be positive")
    window = history_window(
        transactions, end_anchor, day_zero, window_days, [CUSTOMER_IDX, ARTICLE_IDX]
    )
    targets = build_samples(window)
    customers = targets[CUSTOMER_IDX].to_numpy()
    days = targets[TRANSACTION_DAY].to_numpy()
    articles = targets[ARTICLE_IDX].to_numpy()
    check_below_padding("targets", articles, n_articles)
    lines = load_customer_lines_before(transactions, np.unique(customers), end_anchor, day_zero)
    event_articles, _, start, end = history_bounds(
        daily_purchases(lines), customers, days, n_articles
    )
    warm = end > start
    positives = articles[warm]
    log_q = (
        article_log_q(positives, n_articles)
        if positives.size
        else np.zeros(n_articles, dtype=np.float32)
    )
    return SequenceSamples(
        customer_idx=customers[warm].astype(np.int32),
        t_dat_day=days[warm],
        article_idx=positives.astype(np.int32),
        group_id=targets[GROUP_ID].to_numpy()[warm].astype(np.int32),
        event_articles=event_articles,
        # Keep only the last history_length events before the target day.
        start=np.maximum(start[warm], end[warm] - history_length).astype(np.int32),
        end=end[warm].astype(np.int32),
        history_length=history_length,
        padding_idx=n_articles,
        log_q=log_q,
    )


def chronological_histories(
    transactions: pl.LazyFrame,
    customer_idx: np.ndarray,
    anchor: date,
    day_zero: date,
    history_length: int,
    n_articles: int,
) -> tuple[np.ndarray, np.ndarray]:
    """The customers' last L purchases before the anchor, oldest first, for prediction.

    v1's recent_purchase_histories gives the slots newest first (ascending article_idx
    within a day); this reverses the filled slots, so the order is the training order.

    Returns:
        (article_idx int32 [Q, L] padded with n_articles on the right, filled bool [Q, L]).
    """
    recent, mask = recent_purchase_histories(
        transactions, customer_idx, anchor, day_zero, history_length, n_articles
    )
    positions = mask.sum(axis=1)[:, None] - 1 - np.arange(history_length)
    chronological = np.take_along_axis(recent, np.maximum(positions, 0), axis=1)
    chronological[~mask] = n_articles
    return chronological, mask
