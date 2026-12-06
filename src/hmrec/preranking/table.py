"""The rows of the pre-ranking table for a set of pairs (v2-s3-m0; docs/proposal.md §5.7).

table_rows adds every column of configs/v2/preranking_columns.yaml to pairs that already hold
the base columns of hmrec.preranking.pairs: the article and customer lookups, G1 (the dots of
v2's R6 and of R5), G2 (the category affinity), G3 (R4's pair score) and G4 (R12's dot). An F
week gets the rows of every pair; a D week the rows of its sampled pairs only (the values of a
row do not depend on which other rows are computed).

Every dot is hmrec.vectors.dot_pairs, the project's dot (a float32 sum of `dim` products per
pair). The channels' stored scores of R6 (and R5) come from the torch path (a matrix product),
so where the channel returns the pair the dot must equal its score within the tolerance of the
settings (|dot - score| <= tolerance * max(1, |score|)); DotCheck reports the largest
difference.

This module imports neither torch nor lightgbm, and reads no label.
"""

from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy import sparse

from hmrec.features.base import CUSTOMER_IDX
from hmrec.preranking.columns import ARTICLE_IDX, QUERY_ID, TableColumns, check_table_frame
from hmrec.preranking.lookups import WeekLookups, add_affinity
from hmrec.preranking.pairs import rank_column, score_column
from hmrec.preranking.r4_source import ICF_PAIR_SCORE, pair_scores
from hmrec.vectors import UserItemVectors, dot_pairs

R5, R6 = "r5_wals", "r6_twotower"
TT_DOT, WALS_DOT, SEQ_DOT = "tt_dot", "wals_dot", "seq_dot"


@dataclass(frozen=True)
class WeekSources:
    """Everything the rows of a week are computed from.

    Attributes:
        queries: One row per query of the week: query_id, customer_idx (int32).
        lookups: The week's lookups (hmrec.preranking.lookups).
        values: One row per article with its raw product type and section (article_values).
        r6: v2's R6 chain vectors of the week.
        r5: R5's factors of the week.
        r12: R12's chain vectors of the week.
        r4_seeds: R4's seeds of the week (hmrec.preranking.r4_source).
        r4_similarity: R4's kept neighbours as a sparse matrix.
        n_articles: The catalog size.
    """

    queries: pl.DataFrame
    lookups: WeekLookups
    values: pl.DataFrame
    r6: UserItemVectors
    r5: UserItemVectors
    r12: UserItemVectors
    r4_seeds: pl.DataFrame
    r4_similarity: sparse.csr_array
    n_articles: int


@dataclass(frozen=True)
class DotCheck:
    """A vector channel's dot against its stored score, over the pairs it returns.

    Attributes:
        rows: Pairs compared.
        differing: Pairs whose dot is not exactly the score.
        max_difference: The largest |dot - score| / max(1, |score|) (0 without rows).
    """

    rows: int
    differing: int
    max_difference: float

    def __add__(self, other: "DotCheck") -> "DotCheck":
        """The check over both sets of rows."""
        return DotCheck(
            self.rows + other.rows,
            self.differing + other.differing,
            max(self.max_difference, other.max_difference),
        )


NO_ROWS = DotCheck(0, 0, 0.0)


def dot_check(rows: pl.DataFrame, channel: str, dot: str) -> DotCheck:
    """The channel's dot against its score over the rows where it returns the pair."""
    returned = rows.filter(pl.col(rank_column(channel)).is_not_nan())
    if returned.height == 0:
        return NO_ROWS
    scores = returned[score_column(channel)].to_numpy().astype(np.float64)
    dots = returned[dot].to_numpy().astype(np.float64)
    difference = np.abs(dots - scores) / np.maximum(1.0, np.abs(scores))
    # A NaN dot (no vector) where the channel returned the pair is the largest difference.
    worst = float(np.nanmax(np.where(np.isnan(difference), np.inf, difference)))
    return DotCheck(returned.height, int(np.count_nonzero(dots != scores)), worst)


def with_dots(rows: pl.DataFrame, sources: WeekSources, pair_chunk: int) -> pl.DataFrame:
    """Add tt_dot, wals_dot and seq_dot (NaN where the customer or article has no vector)."""
    customers = rows[CUSTOMER_IDX].to_numpy()
    articles = rows[ARTICLE_IDX].to_numpy()
    dots = {
        TT_DOT: dot_pairs(sources.r6, customers, articles, pair_chunk),
        WALS_DOT: dot_pairs(sources.r5, customers, articles, pair_chunk),
        SEQ_DOT: dot_pairs(sources.r12, customers, articles, pair_chunk),
    }
    return rows.with_columns([pl.Series(name, values) for name, values in dots.items()])


def with_r6_dot(pairs: pl.DataFrame, sources: WeekSources, pair_chunk: int) -> pl.DataFrame:
    """The pairs with tt_dot, the R6 order's key (a D week's measures need it on every pair).

    A D week computes every other column for its sampled rows only (table_rows); the R6
    order and the RRF check are measured on all of its pairs.

    Raises:
        ValueError: If a pair's query is not a query of the week.
    """
    customers = pairs.select(QUERY_ID).join(sources.queries, on=QUERY_ID, how="left",
                                            maintain_order="left")[CUSTOMER_IDX]  # fmt: skip
    if customers.null_count() > 0:
        raise ValueError("a pair's query is not a query of the week")
    dots = dot_pairs(sources.r6, customers.to_numpy(), pairs[ARTICLE_IDX].to_numpy(), pair_chunk)
    return pairs.with_columns(pl.Series(TT_DOT, dots))


def table_rows(
    pairs: pl.DataFrame, sources: WeekSources, columns: TableColumns, pair_chunk: int
) -> pl.DataFrame:
    """Every column of the table for `pairs`, in the committed order, checked.

    Args:
        pairs: Rows of pairs.base_columns (one row per pair of the week's queries).
        sources: The week's sources.
        columns: The committed columns.
        pair_chunk: Pairs per block of a dot product (memory only).

    Raises:
        ValueError: If a query is not a query of the week, or the result's columns differ from
            the committed list.
    """
    rows = pairs.join(sources.queries, on=QUERY_ID, how="left", maintain_order="left")
    if rows[CUSTOMER_IDX].null_count() > 0:
        raise ValueError("a pair's query is not a query of the week")
    lookups = sources.lookups
    rows = rows.join(lookups.articles, on=ARTICLE_IDX, how="left", maintain_order="left")
    rows = rows.join(lookups.customers, on=CUSTOMER_IDX, how="left", maintain_order="left")
    rows = with_dots(rows, sources, pair_chunk)
    rows = add_affinity(rows, lookups, sources.values)
    icf = pair_scores(rows, sources.r4_seeds, sources.r4_similarity, sources.n_articles)
    rows = rows.with_columns(pl.Series(ICF_PAIR_SCORE, icf))
    schema = columns.schema()
    table = rows.select([pl.col(name).cast(dtype) for name, dtype in schema.items()])
    check_table_frame(table, columns)
    return table
