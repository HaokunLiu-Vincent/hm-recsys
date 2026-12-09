"""The item ID of phase B of DCNv2: the vocabulary, the table's rows, the dropout (v2-s4-m2).

docs/proposal.md §5.12; configs/v2/ranking_dcnv2_search.yaml (item_id). Used by A2 and A3.

    the vocabulary   built from the target's TRAINING ROWS ONLY (the four weeks before it, the
                     40-negative reading of m0's samples); the target week's rows are never read
                     for it. n(i) = the training rows whose article is i; the vocabulary is every
                     article with n(i) >= min_rows (20), in ascending article_idx
    the rows         row(i) = 2 + the position of i in the vocabulary, or 1 (the shared unknown
                     row) for every other article; row 0 is the padding of an empty history slot
    the dropout      in training, each row's candidate row is replaced by the unknown row with
                     probability `dropout` (0.1), drawn anew every epoch by the dropout's own
                     generator (default_rng([seed, 1])): never when scoring, never a history's

The table therefore has K + 2 rows (K the vocabulary's size).

This module imports neither torch nor lightgbm.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from hmrec.ranking.columns import ARTICLE_IDX
from hmrec.ranking.search_inputs import TrainingIndex, sample_mask

UNKNOWN_ROW, PADDING_ROW, FIRST_ROW = 1, 0, 2


@dataclass(frozen=True)
class Vocabulary:
    """The articles with a row of their own.

    Attributes:
        articles: int32 [K], ascending: the articles with at least min_rows training rows.
        min_rows: The threshold it was built with.
    """

    articles: np.ndarray
    min_rows: int

    @property
    def size(self) -> int:
        """K, the vocabulary's size."""
        return int(self.articles.size)

    @property
    def table_rows(self) -> int:
        """K + 2: the table's rows (the padding row, the unknown row, the vocabulary)."""
        return self.size + FIRST_ROW

    def rows_of(self, articles: np.ndarray) -> np.ndarray:
        """int64 [n]: each article's row of the table (the unknown row outside the vocabulary)."""
        values = articles.astype(np.int64, copy=False)
        position = np.searchsorted(self.articles, values)
        inside = position < self.size
        found = np.zeros(values.shape, dtype=np.bool_)
        found[inside] = self.articles[position[inside]] == values[inside]
        return np.where(found, position + FIRST_ROW, UNKNOWN_ROW).astype(np.int64)

    def sha256(self) -> str:
        """The sha256 of the vocabulary (its articles as int32 bytes, then the threshold)."""
        digest = hashlib.sha256(self.articles.astype(np.int32).tobytes())
        digest.update(str(self.min_rows).encode("utf-8"))
        return digest.hexdigest()


def build_vocabulary(training_articles: np.ndarray, min_rows: int) -> Vocabulary:
    """The vocabulary of the training rows' articles (see the module docstring).

    Args:
        training_articles: int32 [N]: the article of each training row of the target.
        min_rows: The threshold (20).

    Raises:
        ValueError: If the threshold is not positive or there is no training row.
    """
    if min_rows <= 0:
        raise ValueError(f"min_rows must be positive, got {min_rows}")
    if training_articles.size == 0:
        raise ValueError("no training row to build a vocabulary from")
    articles, counts = np.unique(training_articles, return_counts=True)
    return Vocabulary(articles[counts >= min_rows].astype(np.int32), min_rows)


def training_articles(index: TrainingIndex) -> np.ndarray:
    """int32 [N]: the article of each training row, in the index's row order.

    The sample parts hold the keys next to the reading's columns, row for row with the wide parts
    (the index checked their alignment); the same reading keeps the same rows.

    Raises:
        ValueError: If a part keeps another number of rows than the index found.
    """
    articles = []
    for part in index.parts:
        frame = pl.read_parquet(part.sample).filter(sample_mask(index.negatives))
        if frame.height != part.rows:
            raise ValueError(f"{part.sample.name}: {frame.height} rows, the index has {part.rows}")
        articles.append(frame[ARTICLE_IDX].to_numpy().astype(np.int32))
    return np.concatenate(articles)


def dropout_rows(
    rows: np.ndarray, generator: np.random.Generator, rate: float, unknown_row: int
) -> np.ndarray:
    """int64 [N]: the rows of one epoch, each replaced by the unknown row with probability `rate`.

    Draws exactly one uniform number per row from the generator (a new mask every call).

    Raises:
        ValueError: If the rate is not in [0, 1).
    """
    if not 0 <= rate < 1:
        raise ValueError(f"the dropout must be in [0, 1), got {rate}")
    dropped = generator.random(rows.size) < rate
    return np.where(dropped, unknown_row, rows).astype(np.int64)


def write_vocabulary(path: Path, vocabulary: Vocabulary) -> None:
    """The vocabulary's articles as one int32 column (article_idx)."""
    pl.DataFrame({ARTICLE_IDX: vocabulary.articles}).write_parquet(path)


@dataclass(frozen=True)
class IdCounts:
    """What the report gives for a target's ID (see dcn_search_records.IDS_COLUMNS)."""

    vocabulary_size: int
    train_rows: int
    rare_train_rows: int
    panel_rows: int
    unknown_panel_rows: int
    panel_positives: int
    unknown_positives: int

    def shares(self) -> tuple[float, float, float]:
        """(rare training rows, unknown panel rows, unknown panel positives), each a share."""
        return (self.rare_train_rows / max(self.train_rows, 1),
                self.unknown_panel_rows / max(self.panel_rows, 1),
                self.unknown_positives / max(self.panel_positives, 1))  # fmt: skip


def panel_counts(
    vocabulary: Vocabulary, articles: np.ndarray, positive: np.ndarray
) -> tuple[int, int, int, int]:
    """(rows, unknown rows, positives, unknown positives) of some panel rows.

    Args:
        vocabulary: The target's vocabulary.
        articles: int32 [rows]: the rows' articles.
        positive: bool [rows]: the rows whose pair is a label of the week.
    """
    unknown = vocabulary.rows_of(articles) == UNKNOWN_ROW
    return (int(articles.size), int(unknown.sum()), int(positive.sum()),
            int((unknown & positive).sum()))  # fmt: skip
