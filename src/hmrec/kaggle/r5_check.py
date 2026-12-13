"""The check of K's R5 rows in shard K01 (v2-s5-m2; the user's check 2 of 2026-12-14).

docs/proposal.md §5.15. K's R5 fit keeps every customer of the fit, and a shard reads its
customers' rows of it: the one new data path the rehearsal cannot cover. In shard K01, before
its plan check passes (a failure stops m2):

    - every customer of the shard with a factor row in K's fit has R5 rows;
    - for 1,000 sampled R5 rows (seed 42), the stored score equals the dot product of K's fit's
      factors of that customer and that article (float64), within
      tol = 1.0e-6 x max(1, |the dot product|).

The rows per customer by channel are reported by the label-free table (hmrec.kaggle.table).

This module imports neither torch nor lightgbm.
"""

from dataclasses import dataclass

import numpy as np
import polars as pl

from hmrec.final_test.records import CHECK_COLUMNS, CHECKS, check_row, write_rows
from hmrec.kaggle.context import R5_FACTORS, KaggleRun
from hmrec.kaggle.settings import Tolerance
from hmrec.kaggle.weeks import customer_of
from hmrec.r6_search.records import verified_folder
from hmrec.union_search.parts import part_files
from hmrec.vectors import UserItemVectors, load_vectors

R5_CHANNEL = "r5_wals"
WALS_SOURCE = "wals"


@dataclass(frozen=True)
class R5Check:
    """What the check found.

    Attributes:
        with_factors: The shard's customers with a factor row in K's fit.
        with_rows: The shard's customers with R5 rows.
        missing: Customers with factors and no R5 row (must be 0).
        sampled: The rows compared.
        largest: The largest |stored - dot| over the sampled rows.
        outside: The sampled rows outside tol (must be 0).
    """

    with_factors: int
    with_rows: int
    missing: int
    sampled: int
    largest: float
    outside: int

    @property
    def passed(self) -> bool:
        """True when no customer misses its rows and no sampled row is outside tol."""
        return self.missing == 0 and self.outside == 0 and self.sampled > 0


def tolerance_of(reference: np.ndarray, tolerance: Tolerance) -> np.ndarray:
    """The tolerance: relative x max(floor, |reference|), float64 [n]."""
    return tolerance.relative * np.maximum(tolerance.floor, np.abs(reference.astype(np.float64)))


def positions(keys: np.ndarray, wanted: np.ndarray, what: str) -> np.ndarray:
    """The row of each wanted key in `keys` (any order), int64 [n].

    Raises:
        ValueError: If a wanted key is not in `keys`.
    """
    order = np.argsort(keys, kind="stable")
    found = np.searchsorted(keys[order], wanted)
    found = np.minimum(found, keys.size - 1)
    rows = order[found]
    if not np.array_equal(keys[rows], wanted):
        raise ValueError(f"an R5 row's {what} has no factors in K's fit")
    return rows


def compare_rows(
    rows: pl.DataFrame,
    fit: UserItemVectors,
    customers_in_range: np.ndarray,
    sample: tuple[int, int, Tolerance],
) -> R5Check:
    """The check on the shard's R5 rows (customer_idx, article_idx, score) against the fit.

    Args:
        rows: One row per R5 candidate: customer_idx (int32), article_idx (int32), score.
        fit: K's fit (every user of the fit, every article).
        customers_in_range: The shard's customers, int32 [n].
        sample: (rows to sample, seed, tolerance).
    """
    size, seed, tolerance = sample
    with_factors = np.intersect1d(fit.user_customer_idx, customers_in_range)
    with_rows = np.unique(rows["customer_idx"].to_numpy())
    missing = np.setdiff1d(with_factors, with_rows).size
    rng = np.random.default_rng(seed)
    picked = rows[np.sort(rng.choice(rows.height, size=min(size, rows.height), replace=False))]
    user_row = positions(fit.user_customer_idx, picked["customer_idx"].to_numpy(), "customer")
    item_row = positions(fit.item_article_idx, picked["article_idx"].to_numpy(), "article")
    users = fit.user_vectors[user_row].astype(np.float64)
    items = fit.item_vectors[item_row].astype(np.float64)
    dots = np.einsum("ij,ij->i", users, items)
    gaps = np.abs(picked["score"].to_numpy().astype(np.float64) - dots)
    outside = int((gaps > tolerance_of(dots, tolerance)).sum())
    return R5Check(
        int(with_factors.size),
        int(with_rows.size),
        int(missing),
        picked.height,
        float(gaps.max()) if gaps.size else 0.0,
        outside,
    )


def shard_r5_rows(run: KaggleRun, shard: str) -> pl.DataFrame:
    """The shard's committed R5 rows as (customer_idx, article_idx, score)."""
    folder = verified_folder(run.paths.search_week_dir(shard) / R5_CHANNEL)
    frame = pl.concat(
        [
            pl.read_parquet(path, columns=["query_id", "article_idx", "score"])
            for path in part_files(folder)
        ]
    )
    customers = customer_of(run.settings, shard, frame["query_id"].to_numpy())
    return frame.with_columns(pl.Series("customer_idx", customers)).select(
        "customer_idx", "article_idx", "score"
    )


def run_r5_check(run: KaggleRun, part: str, shard: str) -> R5Check:
    """The check of the config's shard; its check row, or a stop.

    Raises:
        ValueError: If a customer with factors has no R5 row or a sampled score is outside tol.
    """
    _, size, seed = run.settings.r5_check
    k = run.settings.week.name
    fit = load_vectors(verified_folder(run.paths.search_week_dir(k) / R5_FACTORS), WALS_SOURCE, k)
    first, end = run.settings.shard_range(shard)
    customers = np.arange(first, end, dtype=np.int32)
    found = compare_rows(
        shard_r5_rows(run, shard), fit, customers, (size, seed, run.settings.rehearsal.tolerance)
    )
    detail = (
        f"{found.with_factors} customers with factors in K's fit, {found.with_rows} with "
        f"R5 rows, {found.missing} missing; {found.sampled} sampled rows, largest "
        f"|stored - dot| {found.largest:.3g}, {found.outside} outside tol"
    )
    if not found.passed:
        raise ValueError(f"{shard}: the check of K's R5 rows failed: {detail}")
    write_rows(
        run.results,
        CHECKS,
        f"{part}-r5",
        CHECK_COLUMNS,
        [check_row(part, shard, "r5_rows", detail)],
    )
    return found
