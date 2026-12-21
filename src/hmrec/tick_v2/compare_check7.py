"""The check of docs/mlops_v2.md §7 judged again by its corrected rule (v2-s6-m2; full-check7).

The check (hmrec.tick_v2.check7) built T4 in buyers mode on <pipeline>-check and compared it with
the buyers' view c3-samples of the K tick moved from the full-customer shards. Its first rule was
"exact" for every value but the four float sums, and it failed on seq_dot, R12's dot product, for 2
of T4's 68,984 buyers. The advisor's correction of 2026-12-22, made AFTER that result
(docs/decisions.md, "v2-s6-m2: the rule of §7's check corrected"), uses v2-s5-m2's rehearsal rule
for the same two paths (configs/v2/kaggle.yaml, rehearsal.tolerance): seq_dot within
tol = 1.0e-6 x max(1, |the value|). This part compares COMMITTED outputs only: it builds nothing
and reads no label. acceptance_check7.csv keeps the rows of the first rule as they are.

    1. the cause   R12's vectors of T4 on the two paths (every shard of the T4 tick, and the check):
                   the item vectors must be equal; the user vectors of T4's warm buyers must be the
                   same customers', within tol element by element. Reported: the checkpoint each
                   path loaded, the buyers whose vector differs, and how they compare with the
                   buyers whose seq_dot differs
    2. the check   every file and folder of acceptance_m2.check7 again: seq_dot within tol (its
                   rows and buyers that differ and the largest difference reported), every other
                   value by the first rule (exact, the float sums within their tolerance)

Counts only: no customer id enters a row. It loads neither torch nor lightgbm (R12's vectors are
read as the arrays hmrec.recall_v2.sequential.infer writes, checked by hmrec.vectors).
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from hmrec.csv_records import read_rows
from hmrec.r6_search.records import output_record, verified_folder
from hmrec.tick_v2.compare import (
    Outcome,
    acceptance_row,
    compare_frames,
    compare_step_files,
    read_folder,
)
from hmrec.tick_v2.shards import SHARD_COLUMNS, shards_table_file
from hmrec.vectors import (
    ITEM_INDEX_FILE,
    ITEM_VECTORS_FILE,
    METADATA_FILE,
    USER_INDEX_FILE,
    USER_VECTORS_FILE,
    UserItemVectors,
    lookup_rows,
)

PART = "full-check7"
QUERY, ARTICLE, CUSTOMER = "query_id", "article_idx", "customer_idx"
KEYS = [QUERY, ARTICLE]


@dataclass(frozen=True)
class CheckRule:
    """acceptance_m2.check7 with its corrected part, and the float sums' tolerance.

    Attributes:
        raw: The config's section check7 (file, folders, corrected).
        float_columns: The four float-sum columns.
        float_tolerance: Their tolerance (the first rule's, unchanged).
    """

    raw: Mapping[str, Any]
    float_columns: tuple[str, ...]
    float_tolerance: float

    @property
    def tolerance(self) -> float:
        """Tol = this x max(1, |the check's value|), for R12's vectors and seq_dot."""
        return float(self.raw["corrected"]["r12_relative"])

    @property
    def column(self) -> str:
        """The column of R12's dot product."""
        return str(self.raw["corrected"]["r12_column"])

    def folders_with_r12(self) -> tuple[str, ...]:
        """The folders of the check that hold the column."""
        return tuple(str(name) for name in self.raw["corrected"]["r12_folders"])

    def vectors(self, week: str) -> str:
        """R12's vectors folder of a week or shard."""
        return str(self.raw["corrected"]["r12_vectors"]).format(week=week)


@dataclass(frozen=True)
class Roots:
    """Where the two paths' outputs lie: the T4 tick's work state, the K tick's, the check state."""

    t4: Path
    close: Path
    check: Path


# ---------------------------------------------------------------- R12's vectors


def read_vectors(folder: Path, fold: str) -> UserItemVectors:
    """R12's vectors of a week or shard, from a committed folder checked against its record.

    Raises:
        ValueError: If the folder differs from its record, or holds another fold's vectors.
    """
    checked = verified_folder(folder)
    metadata = json.loads((checked / METADATA_FILE).read_text(encoding="utf-8"))
    if metadata["fold"] != fold:
        raise ValueError(f"{folder} holds the vectors of {metadata['fold']}, not {fold}")
    return UserItemVectors(
        user_customer_idx=np.load(checked / USER_INDEX_FILE, allow_pickle=False),
        user_vectors=np.load(checked / USER_VECTORS_FILE, allow_pickle=False),
        item_article_idx=np.load(checked / ITEM_INDEX_FILE, allow_pickle=False),
        item_vectors=np.load(checked / ITEM_VECTORS_FILE, allow_pickle=False),
    )


@dataclass(frozen=True)
class UserVectors:
    """T4's warm buyers' R12 vectors: customer_idx int32 [n], sorted; vectors float32 [n, D]."""

    customers: np.ndarray
    vectors: np.ndarray


def shard_buyers(
    root: Path, shards: Sequence[str], rule: CheckRule, buyers: np.ndarray, items: UserItemVectors
) -> tuple[UserVectors, list[str]]:
    """T4's warm buyers' vectors out of every shard, and the shards whose item vectors differ.

    Args:
        root: The T4 tick's work state.
        shards: Its shards, in customer order (each holds other customers).
        rule: The check's rule (where the vectors lie).
        buyers: int32 [q], T4's buyers, sorted.
        items: The check's vectors, whose item side every shard's must equal.
    """
    customers, vectors, differing = [], [], []
    for shard in shards:
        found = read_vectors(root / rule.vectors(shard), shard)
        same = np.array_equal(found.item_article_idx, items.item_article_idx) and np.array_equal(
            found.item_vectors, items.item_vectors
        )
        if not same:
            differing.append(shard)
        keep = lookup_rows(buyers, found.user_customer_idx) >= 0
        customers.append(found.user_customer_idx[keep])
        vectors.append(found.user_vectors[keep])
    return UserVectors(np.concatenate(customers), np.concatenate(vectors)), differing


def user_vector_outcome(
    mine: UserVectors, theirs: UserItemVectors, tolerance: float
) -> tuple[Outcome, np.ndarray]:
    """The same warm buyers on both paths, each element within tol; and the buyers that differ.

    tol = tolerance x max(1, |the check's element|), v2-s5-m2's rehearsal rule.
    """
    if not np.array_equal(mine.customers, theirs.user_customer_idx):
        measured = (f"the warm buyers differ: {mine.customers.size} in the shards, "
                    f"{theirs.user_customer_idx.size} in the check")  # fmt: skip
        return Outcome(False, measured), np.empty(0, dtype=np.int32)
    a, b = mine.vectors.astype(np.float64), theirs.user_vectors.astype(np.float64)
    gaps = np.abs(a - b)
    unequal = gaps != 0.0
    differing = mine.customers[unequal.any(axis=1)]
    relative = float((gaps / np.maximum(1.0, np.abs(b))).max()) if gaps.size else 0.0
    largest = float(gaps.max()) if gaps.size else 0.0
    measured = (f"{mine.customers.size} warm buyers on both paths; the vectors of "
                f"{differing.size} differ ({int(unequal.sum())} of {gaps.size} elements); largest "
                f"difference {largest!r}, of max(1, |value|) {relative!r}")  # fmt: skip
    return Outcome(relative <= tolerance, measured), differing


# ---------------------------------------------------------------- seq_dot in the check's folders


def r12_column_outcome(
    mine: pl.DataFrame, theirs: pl.DataFrame, rule: CheckRule
) -> tuple[Outcome, np.ndarray]:
    """R12's column on two tables with the same rows: within tol, NaN equal to NaN.

    Returns:
        The outcome (rows and buyers that differ, the largest difference) and the query ids of
        the rows that differ, int64, sorted, distinct.
    """
    if mine.height != theirs.height or not mine.select(KEYS).equals(theirs.select(KEYS)):
        return Outcome(False, "the rows differ"), np.empty(0, dtype=np.int64)
    a = mine[rule.column].to_numpy().astype(np.float64)
    b = theirs[rule.column].to_numpy().astype(np.float64)
    missing_a, missing_b = np.isnan(a), np.isnan(b)
    one_only = int(np.count_nonzero(missing_a != missing_b))
    # A row missing on either path has no difference to measure; one_only counts the mismatches.
    gaps = np.where(missing_a | missing_b, 0.0, np.abs(a - b))
    relative = gaps / np.maximum(1.0, np.abs(np.where(missing_b, 0.0, b)))
    unequal = (gaps != 0.0) | (missing_a != missing_b)
    queries = np.unique(mine[QUERY].to_numpy()[unequal]).astype(np.int64)
    largest = float(gaps.max()) if gaps.size else 0.0
    bound = float(relative.max()) if gaps.size else 0.0
    measured = (f"{int(unequal.sum())} of {mine.height} rows differ, in {queries.size} of "
                f"{mine[QUERY].n_unique()} buyers; largest difference {largest!r}, of "
                f"max(1, |value|) {bound!r}; missing on one path only {one_only}")  # fmt: skip
    return Outcome(one_only == 0 and bound <= rule.tolerance, measured), queries


def folder_rows(
    folder: str, roots: Roots, rule: CheckRule
) -> tuple[list[dict[str, str]], np.ndarray]:
    """One folder of the check by the corrected rule; and the queries whose R12 column differs."""
    mine, theirs = read_folder(roots.close / folder), read_folder(roots.check / folder)
    exact = f"exact; the float sums within {rule.float_tolerance:g}"
    if folder not in rule.folders_with_r12():
        outcome = compare_frames(mine, theirs, rule.float_columns, rule.float_tolerance)
        return [acceptance_row(PART, "2", (folder, folder), exact, outcome)], np.empty(0, np.int64)
    column = rule.column
    others = compare_frames(mine.drop(column), theirs.drop(column), rule.float_columns,
                            rule.float_tolerance)  # fmt: skip
    dots, queries = r12_column_outcome(mine, theirs, rule)
    within = f"within {rule.tolerance:g} x max(1, |value|), NaN equal to NaN"
    return [
        acceptance_row(PART, "2", (f"{folder}: every column but {column}", folder), exact, others),
        acceptance_row(PART, "2", (f"{folder}: {column}", folder), within, dots),
    ], queries


# ---------------------------------------------------------------- the part


def overlap_text(first: tuple[str, np.ndarray], second: tuple[str, np.ndarray]) -> str:
    """Two sets of buyers, by counts only."""
    (name_a, a), (name_b, b) = first, second
    both = np.intersect1d(a, b).size
    return (f"{name_a} {a.size}; {name_b} {b.size}; in both {both}; only the first "
            f"{a.size - both}; only the second {b.size - both}")  # fmt: skip


def cause_rows(
    roots: Roots, rule: CheckRule, queries: pl.DataFrame, week: str
) -> tuple[list[dict[str, str]], np.ndarray]:
    """Point 1: R12's vectors of the two paths; and the buyers whose vector differs."""
    rows = read_rows(shards_table_file(roots.t4), SHARD_COLUMNS)
    shards = [row["shard"] for row in rows]
    check = read_vectors(roots.check / rule.vectors(week), week)
    buyers = np.sort(queries[CUSTOMER].to_numpy()).astype(np.int32)
    mine, item_problems = shard_buyers(roots.t4, shards, rule, buyers, check)
    pair = (f"{len(shards)} shards: {rule.vectors('S..')}", rule.vectors(week))
    folders = [roots.check / rule.vectors(week)]
    folders += [roots.t4 / rule.vectors(shard) for shard in shards]
    models = {str(output_record(folder)["model_sha256"]) for folder in folders}
    items = Outcome(
        not item_problems,
        f"{check.item_article_idx.size} articles, {check.dim} "
        f"dimensions; shards that differ: {item_problems}",
    )
    users, differing = user_vector_outcome(mine, check, rule.tolerance)
    within = f"the same warm buyers, within {rule.tolerance:g} x max(1, |value|)"
    return [
        acceptance_row(PART, "1", ("the R12 checkpoint every path loaded", "one"), "reported",
                       f"distinct sha256 {len(models)}: {sorted(models)}"),
        acceptance_row(PART, "1", (f"item vectors, {pair[0]}", pair[1]), "exact", items),
        acceptance_row(PART, "1", (f"T4's buyers' vectors, {pair[0]}", pair[1]), within, users),
    ], differing  # fmt: skip


def corrected_check_rows(roots: Roots, rule: CheckRule, week: str) -> list[dict[str, str]]:
    """The part full-check7 (see the module docstring).

    Args:
        roots: The two ticks' work states and the check state.
        rule: The check's rule with its corrected part.
        week: The checked week (T4), the fold of the check's folders.
    """
    file = str(rule.raw["file"])
    queries = pl.read_parquet(roots.check / file, columns=[QUERY, CUSTOMER])
    rows, vector_buyers = cause_rows(roots, rule, queries, week)
    judged = [
        acceptance_row(
            PART,
            "2",
            (file, file),
            "exact",
            compare_step_files(roots.close / file, roots.check / file),
        )
    ]
    for folder in rule.raw["folders"]:
        found, differing = folder_rows(str(folder), roots, rule)
        judged.extend(found)
        if folder in rule.folders_with_r12():
            ids = queries.filter(pl.col(QUERY).is_in(pl.Series(differing).implode()))
            dot_buyers = ids[CUSTOMER].to_numpy()
            text = overlap_text(("buyers whose vector differs", vector_buyers),
                                (f"buyers whose {rule.column} differs", dot_buyers))  # fmt: skip
            rows.append(acceptance_row(PART, "1", (f"the buyers that differ: {folder}", "vectors"),
                                       "reported", text))  # fmt: skip
    return rows + judged
