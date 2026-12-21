"""The corrected rule of the check of docs/mlops_v2.md §7 (v2-s6-m2; tick_v2.compare_check7).

A made-up T4 with four buyers (customers 1, 3, 4, 6) in two shards: S01 holds the customers 0 .. 3,
S02 the customers 4 .. 7. Customer 6 has no purchase before the anchor, so no R12 vector on either
path. R12's vectors are written by hmrec.recall_v2.sequential.infer.save_sequence_vectors and the
folders committed by commit_folder, as the pipeline writes them. The step by which a value differs
is one float32 step at 0.5 (2^-24, about 5.96e-8), far inside tol = 1.0e-6 x max(1, |value|).
"""

from pathlib import Path

import numpy as np
import polars as pl
import pytest
from tick_v2_example import PROJECT, commit, state_paths, write_queries, write_shards_table

from hmrec.r6_search.records import commit_folder
from hmrec.recall_v2.sequential.infer import save_sequence_vectors
from hmrec.tick_v2.compare_check7 import (
    CheckRule,
    Roots,
    UserVectors,
    corrected_check_rows,
    overlap_text,
    r12_column_outcome,
    user_vector_outcome,
)
from hmrec.tick_v2.compare_full import FLOAT_SUMS, load_m2
from hmrec.vectors import UserItemVectors

ACCEPTANCE = load_m2(PROJECT.tick_config_file)
RULE = CheckRule(ACCEPTANCE.raw["check7"], FLOAT_SUMS, ACCEPTANCE.number("float_sums_relative"))
BUYERS, WARM = [1, 3, 4, 6], [1, 3, 4]
STEP = 2.0**-24  # one float32 step below 1.0, at values in [0.5, 1)
BASE = 1000
ITEMS = np.array([[0.5, 0.25], [0.125, 0.5]], dtype=np.float32)


def vectors(customers: list[int], shifted: tuple[int, ...], step: float) -> UserItemVectors:
    """Every customer's vector (0.5, 0.25), the first element moved by `step` for `shifted`."""
    users = np.array([[0.5 + (step if c in shifted else 0.0), 0.25] for c in customers],
                     dtype=np.float32)  # fmt: skip
    return UserItemVectors(np.array(customers, dtype=np.int32), users,
                           np.arange(2, dtype=np.int32), ITEMS)  # fmt: skip


def commit_vectors(root: Path, week: str, found: UserItemVectors) -> None:
    """prerank/<week>/r12_vectors, committed as the table's step commits it."""
    staged = root / ".staging" / f"r12-{week}"
    save_sequence_vectors(found, staged, week)
    commit_folder(staged, root / "prerank" / week / "r12_vectors",
                  {"fold": week, "model_sha256": "m" * 64})  # fmt: skip


def table(shifted: tuple[int, ...] = (), step: float = STEP, other: float = 1.0) -> pl.DataFrame:
    """Two candidates a buyer; seq_dot 0.5 (missing for the buyer without a vector)."""
    rows = []
    for customer in BUYERS:
        dot = float("nan") if customer == 6 else 0.5 + (step if customer in shifted else 0.0)
        rows += [(BASE + customer, article, dot, 1.0) for article in (0, 1)]
    frame = pl.DataFrame(rows, orient="row", schema={
        "query_id": pl.Int32, "article_idx": pl.Int32, "seq_dot": pl.Float32,
        "pop_rank": pl.Float32})  # fmt: skip
    last = pl.int_range(pl.len()) == pl.len() - 1
    return frame.with_columns(
        pl.when(last).then(pl.lit(other, pl.Float32)).otherwise("pop_rank").alias("pop_rank")
    )


def write_bucket(
    tmp_path: Path, shifted: tuple[int, ...], step: float = STEP, other: float = 1.0,
    item_shift: float = 0.0,
) -> Roots:  # fmt: skip
    """The T4 tick (two shards), the K tick's buyers' view and the check state."""
    t4 = state_paths(tmp_path, "s6m2-pipeline-20200916-a1")
    close = state_paths(tmp_path, "s6m2-pipeline-20200923-a1")
    check = state_paths(tmp_path, "s6m2-pipeline-check")
    write_shards_table(t4, {"S01": [0, 1, 2, 3], "S02": [4, 5, 6, 7]}, BASE)
    # S01 holds a customer who is no buyer (2): the comparison leaves it out.
    commit_vectors(t4.state_root, "S01", vectors([1, 2, 3], shifted, step))
    moved = UserItemVectors(
        np.array([4], dtype=np.int32),
        np.array([[0.5, 0.25]], np.float32),
        np.arange(2, dtype=np.int32),
        ITEMS + np.float32(item_shift),
    )
    commit_vectors(t4.state_root, "S02", moved)
    commit_vectors(check.state_root, "T4", vectors(WARM, (), 0.0))
    for paths in (close, check):
        write_queries(paths, "T4", BUYERS, BASE)
    for folder in ACCEPTANCE.raw["check7"]["folders"]:
        mine, theirs = table(shifted, step, other), table()
        if folder not in RULE.folders_with_r12():
            theirs = theirs.drop("seq_dot")
            mine = theirs
        commit(close.state_root / folder, {"part-00000.parquet": mine}, {"week": "T4"})
        commit(check.state_root / folder, {"part-00000.parquet": theirs}, {"week": "T4"})
    return Roots(t4.state_root, close.state_root, check.state_root)


def outcomes(rows: list[dict[str, str]]) -> dict[str, str]:
    """Compared -> passed."""
    return {row["compared"]: row["passed"] for row in rows}


def test_one_float_step_of_r12_passes_and_names_the_buyer(tmp_path: Path) -> None:
    rows = corrected_check_rows(write_bucket(tmp_path, (3,)), RULE, "T4")
    assert "no" not in outcomes(rows).values()
    found = {row["compared"]: row["measured"] for row in rows}
    # 3 warm buyers x 2 elements; customer 3's first element is one step away.
    users = next(text for name, text in found.items() if name.startswith("T4's buyers' vectors"))
    assert users.startswith(
        "3 warm buyers on both paths; the vectors of 1 differ (1 of 6 elements)"
    )
    assert repr(STEP) in users
    # Its two candidates' seq_dot differ too: the same one buyer on both sides.
    dots = found["prerank/T4/table: seq_dot"]
    assert dots.startswith("2 of 8 rows differ, in 1 of 4 buyers") and dots.endswith("only 0")
    assert found["the buyers that differ: prerank/T4/table"] == (
        "buyers whose vector differs 1; buyers whose seq_dot differs 1; in both 1; only the "
        "first 0; only the second 0"
    )
    assert found["the R12 checkpoint every path loaded"].startswith("distinct sha256 1")
    # The query list, the 11 folders (3 of them in two rows), and point 1's 3 + 3 rows.
    assert len(rows) == 1 + 11 + 3 + 3 + 3


def test_a_difference_beyond_tol_fails(tmp_path: Path) -> None:
    rows = outcomes(corrected_check_rows(write_bucket(tmp_path, (3,), step=3.0e-6), RULE, "T4"))
    failed = {name for name, passed in rows.items() if passed == "no"}
    assert {name.split(":")[0] for name in failed if "seq_dot" in name} == set(
        RULE.folders_with_r12()
    )
    assert any(name.startswith("T4's buyers' vectors") for name in failed)


def test_another_column_or_the_item_vectors_that_differ_fail(tmp_path: Path) -> None:
    column = outcomes(corrected_check_rows(write_bucket(tmp_path / "a", (), other=2.0), RULE, "T4"))
    assert column["prerank/T4/table: every column but seq_dot"] == "no"
    assert column["prerank/T4/table: seq_dot"] == "yes"
    items = corrected_check_rows(write_bucket(tmp_path / "b", (), item_shift=STEP), RULE, "T4")
    row = next(row for row in items if row["compared"].startswith("item vectors"))
    assert row["passed"] == "no" and "['S02']" in row["measured"]


def test_other_warm_buyers_fail() -> None:
    check = vectors(WARM, (), 0.0)
    mine = UserVectors(np.array([1, 3], dtype=np.int32), check.user_vectors[:2])
    outcome, differing = user_vector_outcome(mine, check, 1.0e-6)
    assert not outcome.passed and differing.size == 0


def test_a_value_missing_on_one_path_only_fails() -> None:
    mine, theirs = table(), table()
    mine = mine.with_columns(
        pl.when(pl.col("query_id") == BASE + 6).then(0.5).otherwise("seq_dot").cast(pl.Float32)
        .alias("seq_dot")
    )  # fmt: skip
    outcome, queries = r12_column_outcome(mine, theirs, RULE)
    # Buyer 6's two rows are missing in the check only.
    assert not outcome.passed and queries.tolist() == [BASE + 6]
    assert outcome.measured.endswith("missing on one path only 2")
    same, none = r12_column_outcome(theirs, theirs, RULE)
    assert same.passed and none.size == 0


def test_tol_grows_with_the_value_above_one() -> None:
    keys = {"query_id": [1, 1], "article_idx": [1, 2]}
    theirs = pl.DataFrame({**keys, "seq_dot": [10.0, 0.5]})
    # 9e-6 at 10.0 is within 1e-6 x 10; the same step at 0.5 is not within 1e-6 x 1.
    assert r12_column_outcome(
        pl.DataFrame({**keys, "seq_dot": [10.000009, 0.5]}), theirs, RULE)[0].passed  # fmt: skip
    assert not r12_column_outcome(
        pl.DataFrame({**keys, "seq_dot": [10.0, 0.500009]}), theirs, RULE)[0].passed  # fmt: skip


def test_the_overlap_is_told_by_counts() -> None:
    text = overlap_text(("vector", np.array([1, 2, 3])), ("dot", np.array([2, 5])))
    assert text == "vector 3; dot 2; in both 1; only the first 2; only the second 1"


def test_the_tolerance_is_the_rehearsals() -> None:
    import yaml  # noqa: PLC0415

    kaggle = yaml.safe_load((PROJECT.project_root / "configs/v2/kaggle.yaml").read_text())
    assert RULE.tolerance == pytest.approx(kaggle["rehearsal"]["tolerance"]["relative"], abs=0)
