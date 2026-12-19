"""The rule of full-k of 2026-12-19 (hmrec.tick_v2.compare_k; the part full-k2).

Two made-up runs of one shard: the folders are committed by hmrec.r6_search.records.commit_folder
and their parts written as parquet, as every step writes them. The values are small enough to
check by hand; each test says how its expected values were computed.
"""

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from hmrec.r6_search.records import commit_folder
from hmrec.tick_v2.compare_k import (
    Correlation,
    KRule,
    Runs,
    Tally,
    compare_shared,
    differing_lists,
    exact_column,
    first_steps,
    judged_rows,
    tally_runs,
    top12_statistics,
    values_differ,
)

FOLDERS = {
    "lists": ["search/{week}/r1_popularity"],
    "r5": "search/{week}/r5_wals",
    "table": "prerank/{week}/table",
    "panel": "prerank_search/m0-panels/{week}",
    "wide": "ranking/{week}/wide",
}


def rule() -> KRule:
    """The config's form with one list, one derived column a table, and the thresholds."""
    raw = {
        "exact_lists": ["r1_popularity"],
        "r5_list": "r5_wals",
        "table": FOLDERS["table"],
        "wide": FOLDERS["wide"],
        "panel": FOLDERS["panel"],
        "scores": {"lightgbm": "final_test/lgb_scores/{week}"},
        "derived": {"table": ["seq_dot"], "wide": ["prerank_score"]},
        "derived_min_correlation": 0.999,
        "derived_max_mean_abs_difference": 1.0e-3,
        "steps": [
            "r5_list",
            "table_rows",
            "table_derived",
            "panel_rows",
            "wide_derived",
            "lightgbm_scores",
        ],
    }
    return KRule(raw, ("item_price_mean_4w",), 1.0e-6, 0.9999)


def commit(root: Path, folder: str, frame: pl.DataFrame) -> None:
    """One committed folder of one part."""
    staged = root / ".staging" / folder.replace("/", "_")
    staged.mkdir(parents=True)
    frame.write_parquet(staged / "part-00000.parquet")
    commit_folder(staged, root / folder, {"week": "test"})


def lists(rows: list[tuple[int, int, int]]) -> pl.DataFrame:
    """(query_id, article_idx, rank) rows with int32 keys."""
    return pl.DataFrame(
        rows, schema={"query_id": pl.Int32, "article_idx": pl.Int32, "rank": pl.Int32}, orient="row"
    )


def write_run(root: Path, week: str, seq: tuple[float, float], r5_article: int) -> None:
    """One run's folders of a week: query 10 (customer 0) and 11 (customer 1)."""
    commit(root, FOLDERS["lists"][0].format(week=week), lists([(10, 1, 1), (11, 1, 1)]))
    commit(root, FOLDERS["r5"].format(week=week), lists([(10, r5_article, 1), (11, 3, 1)]))
    table = pl.DataFrame(
        {
            "query_id": [10, 10, 11],
            "article_idx": [1, 2, 1],
            "pop_rank": [1.0, float("nan"), 1.0],
            "item_price_mean_4w": [0.5, 0.25, 0.5],
            "seq_dot": [seq[0], 0.2, seq[1]],
        }
    ).with_columns(pl.col("query_id", "article_idx").cast(pl.Int32))
    commit(root, FOLDERS["table"].format(week=week), table)
    commit(root, FOLDERS["panel"].format(week=week), table.select("query_id", "article_idx"))
    wide = table.select("query_id", "article_idx", pl.col("seq_dot").alias("prerank_score"))
    commit(root, FOLDERS["wide"].format(week=week), wide)
    scores = table.select("query_id", "article_idx", pl.lit(1.0).alias("score"))
    commit(root, f"final_test/lgb_scores/{week}", scores)


def test_two_runs_that_differ_only_in_a_derived_column_pass_points_1_and_2(
    tmp_path: Path,
) -> None:
    write_run(tmp_path / "mine", "S01", (0.5, 0.9), 3)
    write_run(tmp_path / "theirs", "K01", (0.5, 0.9000001), 3)
    runs = Runs((tmp_path / "mine", ("S01",)), (tmp_path / "theirs", "K01"), np.array([10, 11]))
    tally = tally_runs(runs, rule())
    rows = {row["compared"]: row for row in judged_rows(tally, rule(), 2)}
    # The lists and the other columns are equal; R5 keeps 2 of 2 pairs.
    assert rows["r1_popularity"]["passed"] == "yes"
    assert rows["table: the other columns"]["passed"] == "yes"
    assert rows["r5_wals"]["passed"] == "yes" and "2 of 2 pairs" in rows["r5_wals"]["measured"]
    # seq_dot differs for query 11 only: it is the first step that differs there.
    assert tally.steps["table_derived"] == {11}
    assert first_steps(tally, {11}, rule().raw["steps"])["table_derived"] == 1


def test_a_list_or_another_column_that_differs_fails_point_1(tmp_path: Path) -> None:
    write_run(tmp_path / "mine", "S01", (0.5, 0.9), 3)
    write_run(tmp_path / "theirs", "K01", (0.5, 0.9), 4)
    runs = Runs((tmp_path / "mine", ("S01",)), (tmp_path / "theirs", "K01"), np.array([10, 11]))
    tally = tally_runs(runs, rule())
    rows = {row["compared"]: row for row in judged_rows(tally, rule(), 2)}
    # R5's first pair differs: 1 of v2-s5-m2's 2 pairs kept, below 0.9999.
    assert rows["r5_wals"]["passed"] == "no" and tally.steps["r5_list"] == {10}


def test_lists_compare_by_their_ordered_articles() -> None:
    first = lists([(1, 5, 1), (1, 6, 2), (2, 7, 1)])
    second = lists([(1, 6, 1), (1, 5, 2), (2, 7, 1), (3, 8, 1)])
    # Query 1's order is swapped; query 3 is in one run only.
    assert differing_lists(first, second) == {1, 3}
    text, differ = top12_statistics(first, second.filter(pl.col("query_id") < 3))
    # Queries 1 and 2: query 2 identical in order; both identical as sets; 3 shared / 2 queries.
    assert differ == {1} and "1 of 2 identical in order" in text and "2 identical as sets" in text
    assert "mean shared articles 1.5" in text


def test_values_and_float_sums() -> None:
    a = np.array([1.0, np.nan, 2.0])
    assert values_differ(a, np.array([1.0, np.nan, 2.5])).tolist() == [False, False, True]
    sums = pl.Series([1.0, float("nan")])
    assert exact_column(sums, pl.Series([1.0 + 1e-8, float("nan")]), True, 1e-6)
    assert not exact_column(sums, pl.Series([1.0 + 1e-8, float("nan")]), False, 1e-6)
    assert not exact_column(sums, pl.Series([1.0, 2.0]), True, 1e-6)


def test_the_correlation_of_a_derived_column() -> None:
    running = Correlation()
    running.add(np.array([1.0, 2.0, np.nan]), np.array([1.0, 2.0, np.nan]))
    running.add(np.array([3.0, 4.0]), np.array([3.0, np.nan]))
    value, gap = running.values()
    # Rows both hold: (1, 1), (2, 2), (3, 3): correlation 1, no difference; one row missing in
    # one run only.
    assert value == pytest.approx(1.0) and gap == 0.0 and running.mismatched == 1 and running.n == 3


def test_rows_only_one_run_holds_are_counted() -> None:
    tally = Tally()
    mine = pl.DataFrame({"query_id": [1, 1], "article_idx": [1, 2], "seq_dot": [0.1, 0.2]})
    theirs = pl.DataFrame({"query_id": [1, 1], "article_idx": [1, 3], "seq_dot": [0.1, 0.3]})
    compare_shared("table", (mine, theirs), rule(), tally)
    assert tally.only_one["table"] == (1, 1) and tally.steps["table_rows"] == {1}
