"""The measures of v2-s5-m3 (hmrec.depth_followup.evaluate; docs/proposal.md §5.16).

Each example is small enough to compute by hand; the comments say how. The stage sums are m1's
(hmrec.final_test.evaluate.stage_sums, which m3 may not import because it imports m1's door):
the test shows that m3's copy gives the same sums.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from hmrec.data.folds import load_fold_manifest
from hmrec.depth_followup import evaluate
from hmrec.depth_followup.evaluate import (
    comparisons_of,
    control_checks,
    control_sums,
    pooled_order_rows,
    pooled_sum_rows,
    seed_of_run,
    stage_record_checks,
    stage_sums,
    stage_values,
    usage_rows,
    value_row,
)
from hmrec.depth_followup.settings import ControlRecord, DepthSettings, load_depth_settings
from hmrec.final_test import evaluate as m1_evaluate
from hmrec.final_test.settings import Checked
from hmrec.paths import get_paths
from hmrec.recall_search.measure import WeekLabels

# Two queries: 10 bought articles 1 and 2 (article 1 is new), 11 bought article 5; query 11's
# customer has no history (as tests/unit/test_final_test_measures.py).
LABELS = WeekLabels(
    query_ids=np.array([10, 11], dtype=np.int32),
    label_query=np.array([10, 10, 11], dtype=np.int32),
    label_keys=np.array([(10 << 32) | 1, (10 << 32) | 2, (11 << 32) | 5], dtype=np.int64),
    label_rows=np.array([0, 0, 1], dtype=np.int64),
    new_article=np.array([True, False, False]),
    no_history=np.array([False, True]),
)


def keys(pairs: list[tuple[int, int]]) -> pl.DataFrame:
    return pl.DataFrame(pairs, schema={"query_id": pl.Int32, "article_idx": pl.Int32},
                        orient="row")  # fmt: skip


def test_the_stage_sums_are_m1s_and_the_stages_follow() -> None:
    # The union holds (10, 1), (10, 3), (11, 5): recall (1/2 + 1) / 2 = 0.75; the new label
    # (10, 1) is found: 1 of 1; query 11 (no history) found: 1 / 1.
    union = keys([(10, 1), (10, 3), (11, 5)])
    # The panel holds (10, 1) only: recall (1/2 + 0) / 2 = 0.25.
    panel = keys([(10, 1)])
    mine = stage_sums(union, LABELS)
    assert mine == m1_evaluate.stage_sums(union, LABELS)
    assert stage_sums(panel, LABELS) == m1_evaluate.stage_sums(panel, LABELS)
    values = stage_values(mine, stage_sums(panel, LABELS))
    assert values["union_recall"] == {"all": 0.75, "new_article": 1.0, "no_history": 1.0}
    assert values["panel_recall_300"] == {"all": 0.25, "new_article": 1.0, "no_history": 0.0}
    assert values["retention"]["all"] == pytest.approx(0.25 / 0.75)


def test_usage_counts_the_rows_beyond_the_shallow_depth() -> None:
    # Query 10's table: articles 1 (depth 800), 2 (1000), 3 (1500); query 11's: 5 (800).
    table = pl.DataFrame({"query_id": [10, 10, 10, 11], "article_idx": [1, 2, 3, 5],
                          "depth": [800, 1000, 1500, 800]},
                         schema={"query_id": pl.Int32, "article_idx": pl.Int32,
                                 "depth": pl.Int16})  # fmt: skip
    panel = keys([(10, 1), (10, 2), (11, 5)])  # one of three rows beyond 800
    frozen = keys([(10, 1), (10, 3), (11, 5)])  # (10, 1) and (11, 5) in common: 2 of 3
    tops = {42: keys([(10, 2), (11, 5)])}  # one of two Top-12 rows beyond 800
    rows = usage_rows("V1", (1500, 800), {"table": table, "panel": panel, "frozen_panel": frozen},
                      tops)  # fmt: skip
    found = {(row["name"], row["seed"], row["depth"]): float(row["value"]) for row in rows}
    assert found[("panel_rows_beyond_800", "", "1500")] == pytest.approx(1 / 3)
    assert found[("top12_rows_beyond_800", "42", "1500")] == pytest.approx(1 / 2)
    assert found[("panel_rows_in_800_panel", "", "1500")] == pytest.approx(2 / 3)
    # Rows a query: 4 / 2 at 1,500, 2 / 2 at 800.
    assert found[("table_rows", "", "1500")] == 2.0 and found[("table_rows", "", "800")] == 1.0


def test_a_panel_pair_outside_the_table_is_refused() -> None:
    table = pl.DataFrame({"query_id": [10], "article_idx": [1], "depth": [800]},
                         schema={"query_id": pl.Int32, "article_idx": pl.Int32,
                                 "depth": pl.Int16})  # fmt: skip
    with pytest.raises(ValueError, match="not in the table"):
        usage_rows("V1", (1500, 800), {"table": table, "panel": keys([(10, 9)]),
                                       "frozen_panel": keys([])}, {})  # fmt: skip


def test_the_lookup_counts_what_a_join_counts() -> None:
    # A random table of 40 queries x up to 30 articles, its panel, a frozen panel and a Top-12:
    # the usage rows (by binary search over the sorted keys) equal the counts of polars joins
    # (the code before the memory fix of 2026-12-17).
    generator = np.random.default_rng(7)
    pairs = [(query, article) for query in range(40) for article in range(30)
             if generator.random() < 0.7]  # fmt: skip
    order = generator.permutation(len(pairs))
    table = pl.DataFrame({"query_id": [pairs[i][0] for i in order],
                          "article_idx": [pairs[i][1] for i in order],
                          "depth": generator.choice([800, 1000, 1500], size=len(pairs))},
                         schema={"query_id": pl.Int32, "article_idx": pl.Int32,
                                 "depth": pl.Int16})  # fmt: skip
    panel = table.sample(fraction=0.4, seed=1).select("query_id", "article_idx")
    frozen = table.filter(pl.col("depth") <= 800).sample(fraction=0.5, seed=2).select(
        "query_id", "article_idx")  # fmt: skip
    top = panel.sample(fraction=0.3, seed=3)
    rows = usage_rows("V1", (1500, 800), {"table": table, "panel": panel, "frozen_panel": frozen},
                      {42: top})  # fmt: skip
    found = {(row["name"], row["seed"]): float(row["count"]) for row in rows}
    joined = panel.join(table, on=["query_id", "article_idx"], how="left")
    top_joined = top.join(table, on=["query_id", "article_idx"], how="left")
    assert found[("panel_rows_beyond_800", "")] == int((joined["depth"] > 800).sum())
    assert found[("top12_rows_beyond_800", "42")] == int((top_joined["depth"] > 800).sum())
    common = panel.join(frozen, on=["query_id", "article_idx"], how="semi").height
    assert found[("panel_rows_in_800_panel", "")] == common


def test_the_lookup_refuses_a_pair_twice_and_a_top_pair_outside_the_table() -> None:
    table = pl.DataFrame({"query_id": [10, 10], "article_idx": [1, 1], "depth": [800, 900]},
                         schema={"query_id": pl.Int32, "article_idx": pl.Int32,
                                 "depth": pl.Int16})  # fmt: skip
    with pytest.raises(ValueError, match="twice in the table"):
        evaluate.depth_lookup(table, "V1")
    lookup = evaluate.depth_lookup(table.head(1), "V1")
    assert evaluate.depths_of(lookup, keys([(10, 1)]), "V1").tolist() == [800]
    with pytest.raises(ValueError, match="not in the table"):
        evaluate.depths_of(lookup, keys([(10, 1), (11, 1)]), "V1")


def order(week: str, seed: str, name: str, sums: tuple[float, float]) -> dict[str, str]:
    queries, total = sums
    return value_row(week, 1500, ("order", "lightgbm", seed, name),
                     (queries, total, total / queries))  # fmt: skip


def test_the_orders_pool_by_query_and_the_sums_add() -> None:
    # V1: 2 queries with AP sum 0.1; V2: 3 queries with AP sum 0.2: pooled 0.3 / 5 = 0.06.
    rows = [order("V1", "42", "all", (2, 0.1)), order("V2", "42", "all", (3, 0.2))]
    pooled = pooled_order_rows(rows, ["V1", "V2"])
    assert [(row["week"], float(row["value"])) for row in pooled] == [
        ("V1+V2", pytest.approx(0.06))
    ]
    sums = [value_row(week, 1500, ("stage_sum", name, "", key), (0, total, total))
            for week in ("V1", "V2") for name in ("union", "panel")
            for key, total in stage_sums(keys([(10, 1), (11, 5)]), LABELS).items()]  # fmt: skip
    stages = {(row["name"], row["slice"]): float(row["value"])
              for row in pooled_sum_rows(sums, ["V1", "V2"]) if row["kind"] == "stage"}  # fmt: skip
    # Each week: (1/2 + 1) / 2 = 0.75; pooled the same.
    assert stages[("union_recall", "all")] == pytest.approx(0.75)


def test_the_seed_of_a_record_run() -> None:
    assert seed_of_run("lock-lightgbm") == 42
    assert seed_of_run("S2-f1-seed43") == 43
    with pytest.raises(ValueError):
        seed_of_run("blend-C-id-seed42")


def tiny_settings(tmp_path: Path) -> DepthSettings:
    paths = get_paths()
    real = load_depth_settings(paths.depth_followup_config_file,
                               load_fold_manifest(paths.fold_manifest_file),
                               paths.project_root)  # fmt: skip
    header = "run,target,point,slice,queries,ap_sum\n"
    lines = [
        "lock-lightgbm,V1,600,all,2,0.1",
        "lock-lightgbm,V2,600,all,3,0.2",
        "lock-lightgbm,V1,400,all,2,9.0",
    ]
    (tmp_path / "s42.csv").write_text(header + "\n".join(lines) + "\n", encoding="utf-8")
    control = ControlRecord((Checked("s42.csv", ""),), {42: 0.06}, Checked("t.csv", ""), {})
    targets = {"V": ("V1", "V2"), "T": real.targets["T"]}
    return replace(real, control=control, targets=targets, seeds={"V": (42,), "T": (42,)})


def test_the_control_is_read_at_the_read_trees_and_checked(tmp_path: Path) -> None:
    settings = tiny_settings(tmp_path)
    sums = control_sums(settings, tmp_path, "V")
    # The row at 400 trees is not the control's.
    assert sums == {(42, "V1", "all"): (0.1, 2.0), (42, "V2", "all"): (0.2, 3.0)}
    assert control_checks(settings, sums, "V", "eval-V")[0]["passed"] == "True"
    wrong = replace(settings, control=replace(settings.control, v_pooled={42: 0.061}))
    with pytest.raises(ValueError, match="pools to"):
        control_checks(wrong, sums, "V", "eval-V")


def test_the_comparison_is_the_mean_over_seeds_and_weeks(tmp_path: Path) -> None:
    sums = {(42, week, name): values for name in ("all", "new_article")
            for week, values in (("V1", (0.1, 2.0)), ("V2", (0.2, 3.0)))}  # fmt: skip
    rows = [order(week, "42", name, values) for name in ("all", "new_article")
            for week, values in (("V1", (2, 0.12)), ("V2", (3, 0.18)))]  # fmt: skip
    rows += pooled_order_rows(rows, ["V1", "V2"])
    found = comparisons_of(rows, sums, ["V1", "V2"], [42])["all"]
    # Measured (0.12 + 0.18) / 5 = 0.06, the control 0.3 / 5 = 0.06: d = 0. V1 is higher
    # (0.06 > 0.05), V2 lower (0.06 < 0.0667).
    assert found.difference == pytest.approx(0.0)
    assert found.weeks_higher == 1


def test_the_stages_at_800_must_equal_their_records() -> None:
    rows = [value_row("V1", 800, ("stage", "union_recall", "", "all"), (0, 0.5, 0.5))]
    record = {("V1", "union_recall", "all"): 0.5}
    assert stage_record_checks(record, rows, 800, "eval-V")[0]["passed"] == "True"
    with pytest.raises(ValueError, match="record"):
        stage_record_checks({("V1", "union_recall", "all"): 0.5 + 1e-9}, rows, 800, "eval-V")
    with pytest.raises(ValueError, match="not computed"):
        stage_record_checks({("V2", "union_recall", "all"): 0.5}, rows, 800, "eval-V")
    assert evaluate.STAGE_RECORD_TOLERANCE == 1.0e-12
