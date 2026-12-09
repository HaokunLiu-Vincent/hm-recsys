"""The pure comparisons and measures of v2-s5-m0 (hmrec.final_test; docs/proposal.md §5.14).

Each example is small enough to compute by hand; the comments say how.
"""

from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import polars as pl
import pytest

from hmrec.final_test import evaluate, predictions, rehearsal, table
from hmrec.final_test.context import FinalTestRun
from hmrec.final_test.eval_settings import load_eval_settings
from hmrec.paths import get_paths
from hmrec.ranking.records import write_once
from hmrec.recall_search.measure import WeekLabels

# Two queries: 10 bought articles 1 and 2 (article 1 is new), 11 bought article 5; query 11's
# customer has no history.
LABELS = WeekLabels(
    query_ids=np.array([10, 11], dtype=np.int32),
    label_query=np.array([10, 10, 11], dtype=np.int32),
    label_keys=np.array([(10 << 32) | 1, (10 << 32) | 2, (11 << 32) | 5], dtype=np.int64),
    label_rows=np.array([0, 0, 1], dtype=np.int64),
    new_article=np.array([True, False, False]),
    no_history=np.array([False, True]),
)


def test_compare_frames_is_exact_but_for_the_float_sums() -> None:
    a = pl.DataFrame({"q": [1, 2], "f": [1.0, float("nan")], "s": [0.5, 2.0]})
    b = pl.DataFrame({"q": [1, 2], "f": [1.0, float("nan")], "s": [0.5, 2.0000001]})
    # s differs by 1e-7 / max(1, 2) = 5e-8 in one value.
    count, largest = rehearsal.compare_frames(a, b, ("s",), 1e-6)
    assert count == 1 and largest == pytest.approx(5e-8, rel=1e-3)
    with pytest.raises(ValueError, match="above"):
        rehearsal.compare_frames(a, b, ("s",), 1e-9)
    with pytest.raises(ValueError, match="must be equal"):
        rehearsal.compare_frames(a, b.with_columns(pl.Series("q", [1, 3])), ("s",), 1e-6)
    with pytest.raises(ValueError, match="missing"):
        rehearsal.float_differences(np.array([1.0, np.nan]), np.array([1.0, 2.0]))


def test_pooled_recall_is_the_mean_over_queries_of_the_share_of_labels_listed() -> None:
    # Listed: (10, 1) hits 1 of 2 labels of query 10, (11, 5) hits query 11's only label:
    # (1/2 + 1) / 2 queries = 0.75.
    query_ids = np.array([10, 10, 11, 11])
    articles = np.array([1, 3, 5, 6])
    assert rehearsal.pooled_recall(query_ids, articles, LABELS) == pytest.approx(0.75)
    assert rehearsal.relative_difference(0.75, 0.75) == 0.0
    assert rehearsal.relative_difference(0.76, 0.8) == pytest.approx(0.05)


def test_seq_dot_agreement() -> None:
    kept = np.array([1.0, 2.0, np.nan, 4.0])
    # The same values: correlation 1, no difference.
    assert rehearsal.seq_dot_agreement(kept, kept.copy())[:2] == (pytest.approx(1.0), 0.0)
    moved = np.array([1.0, 2.0, np.nan, 4.4])
    correlation, mean_gap, largest = rehearsal.seq_dot_agreement(kept, moved)
    # |differences| 0, 0, 0.4 over the mean |kept| 7/3: mean 0.4/3 / (7/3) = 0.4/7.
    assert mean_gap == pytest.approx(0.4 / 7) and largest == pytest.approx(0.4)
    assert correlation < 1.0
    with pytest.raises(ValueError, match="missing pairs"):
        rehearsal.seq_dot_agreement(kept, np.array([1.0, np.nan, 3.0, 4.0]))


def test_part_orders_make_each_top_k() -> None:
    keys = {"query_id": [7, 7, 7], "article_idx": [1, 2, 3]}
    wide = pl.DataFrame({**keys, "prerank_rank": [3, 1, 2], "rrf_score": [0.1, 0.3, 0.3],
                         "best_rank": [1, 5, 2]})  # fmt: skip
    lgb = pl.DataFrame({**keys, "score": [0.9, 0.1, 0.5]})
    dcn = pl.DataFrame({**keys, "score": [-1.0, 1.0, 0.0]})
    orders = predictions.part_orders(wide, (lgb, dcn), (0.5, 0.5), 2)
    top = {name: frame["article_idx"].to_list() for name, frame in orders.items()}
    assert top["lightgbm"] == [1, 3] and top["dcnv2"] == [2, 3] and top["prerank"] == [2, 3]
    # RRF: 0.3 ties between 2 and 3, the better best_rank (2) wins: 3 then 2.
    assert top["rrf"] == [3, 2]
    # Within-query z (population std): lgb z = (1.2247, -1.2247, 0), dcn z = (-1.2247, 1.2247,
    # 0): every blend is 0, so the ties go by article_idx: 1, 2.
    assert top["blend"] == [1, 2]
    with pytest.raises(ValueError, match="not aligned"):
        predictions.part_orders(wide, (lgb.reverse(), dcn), (0.5, 0.5), 2)


def test_the_blend_weights_come_from_the_lock_with_its_form_checked() -> None:
    lock = {"blend": {"arms": ["lightgbm", "dcnv2"], "weights": [0.5, 0.5],
                      "normalisation": "within_query_zscore",
                      "tie_order": "article_idx_ascending"}}  # fmt: skip
    assert predictions.blend_weights(lock) == (0.5, 0.5)
    with pytest.raises(ValueError, match="is not"):
        predictions.blend_weights({"blend": {**lock["blend"], "normalisation": "raw"}})


def test_stage_sums_and_values() -> None:
    union = pl.DataFrame({"query_id": [10, 10, 11], "article_idx": [1, 2, 9]})
    panel = pl.DataFrame({"query_id": [10, 11], "article_idx": [1, 9]})
    sums_union = evaluate.stage_sums(union, LABELS)
    sums_panel = evaluate.stage_sums(panel, LABELS)
    # The union holds both labels of query 10 (recall 1) and none of 11: (1 + 0) / 2 = 0.5;
    # the panel holds one of 10's two: 0.25. New article 1 is in both (1 of 1 new label).
    assert sums_union["recall_sum"] == 1.0 and sums_panel["recall_sum"] == 0.5
    assert sums_union["new_hits"] == sums_panel["new_hits"] == 1.0
    values = evaluate.stage_values(sums_union, sums_panel)
    assert values["union_recall_800"]["all"] == 0.5 and values["panel_recall_300"]["all"] == 0.25
    assert values["retention"]["all"] == 0.5 and values["retention"]["new_article"] == 1.0
    assert values["union_recall_800"]["no_history"] == 0.0
    # Query 11 (no history) has no listed label: its retention is 0 / 0, NaN.
    assert np.isnan(values["retention"]["no_history"])


def order_row(week: str, name: str, total: float, count: int) -> dict[str, str]:
    return evaluate.row(week, "order", name, "all", count, total, total / count)


def test_the_verdicts_apply_the_config_by_rule() -> None:
    config = load_eval_settings(get_paths().final_eval_config_file)
    weeks = ("T1", "T2", "T3", "T4")
    rows = []
    for week in weeks:
        # 100 queries a week: v1 0.0300, LightGBM 0.0309 (+3%), the blend 0.0312 (+0.97%).
        rows += [order_row(week, "v1", 3.0, 100), order_row(week, "lightgbm", 3.09, 100),
                 order_row(week, "blend", 3.12, 100)]  # fmt: skip
    verdicts = {row["name"]: row for row in evaluate.verdict_rows(config, rows, weeks)}
    assert verdicts["lightgbm_over_v1"]["verdict"] == "inside"
    assert verdicts["blend_over_lightgbm"]["verdict"] == "inside"
    assert verdicts["the_blend_holds"]["verdict"] == "false"  # +0.97% < 1%
    assert verdicts["v2_is_above_v1"]["verdict"] == "true"  # +4%, all four weeks
    assert verdicts["submission"]["verdict"] == "blend"
    pooled = evaluate.pooled_rows(rows, weeks)
    blend = [row for row in pooled if row["name"] == "blend" and row["week"] != "weekly_mean"]
    assert float(blend[0]["value"]) == pytest.approx(0.0312)


def test_the_t_table_stops_only_for_a_gross_break() -> None:
    weeks = ("V1", "V2", "V3", "V4", "T1", "T2", "T3", "T4")
    run = cast(FinalTestRun, SimpleNamespace(
        settings=SimpleNamespace(targets=("T1", "T2", "T3", "T4")),
        m0=SimpleNamespace(lock=SimpleNamespace(quotas={"r1": 100})),
    ))  # fmt: skip
    normal = {"missing_rate": "0.5", "min": "0.0", "max": "1.0"}
    stats = {week: {"c": dict(normal)} for week in weeks}
    values = {week: {"r1 rows a query": 100.0} for week in weeks}
    assert table.gross_breaks(run, stats, values) == []
    stats["T2"]["c"] = {"missing_rate": "1.0", "min": "", "max": ""}
    stats["T3"]["c"] = {"missing_rate": "0.1", "min": "2.0", "max": "2.0"}
    values["T4"]["r1 rows a query"] = 0.0
    assert table.gross_breaks(run, stats, values) == [
        "T2: c is all missing",
        "T3: c is constant",
        "T4: r1 has no rows",
    ]
    # A column already constant in a V week is not a break.
    stats["V2"]["c"] = {"missing_rate": "0.1", "min": "3.0", "max": "3.0"}
    assert "T3: c is constant" not in table.gross_breaks(run, stats, values)
    rows = table.table_rows(run, values)
    assert rows[0]["outside_v_range"] == "T4"


def test_the_rehearsals_records_skip_the_quotes_of_v1_in_the_baselines(tmp_path: Path) -> None:
    # Stage 4's baselines table also quotes v1's records (orders "v1_record_*"), which the
    # evaluation does not measure again; the lock's check and v1's quote come from their files.
    final, ranking = tmp_path / "final", tmp_path / "ranking"
    sums = ("run", "target", "point", "slice", "queries", "ap_sum")
    write_once(final / "results" / "final_sums_lock-blend.csv", sums, [
        {"run": "lock-blend", "target": "V4", "point": "0", "slice": "all", "queries": "4",
         "ap_sum": "1.0"},
        {"run": "lock-lightgbm-alone", "target": "V4", "point": "0", "slice": "all",
         "queries": "4", "ap_sum": "0.8"},
    ])  # fmt: skip
    write_once(final / "results" / "final_sums_lock-dcn.csv", sums, [
        {"run": "lock-dcnv2", "target": "V4", "point": "3", "slice": "all", "queries": "4",
         "ap_sum": "0.4"},
    ])  # fmt: skip
    baselines = ("week", "order", "slice", "queries", "ap_sum", "map_at_k", "k")
    write_once(ranking / "results" / "baselines_labels.csv", baselines, [
        {"week": "V4", "order": "prerank", "slice": "all", "queries": "4", "ap_sum": "0.2",
         "map_at_k": "0.05", "k": "12"},
        {"week": "V4", "order": "v1_record_stage_1", "slice": "all", "queries": "", "ap_sum": "",
         "map_at_k": "0.03", "k": "12"},
    ])  # fmt: skip
    config = tmp_path / "ranking.yaml"
    config.write_text("baselines: {v1_record: {v2_runtime: {weeks: {V4: 0.0347}}}}\n")
    states = {"final": SimpleNamespace(state_root=final),
              "ranking": SimpleNamespace(state_root=ranking)}  # fmt: skip
    m0 = SimpleNamespace(paths=SimpleNamespace(ranking_config_file=config))
    run = cast(FinalTestRun, SimpleNamespace(state=states.__getitem__, m0=m0))
    assert evaluate.lock_record(run, "V4") == {
        ("blend", "all"): 0.25, ("lightgbm", "all"): 0.2, ("dcnv2", "all"): 0.1,
        ("prerank", "all"): 0.05, ("v1", "all"): 0.0347,
    }  # fmt: skip
