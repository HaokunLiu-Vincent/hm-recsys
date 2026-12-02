"""The tables and the prefix check of part C (hmrec.recall_diagnosis.tables, prefix_check)."""

import math
from pathlib import Path

import numpy as np
import pytest
from test_recall_diagnosis_measure import MAXIMA, week_inputs

from hmrec.locks import ALL_CHANNELS
from hmrec.recall_diagnosis.measure import Scenario, measure_week
from hmrec.recall_diagnosis.prefix_check import failed_rows, prefix_check_rows
from hmrec.recall_diagnosis.settings import MAX_PROFILE, V1_PROFILE
from hmrec.recall_diagnosis.tables import (
    MeasuredWeek,
    WeekSlices,
    customer_slice_rows,
    depth_name,
    depth_rows,
    miss_rows,
    overlap_rows,
    profile_name,
    profile_rows,
    share_texts,
    summarise,
)


def test_pooled_counts_every_query_once_and_the_weekly_mean_every_week_once() -> None:
    rows = summarise(["D1", "D2"], [np.array([1.0, 0.0, 0.0, 0.0]), np.array([1.0])])
    assert rows == [("D1", 4, 0.25), ("D2", 1, 1.0), ("pooled", 5, 0.4), ("weekly_mean", 5, 0.625)]
    empty = summarise(["D1", "D2"], [np.array([]), np.array([1.0])])
    assert empty[0] == ("D1", 0, None) and empty[-1] == ("weekly_mean", 1, None)
    assert share_texts([0, 1], [0, 2]) == ["", "0.5", "0.5", ""]


def two_weeks(tmp_path: Path) -> list[MeasuredWeek]:
    """The week of test_recall_diagnosis_measure twice, as D1 and D2."""
    v1 = {channel: 1 for channel in ALL_CHANNELS}
    scenarios = [
        *(Scenario(depth_name(c, MAXIMA[c]), {c: MAXIMA[c]}) for c in ALL_CHANNELS),
        Scenario(depth_name("r1_popularity", 1), {"r1_popularity": 1}),
        Scenario(profile_name(V1_PROFILE), v1, rrf=True),
        Scenario(profile_name(MAX_PROFILE), dict(MAXIMA), rrf=True),
    ]
    slices = WeekSlices(
        user_slice=np.array(["no_history", "recent_purchase", "recent_purchase"]),
        article_slice=np.array(
            ["established_article"] * 3 + ["zero_prior_sale"] + ["established_article"] * 2
        ),
        pool_class=np.array(["active_pool"] * 3 + ["not_sold_in_window"] + ["active_pool"] * 2),
        history_relation=np.array(["neither"] * 6),
    )
    weeks = []
    for name in ("D1", "D2"):
        folder = tmp_path / name
        folder.mkdir()
        inputs = week_inputs(folder)
        measures = measure_week(inputs, scenarios, (60, 2), 2)
        measures.fold = name
        weeks.append(MeasuredWeek(measures=measures, slices=slices))
    return weeks


def test_depth_and_profile_rows(tmp_path: Path) -> None:
    weeks = two_weeks(tmp_path)
    depth = depth_rows(weeks, {**{c: (MAXIMA[c],) for c in ALL_CHANNELS}, "r1_popularity": (1, 3)})
    r1_at_1 = {
        row["week"]: row
        for row in depth
        if row["channel"] == "r1_popularity" and row["cutoff"] == "1"
    }
    # Per-query recall 1/2, 0, 0 -> mean 1/6 in each week, pooled and weekly mean alike.
    assert float(r1_at_1["D1"]["recall"]) == math.fsum([0.5, 0.0, 0.0]) / 3
    assert r1_at_1["pooled"]["n_queries"] == "6"
    assert float(r1_at_1["pooled"]["candidates_per_query"]) == 1.0
    profiles = profile_rows(weeks, [(MAX_PROFILE, dict(MAXIMA))], 2)
    pooled = next(row for row in profiles if row["week"] == "pooled")
    # Union recall 1, 1/2, 1; candidates 4, 3, 4; no zero-hit query; RRF top 2: 1/2 each.
    assert float(pooled["union_recall"]) == 2.5 / 3
    assert float(pooled["candidates_per_query"]) == 11 / 3
    assert float(pooled["zero_hit_share"]) == 0.0
    assert float(pooled["rrf_recall"]) == 0.5 and pooled["rrf_top"] == "2"
    assert pooled["quotas"].startswith('{"r1_popularity": 3, "r2_repurchase": 1')


def test_overlap_slice_and_miss_rows(tmp_path: Path) -> None:
    weeks = two_weeks(tmp_path)
    overlap = {(r["channel"], r["week"]): r for r in overlap_rows(weeks, MAXIMA)}
    assert float(overlap[("r1_popularity", "D1")]["unique_candidates_per_query"]) == 2 / 3
    assert float(overlap[("r1_popularity", "D1")]["unique_label_recall"]) == 0.5 / 3
    assert float(overlap[("r1_popularity", "pooled")]["mean_channels_per_candidate"]) == 10 / 6
    assert float(overlap[("union", "D2")]["mean_channels_per_candidate"]) == 16 / 11
    assert overlap[("union", "D2")]["unique_label_recall"] == ""
    customers = customer_slice_rows(weeks, MAXIMA)
    recent = {
        (r["measure"], r["quotas"], r["week"]): r
        for r in customers
        if r["slice"] == "recent_purchase"
    }
    # Queries 11 and 12 are recent: share 2/3; union at the maxima recall (1/2 + 1) / 2.
    row = recent[("union", MAX_PROFILE, "pooled")]
    assert (row["n"], float(row["share"]), float(row["recall"])) == ("4", 2 / 3, 0.75)
    misses = {(r["dimension"], r["category"], r["week"]): r for r in miss_rows(weeks)}
    # The one missed label per week is (11, 10): zero prior sale, not sold, neither.
    zero = misses[("article_slice", "zero_prior_sale", "pooled")]
    assert (zero["n_labels"], zero["n_missed"], float(zero["miss_rate"])) == ("2", "2", 1.0)
    assert float(zero["share_of_misses"]) == 1.0
    established = misses[("article_slice", "established_article", "D1")]
    assert (established["n_missed"], float(established["miss_rate"])) == ("0", 0.0)
    assert misses[("pool_class", "not_sold_in_window", "D2")]["n_missed"] == "1"


def test_the_prefix_check_marks_exact_inside_and_outside() -> None:
    quotas = {channel: 100 for channel in ALL_CHANNELS}
    weeks: tuple[str, ...] = ("D1", "D2", "D3", "D4", "pooled")
    depth = [
        {"channel": c, "cutoff": "100", "week": w, "recall": "0.1"}
        for c in ALL_CHANNELS
        for w in weeks
    ]
    profiles = [
        {
            "profile": V1_PROFILE,
            "week": w,
            "union_recall": "0.25",
            "zero_hit_share": "0.5",
            "candidates_per_query": "300.0",
        }
        for w in weeks
    ]
    record: dict[str, dict[str, float]] = {
        f"{c}_recall@100": dict.fromkeys(weeks, 0.1) for c in ALL_CHANNELS
    }
    record["r5_wals_recall@100"] = dict.fromkeys(weeks, 0.1001)  # 0.1% away: inside
    record["union_recall_all"] = dict.fromkeys(weeks, 0.25)
    record["union_recall_all"]["D3"] = 0.2  # 25% away: outside
    record["zero_hit_query_share"] = dict.fromkeys(weeks, 0.4)  # reported only
    record["candidates_per_query_mean"] = dict.fromkeys(weeks, 300.0)
    rows = prefix_check_rows(depth, profiles, record, quotas, 0.01)
    by_key = {(r["quantity"], r["week"]): r for r in rows}
    assert by_key[("r1_popularity_recall@100", "D1")]["exact"] == "True"
    r5 = by_key[("r5_wals_recall@100", "pooled")]
    assert (r5["exact"], r5["inside"]) == ("False", "True")
    assert [(r["quantity"], r["week"]) for r in failed_rows(rows)] == [("union_recall_all", "D3")]
    assert by_key[("zero_hit_query_share", "D1")]["inside"] == ""
    with pytest.raises(KeyError):
        prefix_check_rows(depth[1:], profiles, record, quotas, 0.01)
