"""The signals of a full-customer week and the cost flags (hmrec.tick_v2.signals; v2-s6-m2).

The generation and wide-statistics tables are written with their writers' real headers
(stage 2-5's GENERATION_COLUMNS, stage 4's STATS_COLUMNS) by append_row; the values are made up and
small enough to check by hand.
"""

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from tick_v2_example import PROJECT, commit, state_paths, top_frame

from hmrec.cloud_costs import load_v2_cloud_config
from hmrec.csv_records import append_row
from hmrec.frozen_candidates.week import GENERATION_COLUMNS as FROZEN_COLUMNS
from hmrec.preranking.week import GENERATION_COLUMNS as PRERANK_COLUMNS
from hmrec.r6_search.records import part_table_file
from hmrec.tick_v2.monitoring import NOTHING, labelled_signals, same_week_signals
from hmrec.tick_v2.settings import load_tick_settings
from hmrec.tick_v2.signals import (
    WIDE_STATS_COLUMNS,
    CostPlan,
    cost_signals,
    generation_signals,
    plan_of,
    task_of,
    wide_signals,
)
from hmrec.tick_v2.view import TickView

CHANNELS = ("r1_popularity", "r5_wals")


def view_of(tmp_path: Path) -> TickView:
    """A view holding only what the signals read: the work state's paths and the lock's channels."""
    lock = SimpleNamespace(quotas=dict.fromkeys(CHANNELS, 100))
    view = SimpleNamespace(
        paths=state_paths(tmp_path, "s6m2-smoke-20200916-a1"),
        m0=SimpleNamespace(stage3=SimpleNamespace(lock=lock)),
    )
    return cast(TickView, view)


def write_step(view: TickView, table: str, shard: str, step: str, rows: int) -> None:
    """One row of a shard's generation table with its writer's whole header."""
    columns = FROZEN_COLUMNS if table == "frozen_generation" else PRERANK_COLUMNS
    row = dict.fromkeys(columns, "x") | {"step": step, "rows": str(rows)}
    append_row(part_table_file(view.paths, table, shard), columns, row)


def test_the_stages_rows_come_from_the_generation_tables(tmp_path: Path) -> None:
    view = view_of(tmp_path)
    for shard, (table, r1, r5) in {"S01": (300, 20, 30), "S02": (500, 40, 0)}.items():
        write_step(view, "prerank_generation", shard, "table", table)
        write_step(view, "frozen_generation", shard, "r1_popularity", r1)
        write_step(view, "frozen_generation", shard, "r5_wals", r5)
    values = {signal.name: signal.value for signal in generation_signals(view, ["S01", "S02"], 4)}
    # 800 table rows over 4 queries; R1 60 rows, R5 30 rows over the same 4 queries.
    assert values == {
        "candidates_per_query_800": 200.0,
        "rows_per_query:r1_popularity": 15.0,
        "rows_per_query:r5_wals": 7.5,
    }


def test_the_wide_columns_are_weighted_by_their_rows(tmp_path: Path) -> None:
    view = view_of(tmp_path)
    shards = {"S01": ("100", "10", "2.0"), "S02": ("300", "0", "4.0")}
    for shard, (rows, missing, mean) in shards.items():
        row = {
            "week": shard,
            "column": "item_price_mean_4w",
            "group": "F0",
            "rows": rows,
            "missing": missing,
            "missing_rate": "x",
            "min": "x",
            "max": "x",
            "mean": mean,
        }
        append_row(part_table_file(view.paths, "wide_stats", shard), WIDE_STATS_COLUMNS, row)
    values = {signal.name: signal.value for signal in wide_signals(view, list(shards))}
    # Missing: 10 of 400 rows. Mean over the present rows: (2.0 x 90 + 4.0 x 300) / 390.
    assert values["wide_missing_rate:item_price_mean_4w"] == pytest.approx(10 / 400)
    assert values["wide_mean:item_price_mean_4w"] == pytest.approx((2.0 * 90 + 4.0 * 300) / 390)


def test_the_wide_statistics_header_is_stage_4s() -> None:
    from hmrec.ranking.wide import STATS_COLUMNS  # noqa: PLC0415  (torch side; this file is too)

    assert WIDE_STATS_COLUMNS == STATS_COLUMNS


def cost_plan() -> CostPlan:
    """A plan of two tasks: a CPU task of 2 minutes and a GPU task of 4, prices 60 and 120 USD/h."""
    return CostPlan(
        {"o5-shard": 2.0, "o6-dcn": 4.0},
        1.5,
        (1.0, 2.0),
        {"cpu": 60.0, "gpu": 120.0},
        {"o5-shard": "cpu", "o6-dcn": "gpu"},
        0.03,
        {"o5-shard": 60.0, "o6-dcn": 30.0},
    )


def task_row(unit: str, status: str, seconds: float, run: str = "r1") -> dict[str, str]:
    """One try's row with the columns cost_signals reads."""
    return {
        "anchor": "2020-09-16",
        "attempt": "1",
        "unit": unit,
        "status": status,
        "run": run,
        "seconds": repr(seconds),
    }


def test_a_task_above_its_worst_minutes_raises_a_flag() -> None:
    rows = [task_row("o5-shard-s01", "done", 120.0), task_row("o5-shard-s02", "done", 240.0)]
    signals, alert = cost_signals(rows, ("2020-09-16", 1), cost_plan())
    raised = {signal.name: signal.raised for signal in signals}
    # Worst 2 x 1.5 = 3 minutes: 2 minutes passes, 4 minutes is flagged.
    assert raised["minutes:o5-shard-s01"] == NOTHING
    assert raised["minutes:o5-shard-s02"].startswith("flag")
    # 6 CPU minutes at 60 USD/h = 6 USD plus one run's fee: above the worst 2 USD -> the alert.
    tick = next(signal for signal in signals if signal.name == "tick_usd_so_far")
    assert tick.value == pytest.approx(6.03) and alert and tick.raised.startswith("alert tick_cost")


def test_the_tick_cost_counts_every_try_and_each_runs_fee() -> None:
    rows = [
        task_row("o5-shard-s01", "failed", 30.0, "r1"),
        task_row("o5-shard-s01", "done", 30.0, "r2"),
        task_row("o6-dcn-s01", "done", 30.0, "r2"),
        task_row("o5-shard-s09", "done", 600.0) | {"attempt": "2"},  # another attempt: not counted
    ]
    signals, alert = cost_signals(rows, ("2020-09-16", 1), cost_plan())
    tick = next(signal for signal in signals if signal.name == "tick_usd_so_far")
    # 1 CPU minute (0.5 + 0.5) at 60 USD/h = 1.0; 0.5 GPU minute at 120 USD/h = 1.0; two runs' fees.
    assert tick.value == pytest.approx(2.06)
    # 2.06 USD is above the worst 2.0 USD, so the alert tick_cost (not only the flag).
    assert alert


def test_a_unit_maps_to_its_task_and_the_plan_is_the_configs() -> None:
    assert task_of("o5-shard-s03", ["o5-shard", "o6-dcn"]) == "o5-shard"
    assert task_of("o7-decide", ["o7-decide"]) == "o7-decide"
    settings = load_tick_settings(PROJECT.tick_config_file)
    plan = plan_of(settings.raw, "smoke", "T4", {"cpu": 1.0, "gpu": 2.0}, settings.tasks)
    # The smoke's T4 tick: 42 CPU and 18 GPU minutes of results/v2_s6_m2/job_plan.csv, and the
    # minute of o4-ready (v2-s6-m3).
    assert plan.usd == (0.8426, 1.2489) and plan.minutes["o5-shard"] == 4.0
    assert plan.worst_factor == 1.5 and plan.fee == 0.03
    assert plan.machines["o4-dcn"] == "gpu" and plan.machines["o5-shard"] == "cpu"
    assert plan.limits["guard"] == float(settings.tasks["guard"].timeout_minutes)


@pytest.mark.parametrize(("listed", "week"), [("all", "T4"), ("all", "K"), ("smoke", "T4"),
                                              ("smoke", "K")])  # fmt: skip
def test_the_plans_dollars_are_its_minutes_at_the_machines_prices(listed: str, week: str) -> None:
    """The plan's usd: CPU and GPU minutes / 60 x their machine's price, plus the run's fee."""
    settings = load_tick_settings(PROJECT.tick_config_file)
    cloud = load_v2_cloud_config(PROJECT.v2_cloud_config_file)
    machine, t4 = cloud.prices["n1-standard-8"], cloud.accelerators["NVIDIA_TESLA_T4"]
    price = {
        "cpu": cloud.prices["c4-highcpu-16"].usd_per_hour or 0.0,
        "gpu": (machine.usd_per_hour or 0.0) + (t4.usd_per_hour or 0.0),
    }
    lists = settings.raw["modes"]["full-customer"]["customer_lists"]
    shards = lists[listed]["shards"]["count"]
    closing = ("c2-evaluate", "c3-samples", "c4-chain-r6", "c4-chain-r12")
    usd = 0.0
    for task, minutes in settings.raw["plan"]["lists"][listed]["minutes"].items():
        # T4 is the first tick: it closes nothing, so its closing tasks count 1 minute each.
        planned = 1.0 if week == "T4" and task in closing else minutes
        runs = shards if task in ("o5-shard", "o6-dcn") else 1
        usd += runs * planned / 60 * price[settings.tasks[task].machine]
    plan = plan_of(settings.raw, listed, week, price, settings.tasks)
    fee = settings.raw["pipeline_run_fee_usd"]
    assert plan.usd == pytest.approx((usd + fee, 1.5 * usd + fee), abs=1e-4)


def test_a_killed_try_costs_its_seconds_or_its_whole_time_limit() -> None:
    # A killed try wrote no seconds. It can have run until its time limit: 30 minutes of the GPU
    # at 120 USD/h = 60 USD, and one run's fee. It is no minutes signal: it did not finish.
    row = task_row("o6-dcn-s01", "killed", 0.0) | {"seconds": ""}
    signals, alert = cost_signals([row], ("2020-09-16", 1), cost_plan())
    assert [signal.name for signal in signals] == ["tick_usd_so_far"]
    assert signals[0].value == pytest.approx(60.03) and alert
    # One that was asked to stop recorded its seconds: 30 s of the GPU = 1 USD.
    signals, alert = cost_signals([row | {"seconds": "30.0"}], ("2020-09-16", 1), cost_plan())
    assert signals[0].value == pytest.approx(1.03) and not alert


def test_the_channels_recall_and_the_hit_value_are_recorded_and_raise_nothing(
    tmp_path: Path,
) -> None:
    values = [
        {
            "week": "T4",
            "kind": "channel",
            "name": "r1_popularity",
            "slice": "all",
            "count": "4.0",
            "total": "1.0",
            "value": "0.25",
        },
        {
            "week": "T4",
            "kind": "hit_value",
            "name": "blend",
            "slice": "all",
            "count": "4.0",
            "total": "3.5",
            "value": "3.5",
        },
    ]
    release = ("blend", True)
    signals = labelled_signals(values, tmp_path / "no_history.csv", ("T1", "T2", "T3"), release)
    by_name = {signal.name: signal for signal in signals}
    assert by_name["channel:r1_popularity"].value == 0.25
    assert by_name["hit_value:blend"].value == 3.5
    assert (
        by_name["channel:r1_popularity"].history == ()
        and by_name["hit_value:blend"].raised == NOTHING
    )


def test_the_hit_value_sums_what_buyers_paid_for_the_served_articles(tmp_path: Path) -> None:
    import polars as pl  # noqa: PLC0415

    from hmrec.r6_search.records import commit_folder  # noqa: PLC0415
    from hmrec.tick_v2.close import hit_value_row  # noqa: PLC0415

    closed = state_paths(tmp_path, "s6m2-smoke-20200923-a1")
    staged = tmp_path / "staged"
    staged.mkdir()
    pl.DataFrame(
        {"query_id": [10, 10, 11], "article_idx": [1, 2, 3], "rank": [1, 2, 1]}
    ).write_parquet(staged / "part-00000.parquet")
    commit_folder(staged, closed.final_test_dir("top12-blend", "T4"), {"week": "T4"})
    queries = pl.DataFrame({"query_id": [10, 11], "customer_idx": [7, 8]})
    paid = pl.DataFrame(
        {"customer_idx": [7, 7, 8], "article_idx": [2, 9, 3], "purchase_value": [0.25, 5.0, 0.5]}
    )
    row = hit_value_row("T4", closed, cast(Any, SimpleNamespace(queries=queries)), ("blend", paid))
    # Customer 7 bought article 2 (served, 0.25) and 9 (not served); customer 8 bought 3 (0.5).
    assert row["kind"] == "hit_value" and float(row["value"]) == 0.75 and float(row["count"]) == 2.0


# One query a shard (customer 1 in S01, customer 2 in S02): the articles of its two Top-2.
ARM_LISTS = {"S01": (1, {"blend": (0, 1), "lightgbm": (0, 1)}),
             "S02": (2, {"blend": (2, 3), "lightgbm": (2, 4)})}  # fmt: skip


def write_shard_outputs(view: TickView, shard: str, dcn_folders: tuple[str, ...]) -> None:
    """A shard's LightGBM scores, and those of o6-dcn's folders it got to commit."""
    sums = {"lgb_scores": {"S01": 1.0, "S02": 5.0}, "dcn_scores": {"S01": 2.0, "S02": 6.0}}
    customer, lists = ARM_LISTS[shard]
    for name in ("lgb_scores", *dcn_folders):
        if name in sums:
            record = {"score_sum": sums[name][shard], "score_rows": 2}
            commit(view.paths.final_test_dir(name, shard), {"part-00000.parquet": b"s"}, record)
        else:
            part = top_frame({customer: lists[name.removeprefix("top12-")]}, 1000)
            commit(view.paths.final_test_dir(name, shard), {"part-00000.parquet": part}, {})


@pytest.mark.parametrize(
    ("second_shard", "expected"),
    [
        # Every output: the arms share 2 articles in S01 and 1 in S02.
        (("dcn_scores", "top12-blend", "top12-lightgbm"), {"dcnv2_score_mean": 2.0,
                                                          "arms_agreement": 1.5}),
        # o6-dcn of S02 stopped after its scores, after its first Top-2, or never began.
        (("dcn_scores",), {"dcnv2_score_mean": 2.0}),
        (("dcn_scores", "top12-blend"), {"dcnv2_score_mean": 2.0}),
        ((), {}),
    ],
)  # fmt: skip
def test_a_degraded_weeks_signals_need_every_shards_inputs(
    tmp_path: Path, second_shard: tuple[str, ...], expected: dict[str, float]
) -> None:
    view = view_of(tmp_path)
    write_shard_outputs(view, "S01", ("dcn_scores", "top12-blend", "top12-lightgbm"))
    write_shard_outputs(view, "S02", second_shard)
    served = top_frame({1: (0, 1), 2: (2, 4)}, 1000)  # the LightGBM order, which both shards have
    signals = same_week_signals(view, ("S01", "S02"), served)
    # 2 queries, the articles 0, 1, 2 and 4; LightGBM's scores sum to 6 over 4 rows.
    always = {"queries": 2.0, "served_distinct_articles": 4.0, "lightgbm_score_mean": 1.5}
    assert {signal.name: signal.value for signal in signals} == always | expected
