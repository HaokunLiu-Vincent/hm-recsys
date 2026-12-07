"""The pre-ranker's V models (hmrec.ranking.prerank_lgb; LightGBM side).

The check of m0 trains F4's model again and requires its model file's sha256 to equal the
lock's. That holds only if a training with the same rows, parameters, seed and threads writes
the same model file: here two trainings on the small search state of v2-s3-m1's tests
(preranking_search_fake) give the same model text, byte for byte. The report's row of the
slices is checked by hand.
"""

from pathlib import Path

import pytest
from preranking_search_fake import NAMES, fake_search_run
from ranking_fake import fake_ranking_run

from hmrec.preranking.lgb_search import build_dataset, lgb_params, train_booster
from hmrec.preranking.panel_plan import Slices
from hmrec.preranking.search_inputs import longest_query, read_index
from hmrec.preranking.search_plan import LgbConfig
from hmrec.preranking.search_records import SEARCH_SUM_COLUMNS
from hmrec.ranking.prerank_lgb import report_row, report_rows

CONFIG = LgbConfig("lambdarank", 0.1, 10, 10, 7, 5, 40, ("base",), 1500)


def test_two_trainings_write_the_same_model(tmp_path: Path) -> None:
    run, _ = fake_search_run(tmp_path)
    folders = {week: run.prerank.paths.prerank_output_dir(week, "samples")
               for week in ("D1", "D2", "D3", "D4")}  # fmt: skip
    texts = []
    for _ in range(2):
        index = read_index(folders, CONFIG.negatives, CONFIG.depth)
        params = lgb_params(run, CONFIG, longest_query(index))
        booster, _ = train_booster(params, build_dataset(run, index, NAMES, params), 10)
        texts.append(booster.model_to_string())
    assert texts[0] == texts[1]


def test_the_report_row_by_hand() -> None:
    slices = Slices(recall=0.3, union=0.45, new=0.2, new_union=0.3, no_history=0.1,
                    no_history_union=0.2)  # fmt: skip
    row = report_row("V1", "m0-panels", slices, 0.8)
    assert float(row["retention"]) == pytest.approx(0.3 / 0.45)
    assert float(row["new_ratio"]) == pytest.approx((0.2 / 0.3) / (0.3 / 0.45))
    assert float(row["no_history_ratio"]) == pytest.approx(0.5 / (0.3 / 0.45))
    assert row["gates"] == "no-history 0.7500"


def sums_row(week: str, recall_sum: float) -> dict[str, str]:
    """One sums row at (50, 800, 300) of 100 queries, 50 new labels, 20 no-history queries."""
    values = {"queries": "100", "labels": "150", "new_labels": "50", "nohist_queries": "20",
              "recall_sum": repr(recall_sum), "union_recall_sum": "45.0", "new_hits": "15",
              "new_union_hits": "25", "nohist_recall_sum": "4.0",
              "nohist_union_sum": "8.0"}  # fmt: skip
    return (
        {column: "" for column in SEARCH_SUM_COLUMNS}
        | values
        | {"run": "r", "point": "50", "week": week, "order": "lightgbm", "depth": "800", "k": "300"}
    )


def test_the_report_takes_each_weeks_rows_and_pools_them(tmp_path: Path) -> None:
    run = fake_ranking_run(tmp_path)
    v_rows = [sums_row(week, 30.0 + i) for i, week in enumerate(("V1", "V2", "V3", "V4"))]
    f_rows = [sums_row(week, 32.0) for week in ("F1", "F2", "F3", "F4")]
    rows = report_rows(run, v_rows, f_rows)
    assert [row["weeks"] for row in rows] == ["V1", "V2", "V3", "V4", "V1+V2+V3+V4",
                                               "F1", "F2", "F3", "F4", "F1+F2+F3+F4"]  # fmt: skip
    assert float(rows[1]["recall"]) == pytest.approx(0.31)
    assert float(rows[4]["recall"]) == pytest.approx((30 + 31 + 32 + 33) / 400)
