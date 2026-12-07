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

from hmrec.preranking.lgb_search import build_dataset, lgb_params, train_booster
from hmrec.preranking.panel_plan import Slices
from hmrec.preranking.search_inputs import longest_query, read_index
from hmrec.preranking.search_plan import LgbConfig
from hmrec.ranking.prerank_lgb import report_row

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
