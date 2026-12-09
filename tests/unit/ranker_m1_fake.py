"""m1's S2-f1 in m1's fake state: small models of V1-V4 and m1's tables of the run (not a test).

Each target's model is a LightGBM model of four trees on the 69 columns of F0+F1, trained on
random rows; m1's sums at the reading points 2 and 4 come from m1's staged scoring and measure of
the fake's panels with the fake's labels. Used by the LightGBM-side tests of lgb600 (v2-s4-m2) and
of lock-lgb (v2-s4-m3). LightGBM side: this module never imports torch.
"""

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from hmrec.preranking.answers import WeekAnswers
from hmrec.r6_search.records import commit_folder
from hmrec.ranking.dcn_context import DcnRun
from hmrec.ranking.dcn_records import table_file
from hmrec.ranking.lgb_search import MODEL_FILE, staged
from hmrec.ranking.records import write_once
from hmrec.ranking.search_inputs import Features, read_target_part, target_parts
from hmrec.ranking.search_measure import (
    Sums,
    add_sums,
    order_by_score,
    part_labels,
    point_sums,
    week_labels,
)
from hmrec.ranking.search_records import PART_COLUMNS as M1_PART_COLUMNS
from hmrec.ranking.search_records import SUM_COLUMNS, TIMING_COLUMNS, sum_rows
from hmrec.ranking.search_settings import RunConfig

TARGETS = ("V1", "V2", "V3", "V4")
CONFIG = RunConfig(learning_rate=0.05, max_trees=4, read_every=2, num_leaves=4,
                   min_data_in_leaf=5, negatives=40, groups=("f0", "f1"), zscore=False,
                   seed=42)  # fmt: skip


def fake_m1(run: DcnRun, answers: dict[str, WeekAnswers], tmp_path: Path) -> None:
    """S2-f1's models of V1-V4 in m1's state, and m1's tables of the run (sums at 2 and 4)."""
    features = Features(run.m0.columns.of_groups(CONFIG.groups), (), "")
    rng = np.random.default_rng(3)
    rows = []
    for target in TARGETS:
        values = rng.normal(size=(200, len(features.names)))
        data = lgb.Dataset(values, label=rng.integers(0, 2, 200), params={"verbose": -1})
        booster = lgb.train({"objective": "binary", "num_leaves": 4, "min_data_in_leaf": 5,
                             "verbose": -1, "num_threads": 1}, data, num_boost_round=4)  # fmt: skip
        staged_folder = tmp_path / "m1" / target
        staged_folder.mkdir(parents=True)
        booster.save_model(str(staged_folder / MODEL_FILE))
        commit_folder(staged_folder, run.m1_paths.ranking_search_dir("S2-f1", target), {})
        labels = week_labels(answers[target], target, run.slices)
        sums: Sums = {}
        for path in target_parts(run.m0, target):
            keys, part = read_target_part(path, features)
            for point, scores, _ in staged(booster, part, CONFIG, 1):
                add_sums(sums, point, order_by_score(keys, scores, 12), part_labels(labels, keys),
                         12)  # fmt: skip
        rows += sum_rows("S2-f1", target, point_sums(sums))
    write_once(table_file(run.m1_results, "search_sums", "S2-f1"), SUM_COLUMNS, rows)
    write_once(table_file(run.m1_results, "search_timing", "S2-f1"), TIMING_COLUMNS, [])
    part = dict.fromkeys(M1_PART_COLUMNS, "x") | {
        "part": "S2-f1",
        "configs": json.dumps({"S2-f1": CONFIG.plain()}),
    }
    write_once(table_file(run.m1_results, "search_parts", "S2-f1"), M1_PART_COLUMNS, [part])
