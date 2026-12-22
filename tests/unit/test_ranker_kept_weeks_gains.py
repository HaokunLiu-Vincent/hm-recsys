"""The kept models' gain shares (v2-s6-m3, part D.4; hmrec.kept_weeks.history_lgb).

(LightGBM side: this file's prefix, tests/suite_sides.py.)
"""

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pytest
from kept_weeks_example import history_run
from tick_v2_example import commit

from hmrec.csv_records import read_rows
from hmrec.kept_weeks import history_lgb
from hmrec.kept_weeks.history_context import VALUE_TABLE_COLUMNS, HistoryRun

COLUMNS = ["tt_dot", "seq_dot", "wals_dot", "icf_pair_score"]


def write_model(run: HistoryRun, model: str, week: str, column: int) -> None:
    """A committed model of 4 trees whose label is one column's sign: every split is on it."""
    values = np.random.default_rng(3).normal(size=(200, 4)).astype(np.float32)
    data = lgb.Dataset(values, label=(values[:, column] > 0).astype(np.float64),
                       feature_name=COLUMNS)  # fmt: skip
    settings = {"objective": "regression", "num_leaves": 2, "min_data_in_leaf": 5, "seed": 1,
                "num_threads": 1, "verbosity": -1}  # fmt: skip
    text = lgb.train(settings, data, num_boost_round=4).model_to_string()
    folder = run.folder(run.settings.model_folder(model, week))
    folder.parent.mkdir(parents=True, exist_ok=True)
    commit(folder, {"model.txt": text.encode()}, {})


def test_the_locks_say_how_many_trees_are_served(tmp_path: Path) -> None:
    assert history_lgb.served_trees(history_run(tmp_path)) == {"prerank": 50, "lightgbm": 600}


def test_the_shares_of_both_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = history_run(tmp_path)
    monkeypatch.setattr(history_lgb, "served_trees", lambda run: {"prerank": 1, "lightgbm": 3})
    write_model(run, "prerank", "F2", 0)
    write_model(run, "lightgbm", "F2", 1)
    history_lgb.run_gains(run)
    rows = read_rows(run.table_file("gains"), VALUE_TABLE_COLUMNS)
    values = {row["name"]: float(row["value"]) for row in rows}
    assert len(values) == 8 and {row["week"] for row in rows} == {"F2"}
    assert values["gain:prerank:tt_dot"] == 1.0 and values["gain:prerank:seq_dot"] == 0.0
    assert values["gain:lightgbm:seq_dot"] == 1.0 and values["gain:lightgbm:tt_dot"] == 0.0
