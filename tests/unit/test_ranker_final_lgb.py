"""Tests for v2-s4-m3's LightGBM parts (hmrec.ranking.final_lgb; LightGBM side, no torch).

On the fake states: m1's state gets S2-f1's small models and tables (ranker_m1_fake); m3's run
(ranking_final_fake) trains the diagnostic run F0+F1+F2 through m1's code into m3's state, and
lock-lgb scores S2-f1 again at the lock's trees, its sums equal to m1's record exactly. The labels
are the fake's and v1's locked Ranker is read with a stand-in runtime (both monkeypatched), and
the walk's status is given here. Nothing reads a real label.
"""

from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from ranker_m1_fake import CONFIG, fake_m1
from ranking_dcn_fake import fake_dcn_run
from ranking_final_fake import fake_final_run

from hmrec.csv_records import read_rows
from hmrec.paths import get_paths
from hmrec.r6_search.records import output_record
from hmrec.ranker.runtime import LightGBMRuntime
from hmrec.ranker.v2_entry import locked_for_v2
from hmrec.ranking import final_lgb, lgb_rescore, lgb_search
from hmrec.ranking.final_plan import FinalStatus
from hmrec.ranking.search_records import SUM_COLUMNS, table_file
from hmrec.v2_runtime import V2Runtime

PROJECT = get_paths()
TARGETS = ("V1", "V2", "V3", "V4")


def stand_in_entry():
    """v1's locked Ranker with a stand-in runtime of 2 threads (m1's tests' entry)."""
    runtime = cast(V2Runtime, SimpleNamespace(num_threads=2))
    return locked_for_v2(PROJECT, LightGBMRuntime("4.7.0", "test", "test"), runtime)


def test_a_diagnostic_run_and_lock_lgb(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dcn, answers = fake_dcn_run(tmp_path)
    fake_m1(dcn, answers, tmp_path)
    run = fake_final_run(dcn)
    for module in (lgb_search, lgb_rescore):
        monkeypatch.setattr(module, "target_answers", lambda job, part, target: answers[target])
    monkeypatch.setattr(lgb_search, "locked_entry", lambda job: stand_in_entry())
    # A diagnostic run: S2-f1's recorded configuration with F2 added, through m1's code.
    monkeypatch.setattr(final_lgb, "final_status",
                        lambda job: FinalStatus((), ("diag-f012",), False))  # fmt: skip
    specs = final_lgb.run_specs(run, ("diag-f012",))
    assert specs[0].config.groups == ("f0", "f1", "f2") and specs[0].config.max_trees == 4
    assert specs[0].config.learning_rate == CONFIG.learning_rate
    final_lgb.run_lightgbm_part(run, "diag-f012")
    rows = read_rows(table_file(run.results, "search_sums", "diag-f012"), SUM_COLUMNS)
    assert {row["point"] for row in rows} == {"2", "4"}
    assert {row["target"] for row in rows} == set(TARGETS)
    assert output_record(run.paths.ranking_search_dir("diag-f012", "V3"))["config"]["groups"] == [
        "f0", "f1", "f2"]  # fmt: skip
    # lock-lgb: S2-f1 at the lock's 4 trees, equal to m1's record exactly.
    columns = list(run.m0.columns.of_groups(("f0", "f1")))
    lock = {"lightgbm": {"trees": 4, "columns": columns, "models": {}}}
    for target in TARGETS:
        record = output_record(run.m1_paths.ranking_search_dir("S2-f1", target))
        lock["lightgbm"]["models"][target] = {
            "key": f"key/{target}",
            "sha256": record["files"]["model.txt"],
        }
        final_lgb.lock_lgb_target(run, target, lock)
        mine = output_record(run.paths.ranking_final_dir("lock-lgb", target))
        assert [row["check"] for row in mine["checks"]] == ["m1_record", "prerank", "model"]
    wrong = {"lightgbm": {**lock["lightgbm"], "models": {
        "V1": {"key": "key/V1", "sha256": "0" * 64}}}}  # fmt: skip
    with pytest.raises(ValueError, match="not the lock's"):
        final_lgb.lock_lgb_target(run, "V1", wrong)
