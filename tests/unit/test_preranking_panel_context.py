"""hmrec.preranking.panel_context and panel_settings: m2's status from folders of tables.

The folders are the lock test's (test_preranking_prerank_lock.committed): the source run's
tables in "m1", the scoring's and the retraining's in "m2". The status read from them is the
plan's over the same rows; a run whose tables differ between two folders is refused.
"""

import shutil
from dataclasses import replace
from pathlib import Path

import pytest
from preranking_panel_fake import FINAL, PANEL, RULE, SEARCH
from test_preranking_prerank_lock import RETRAIN, committed

from hmrec.preranking.panel_context import finished_in, m2_sums, status_from
from hmrec.preranking.panel_plan import LockedModel
from hmrec.preranking.panel_settings import load_panel_settings
from hmrec.preranking.search_records import SUMS, table_file


def test_the_status_from_the_folders_is_the_plans(tmp_path: Path) -> None:
    tables, expected, _ = committed(tmp_path)
    status = status_from((PANEL, SEARCH, RULE), [tables.m2, tables.m1], 0.8, None)
    assert status.model == expected.model == LockedModel(RETRAIN, 50, 800)
    assert status.depth == 800 and status.notes == expected.notes
    _, done = finished_in([tables.m2, tables.m1], list(SEARCH.targets))
    assert sorted(m2_sums([tables.m2, tables.m1], PANEL, done)) == sorted([FINAL, RETRAIN])


def test_a_run_that_differs_between_folders_is_refused(tmp_path: Path) -> None:
    tables, _, _ = committed(tmp_path)
    for kind in ("search_runs", SUMS):
        shutil.copyfile(table_file(tables.m2, kind, FINAL), table_file(tables.m1, kind, FINAL))
    text = table_file(tables.m1, SUMS, FINAL).read_text().replace("30.0", "31.0")
    table_file(tables.m1, SUMS, FINAL).write_text(text)
    with pytest.raises(ValueError, match="differs between the folders"):
        finished_in([tables.m2, tables.m1], list(SEARCH.targets))


def test_the_settings_must_be_on_the_searchs_state_and_machine(tmp_path: Path) -> None:
    path = tmp_path / "panels.yaml"
    path.write_text(Path("configs/v2/prerank_panels.yaml").read_text())
    with pytest.raises(ValueError, match="state"):
        load_panel_settings(path, replace(SEARCH, state="states/other"))
    with pytest.raises(ValueError, match="not an added run"):
        load_panel_settings(path, replace(SEARCH, added=()))
