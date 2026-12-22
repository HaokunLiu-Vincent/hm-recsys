"""The LightGBM steps of R12's repeats: the record's models on a variant's view (part C3)."""

from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from hmrec.kept_weeks import repeats_lgb
from hmrec.kept_weeks.repeats_context import RepeatRun


def test_the_panel_and_the_scores_use_the_records_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = SimpleNamespace(prerank_model="prerank_search/m0-models/V4",
                             lightgbm_model="final_test/lgb_model/V4")  # fmt: skip
    run = cast(RepeatRun, SimpleNamespace(
        settings=SimpleNamespace(week="V4", record=record), views={"today1": "view"},
        record_folder=lambda key: tmp_path / key,
    ))  # fmt: skip
    calls: list[tuple[object, ...]] = []
    monkeypatch.setattr(repeats_lgb, "week_view", lambda view, week: (f"{view}-{week}", None))
    monkeypatch.setattr(repeats_lgb, "verified_folder", lambda folder: folder)
    monkeypatch.setattr(repeats_lgb, "commit_panel", lambda *given: calls.append(given))
    monkeypatch.setattr(repeats_lgb, "saved_model_scores", lambda *given: calls.append(given))
    repeats_lgb.run_lgb_step(run, "today1", "panel")
    repeats_lgb.run_lgb_step(run, "today1", "lgb_scores")
    assert calls == [
        ("view", "view-V4", "V4", tmp_path / record.prerank_model),
        ("view", tmp_path / record.lightgbm_model / "model.txt", "V4"),
    ]
    with pytest.raises(ValueError, match="not a LightGBM step"):
        repeats_lgb.run_lgb_step(run, "today1", "table")
