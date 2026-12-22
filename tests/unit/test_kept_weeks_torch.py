"""The torch side of hmrec.kept_weeks: R6's losses from the checkpoints' metadata (v2-s6-m3)."""

from pathlib import Path
from typing import cast

import pytest
import torch
from kept_weeks_example import history_run

from hmrec.csv_records import read_rows
from hmrec.kept_weeks.history_context import VALUE_TABLE_COLUMNS, HistoryRun
from hmrec.kept_weeks.history_torch import checkpoint_metadata, run_losses
from hmrec.r6_search.records import commit_folder
from hmrec.recall.twotower.model import TwoTowerModel
from hmrec.recall.twotower.train import save_checkpoint


def commit_checkpoint(run: HistoryRun, week: str, loss: float) -> Path:
    """The committed folder of an update on `week`, its checkpoint written by R6's own writer."""
    folder = run.folder(run.settings.r6_checkpoints()[week])
    staged = folder.with_name(f"staged-{week}")
    staged.mkdir(parents=True)
    model = cast(TwoTowerModel, torch.nn.Linear(2, 1))
    save_checkpoint(model, staged / f"{week}.pt", {"fine_tune": {"mean_train_loss": loss}})
    commit_folder(staged, folder, {"week": week})
    return folder


def test_a_loss_belongs_to_the_week_its_update_predicts(tmp_path: Path) -> None:
    run = history_run(tmp_path)
    commit_checkpoint(run, "F1", 5.25)
    commit_checkpoint(run, "F2", 5.5)
    run_losses(run)
    rows = read_rows(run.table_file("losses"), VALUE_TABLE_COLUMNS)
    assert [tuple(row.values()) for row in rows] == [
        ("F2", "F1", "update_loss:r6", "5.25"), ("F3", "F2", "update_loss:r6", "5.5")]  # fmt: skip


def test_a_checkpoint_that_is_not_the_recorded_one_is_refused(tmp_path: Path) -> None:
    run = history_run(tmp_path)
    folder = commit_checkpoint(run, "F1", 5.25)
    assert checkpoint_metadata(folder)["fine_tune"]["mean_train_loss"] == 5.25
    (folder / "F1.pt").write_bytes(b"other bytes")
    with pytest.raises(ValueError, match="differ from their record"):
        checkpoint_metadata(folder)
