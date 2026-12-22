"""R6's training losses of the kept weeks, from its checkpoints' metadata (v2-s6-m3, part D).

R6's update writes its result into the checkpoint it saves (the last epoch's mean training loss,
metadata "fine_tune"); no table holds it from D4 on. The checkpoint's bytes are read once and
compared with the folder's record before torch parses them.

Torch side; no lightgbm.
"""

import io
from pathlib import Path
from typing import Any

import torch

from hmrec.kept_weeks.history import LOSSES
from hmrec.kept_weeks.history_context import HistoryRun, value_rows
from hmrec.tick_v2.read_once import read_checked, recorded_files
from hmrec.tick_v2.score_signals import FINE_TUNE, LOSS

METADATA = "metadata"
SUFFIX = ".pt"


def checkpoint_metadata(folder: Path) -> dict[str, Any]:
    """The metadata of the one checkpoint of a committed folder.

    Raises:
        ValueError: If the folder does not hold exactly one checkpoint, or it differs from its
            record.
    """
    files = [file for file in recorded_files(folder) if file.path.suffix == SUFFIX]
    if len(files) != 1:
        raise ValueError(f"{folder.name}: {len(files)} checkpoints, expected one")
    content = torch.load(io.BytesIO(read_checked(files[0])), map_location="cpu", weights_only=True)
    return dict(content[METADATA])


def run_losses(run: HistoryRun) -> None:
    """history_losses.csv: "update_loss:r6" of every week whose update's checkpoint is kept."""
    folders = run.settings.r6_checkpoints()
    rows = []
    for week in run.settings.weeks[1:]:
        trained = run.settings.before(week)
        if trained not in folders:
            continue  # the D weeks' updates: their losses are in the table of R6's search
        loss = checkpoint_metadata(run.folder(folders[trained]))[FINE_TUNE][LOSS]
        rows += value_rows(week, trained, {"update_loss:r6": float(loss)})
    run.write_values(LOSSES, rows)
