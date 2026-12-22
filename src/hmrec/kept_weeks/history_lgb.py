"""The score columns' shares of the kept models' gain (v2-s6-m3, part D.4; recorded only).

By the tick's own function (hmrec.tick_v2.gains.gain_shares), over the trees the locks serve: the
pre-ranker's (configs/v2/prerank.lock.yaml) and S2-f1's (configs/v2/final_test.yaml).

LightGBM side; no torch.
"""

from pathlib import Path

from hmrec.final_test.settings import load_final_test_settings
from hmrec.kept_weeks.history import GAINS
from hmrec.kept_weeks.history_context import HistoryRun, value_rows
from hmrec.r6_search.records import verified_folder
from hmrec.ranking.context import read_lock_document
from hmrec.tick_v2.gains import gain_shares

MODEL_FILE = "model.txt"
PRERANK, LIGHTGBM = "prerank", "lightgbm"


def served_trees(run: HistoryRun) -> dict[str, int]:
    """Model -> how many of its trees the locks serve."""
    paths = run.own.paths
    settings = load_final_test_settings(
        paths.final_test_config_file, run.own.manifest, paths.project_root
    )
    prerank = int(read_lock_document(run.own)["configuration"]["num_trees"])
    return {PRERANK: prerank, LIGHTGBM: settings.lightgbm_read_trees}


def model_file(folder: Path) -> Path:
    """The model of a committed folder, checked against its record."""
    return verified_folder(folder) / MODEL_FILE


def run_gains(run: HistoryRun) -> None:
    """history_gains.csv: "gain:<model>:<column>" of every kept week with both models."""
    columns = list(run.definitions.columns.values())
    trees = served_trees(run)
    rows = []
    for week in run.settings.gain_weeks:
        values = {}
        for model, count in trees.items():
            shares = gain_shares(
                model_file(run.folder(run.settings.model_folder(model, week))), count, columns
            )
            values.update({f"gain:{model}:{column}": share for column, share in shares.items()})
        rows += value_rows(week, run.settings.before(week), values)
    run.write_values(GAINS, rows)
