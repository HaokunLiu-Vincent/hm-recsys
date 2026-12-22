"""What a step of the score sources' history holds (v2-s6-m3, part D; docs/mlops_v2.md §12.4).

The job runs on a state of its own (configs/v2/score_sources.yaml, history.state) and writes only
there: its tables, its label reads and its job record. It reads the kept folders of stages 2 to 5
where the config names them and writes none.

Labels are read through stage 4's context (hmrec.ranking.answers needs its slices and the frozen
candidates' query lists), with this job's state as the place where each read is recorded.

This module imports neither polars, torch nor lightgbm.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from hmrec.csv_records import append_rows
from hmrec.frozen_candidates.job import committed_stamp
from hmrec.gpu_compute.settings import load_gpu_compute_settings
from hmrec.kept_weeks.history_settings import (
    HistorySettings,
    bucket_folder,
    load_history_settings,
)
from hmrec.kept_weeks.records import results_dir
from hmrec.paths import ProjectPaths, RecallDiagnosisPaths
from hmrec.preranking.context import other_paths
from hmrec.ranking.context import RankingRun
from hmrec.ranking.job import ranking_run
from hmrec.recall_diagnosis.context import V2Process, load_v2_process, new_run_id, use_local_inputs
from hmrec.run_records import RunStamp
from hmrec.tick_v2.score_sources import Definitions, read_definitions

ITEM = "history"
RANKING_STATE = "states/s4m0-ranking"
PIPELINE_FIRST_WEEK = "T4"
CPU = "cpu"
# One value of one signal: the week judged, the week it is compared with, the signal's name as a
# tick writes it ("item_cosine:r12"), the value.
VALUE_TABLE_COLUMNS = ("week", "week_before", "name", "value")


@dataclass(frozen=True)
class HistoryRun:
    """The history job, or one of its step processes.

    Attributes:
        own: Stage 4's context whose state is the history's own (everything it writes).
        definitions: configs/v2/score_sources.yaml.
        settings: Its history section, checked.
    """

    own: RankingRun
    definitions: Definitions
    settings: HistorySettings

    def folder(self, key: str) -> Path:
        """A kept folder from its key below the bucket (read only)."""
        return bucket_folder(self.own.paths.state_root, key)

    def vectors(self, week: str) -> dict[str, Path]:
        """Source -> its kept folder of a week."""
        return {source: self.folder(self.settings.vectors_folder(source, week))
                for source in self.definitions.columns}  # fmt: skip

    def table_file(self, name: str) -> Path:
        """{the history's state}/results/history_{name}.csv."""
        return results_dir(self.own) / f"{ITEM}_{name}.csv"

    def write_values(self, name: str, rows: list[dict[str, str]]) -> None:
        """Write one table of signal values, in one write, once.

        Raises:
            FileExistsError: If the table exists (a step that wrote it has its row and is skipped).
        """
        write_once(self.table_file(name), VALUE_TABLE_COLUMNS, rows)


def write_once(path: Path, columns: tuple[str, ...], rows: list[dict[str, str]]) -> None:
    """Write a whole table in one write; an existing table is never appended to or replaced.

    Raises:
        FileExistsError: If the table exists.
    """
    if path.exists():
        raise FileExistsError(f"{path.name} exists: a table of the history is written once")
    append_rows(path, columns, rows)


def value_rows(week: str, before: str, values: Mapping[str, float]) -> list[dict[str, str]]:
    """The values of one week as rows of VALUE_TABLE_COLUMNS."""
    return [{"week": week, "week_before": before, "name": name, "value": repr(float(value))}
            for name, value in values.items()]  # fmt: skip


def history_run(
    process: V2Process, paths: RecallDiagnosisPaths, stamp: RunStamp, ids: tuple[str, str]
) -> HistoryRun:
    """The context of the job or a step on `paths` (ids: the run id, the script).

    Raises:
        ValueError: If the state is not the history's, or the runtime has a GPU.
    """
    definitions = read_definitions(paths)
    stage4 = ranking_run(process, other_paths(paths, RANKING_STATE), stamp, ids)
    settings = load_history_settings(definitions, stage4.manifest, PIPELINE_FIRST_WEEK)
    if paths.state_root != paths.other_state_root(settings.state):
        raise ValueError(f"the history runs on {settings.state}, not on {paths.state_root}")
    if process.runtime.device != CPU:
        raise ValueError(f"the history runs on the CPU, not on {process.runtime.device}")
    return HistoryRun(replace(stage4, paths=paths), definitions, settings)


def start_history_job(
    project: ProjectPaths, environment: Mapping[str, str], script: str
) -> HistoryRun:
    """Check the process, copy the inputs to the local disk, and build the job's context.

    Raises:
        RuntimeError: On uncommitted code.
        ValueError: If this is not a v2 process on the history's state.
    """
    process = load_v2_process(project, environment)
    stamp = committed_stamp(project)
    folder = load_gpu_compute_settings(project.gpu_compute_config_file).local_inputs_folder
    local, _ = use_local_inputs(process.paths, folder)
    return history_run(process, local, stamp, (new_run_id(ITEM), script))


def history_step_run(
    project: ProjectPaths, environment: Mapping[str, str], run_id: str, script: str
) -> HistoryRun:
    """The context of one step process (its inputs root is the job's local copy)."""
    process = load_v2_process(project, environment)
    return history_run(process, process.paths, committed_stamp(project), (run_id, script))
