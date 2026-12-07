"""Where v2-s3-m2 stands, in a job or on the laptop (docs/proposal.md §5.9).

A job of m2 is a job of the search's context (hmrec.preranking.search_context.SearchRun) on the
same state (m1's kept state), with its own label purpose: its runs write under names of their
own and read m1's outputs without changing them. The plan (hmrec.preranking.panel_plan) is
resolved over the state's tables, the lock (configs/v2/prerank.lock.yaml) if it exists, and
m0's gate ratio.

This module imports neither torch nor lightgbm.
"""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

from hmrec.config import SelectionRule, load_selection_rule
from hmrec.csv_records import read_rows
from hmrec.eval.label_access import PRERANK_LOCK_LABELS_PURPOSE
from hmrec.locks import file_sha256
from hmrec.paths import ProjectPaths
from hmrec.preranking.columns import load_table_columns
from hmrec.preranking.panel_plan import LockedModel, PanelInputs, PanelStatus, resolve
from hmrec.preranking.panel_settings import PanelSettings, load_panel_settings
from hmrec.preranking.prerank_lock import LockContext, LockTables, load_prerank_lock
from hmrec.preranking.search_context import (
    STATE_RESULTS,
    SearchRun,
    load_settings,
    start_search_job,
)
from hmrec.preranking.search_plan import RunResult
from hmrec.preranking.search_records import (
    SEARCH_SUM_COLUMNS,
    SUMS,
    load_finished,
    table_file,
)
from hmrec.preranking.search_settings import SearchSettings
from hmrec.preranking.settings import load_prerank_settings

# The repository's copies of the states' tables (results/v2_s3_m1, results/v2_s3_m2) and of the
# records of m2's runs' weeks (results/v2_s3_m2/target_records/{run}/{week}.json).
M1_RESULTS, M2_RESULTS, TARGET_RECORDS = "v2_s3_m1", "v2_s3_m2", "target_records"


def load_panels(paths: ProjectPaths, search: SearchSettings) -> PanelSettings:
    """configs/v2/prerank_panels.yaml, checked against the search's settings."""
    return load_panel_settings(paths.prerank_panels_file, search)


def locked_model(paths: ProjectPaths) -> LockedModel | None:
    """What the lock names (None while it does not exist)."""
    lock = load_prerank_lock(paths.prerank_lock_file)
    return None if lock is None else lock.model


def start_panel_job(
    project: ProjectPaths, environment: Mapping[str, str], part: str, script: str
) -> tuple[SearchRun, PanelSettings]:
    """The search's job context with m2's label purpose, and m2's settings.

    Raises:
        RuntimeError: On uncommitted code.
        ValueError: If this is not a v2 process on m1's state.
    """
    run = start_search_job(project, environment, part, script)
    return replace(run, purpose=PRERANK_LOCK_LABELS_PURPOSE), load_panels(project, run.settings)


def m2_sums(
    folders: Sequence[Path], panel: PanelSettings, done: set[str]
) -> dict[str, list[dict[str, str]]]:
    """The sums rows of m2's finished scoring and retraining runs.

    Each run's table is read from the first folder that has it.
    """
    names = [name for name in sorted(done)
             if name == panel.final_run or name.startswith(panel.depth_prefix)]  # fmt: skip
    sums = {}
    for name in names:
        path = next(table_file(folder, SUMS, name) for folder in folders
                    if table_file(folder, SUMS, name).exists())  # fmt: skip
        sums[name] = read_rows(path, SEARCH_SUM_COLUMNS)
    return sums


def finished_in(
    folders: Sequence[Path], targets: Sequence[str]
) -> tuple[dict[str, RunResult], set[str]]:
    """The finished runs of every folder (a run in two folders must be the same run)."""
    results: dict[str, RunResult] = {}
    done: set[str] = set()
    for folder in folders:
        values, names = load_finished(folder, targets)
        for name, value in values.items():
            if name in results and results[name] != value:
                raise ValueError(f"{name} differs between the folders {folders}")
            results[name] = value
        done |= names
    return results, done


def status_from(
    settings: tuple[PanelSettings, SearchSettings, SelectionRule],
    folders: Sequence[Path],
    gate_ratio: float,
    lock: LockedModel | None,
) -> PanelStatus:
    """Where m2 stands, from the tables of the folders.

    The folders are a state's results, or the repository's copies of m1's and m2's tables.

    Args:
        settings: (configs/v2/prerank_panels.yaml, configs/v2/preranking_search.yaml,
            configs/selection_rule.yaml).
        folders: The results folders, read in order.
        gate_ratio: configs/v2/preranking.yaml: measures.gate_ratio.
        lock: What the lock names, or None.
    """
    panel, search, rule = settings
    results, done = finished_in(folders, list(search.targets))
    inputs = PanelInputs(panel, search, rule, results, done, m2_sums(folders, panel, done),
                         gate_ratio, lock)  # fmt: skip
    return resolve(inputs)


def panel_status(run: SearchRun, panel: PanelSettings) -> PanelStatus:
    """Where m2 stands in a job: the state's tables and the lock in the job's image."""
    folders = [run.paths.state_root / STATE_RESULTS]
    gate_ratio = run.prerank.settings.measures.gate_ratio
    return status_from((panel, run.settings, run.rule), folders, gate_ratio,
                       locked_model(run.paths))  # fmt: skip


def committed_tables(project: ProjectPaths) -> LockTables:
    """The repository's copies of m1's and m2's tables and of m2's records."""
    m2 = project.results_root / M2_RESULTS
    return LockTables(project.results_root / M1_RESULTS, m2, m2 / TARGET_RECORDS,
                      project.project_root)  # fmt: skip


def lock_context(project: ProjectPaths, decision: str, commit: str) -> LockContext:
    """What the lock is written from: m2's plan over the committed tables, and the settings.

    Args:
        project: The repository's paths.
        decision: Where the user's choice is written (docs/decisions.md, its date and title).
        commit: The commit the lock is written at.

    Raises:
        ValueError: If the plan has no model yet, or m2 stopped.
    """
    prerank = load_prerank_settings(project.preranking_config_file)
    search = load_settings(project)
    panel = load_panels(project, search)
    tables = committed_tables(project)
    folders = [tables.m2, tables.m1]
    rule = load_selection_rule(project.selection_rule_file)
    status = status_from((panel, search, rule), folders, prerank.measures.gate_ratio, None)
    if status.model is None or status.stopped:
        raise ValueError(f"no lock: the model is not known or m2 stopped ({status.stopped})")
    results, _ = finished_in(folders, list(search.targets))
    config = replace(status.choice, depth=status.model.depth)
    columns = load_table_columns(project.preranking_columns_file).of_groups(config.groups)
    columns_file = project.preranking_columns_file
    features = (
        columns,
        search.lightgbm.defaults.categorical,
        str(columns_file.relative_to(project.project_root)),
        file_sha256(columns_file),
    )
    sampling = (prerank.sampling.seed, prerank.sampling.negatives_per_positive,
                prerank.measures.cut, prerank.measures.gate_ratio)  # fmt: skip
    return LockContext(status, results, config, search.lightgbm.fixed, search.targets, features,
                       sampling, (panel.source, panel.chosen_on, decision),
                       (panel.panels_run, panel.state), commit)  # fmt: skip
