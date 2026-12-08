"""What a job of v2-s4-m1's search holds, and where the search stands (docs/proposal.md §5.11).

A job runs on m1's state (configs/v2/ranking_search.yaml: state, states/s4m1-lgb) and reads, never
writes, m0's state (ranking_state, states/s4m0-ranking) through m0's context (RankingRun on its
own state). The labels of a target are read through hmrec.ranking.answers with a view of m0's
context whose state root is m1's, so every read is recorded first in m1's state
(results/label_access_{part}.csv), never in m0's.

This module imports neither torch nor lightgbm.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from hmrec.cloud_costs import V2CloudConfig, load_v2_cloud_config
from hmrec.config import SelectionRule, load_selection_rule
from hmrec.eval.label_access import RANK_SEARCH_LABELS_PURPOSE
from hmrec.frozen_candidates.job import committed_stamp
from hmrec.gpu_compute.settings import load_gpu_compute_settings
from hmrec.paths import ProjectPaths, RecallDiagnosisPaths
from hmrec.preranking.answers import WeekAnswers
from hmrec.preranking.context import other_paths
from hmrec.ranking.answers import week_answers
from hmrec.ranking.context import RankingRun
from hmrec.ranking.job import ranking_run
from hmrec.ranking.search_plan import SearchStatus, resolve
from hmrec.ranking.search_records import load_book
from hmrec.ranking.search_settings import SearchSettings, load_search_settings
from hmrec.recall_diagnosis.context import V2Process, load_v2_process, new_run_id, use_local_inputs
from hmrec.run_records import RunStamp

RESULTS = "results"


@dataclass(frozen=True)
class SearchRun:
    """One job of the search.

    Attributes:
        paths: The inputs (the local copy) and m1's state root: everything the job writes.
        m0: m0's context on its own state (read only): its settings, the wide table's columns.
        settings: configs/v2/ranking_search.yaml.
        rule: configs/selection_rule.yaml.
        prices: configs/v2/cloud.yaml (the computed cost of a target).
    """

    paths: RecallDiagnosisPaths
    m0: RankingRun
    settings: SearchSettings
    rule: SelectionRule
    prices: V2CloudConfig

    @property
    def results(self) -> Path:
        """{m1's state}/results/: every table of the search."""
        return self.paths.state_root / RESULTS

    @property
    def m0_results(self) -> Path:
        """{m0's state}/results/ (read only)."""
        return self.m0.paths.state_root / RESULTS

    @property
    def answers_view(self) -> RankingRun:
        """m0's context with m1's state root: a label read is recorded in m1's state."""
        return replace(self.m0, paths=self.paths)


def search_run(
    process: V2Process, paths: RecallDiagnosisPaths, stamp: RunStamp, ids: tuple[str, str]
) -> SearchRun:
    """The context of a job on `paths` (ids: the run id, the script).

    Raises:
        ValueError: If the state is not m1's state, or the label purpose of the settings is not
            the one of hmrec.eval.label_access.
    """
    settings = load_search_settings(paths.ranking_search_file)
    if paths.state_root != paths.other_state_root(settings.state):
        raise ValueError(f"v2-s4-m1 runs on {settings.state}, not on {paths.state_root}")
    if settings.label_purpose != RANK_SEARCH_LABELS_PURPOSE:
        raise ValueError("the label purpose of configs/v2/ranking_search.yaml is not "
                         "hmrec.eval.label_access.RANK_SEARCH_LABELS_PURPOSE")  # fmt: skip
    m0 = ranking_run(process, other_paths(paths, settings.ranking_state), stamp, ids)
    return SearchRun(paths, m0, settings, load_selection_rule(paths.selection_rule_file),
                     load_v2_cloud_config(paths.v2_cloud_config_file))  # fmt: skip


def start_search_job(
    project: ProjectPaths, environment: Mapping[str, str], part: str, script: str
) -> SearchRun:
    """Check the process, copy the inputs to the local disk, and build the job's context.

    Raises:
        RuntimeError: On uncommitted code.
        ValueError: If this is not a v2 process on m1's state.
    """
    process = load_v2_process(project, environment)
    stamp = committed_stamp(project)
    folder = load_gpu_compute_settings(project.gpu_compute_config_file).local_inputs_folder
    local, _ = use_local_inputs(process.paths, folder)
    return search_run(process, local, stamp, (new_run_id(part), script))


def status_of(settings: SearchSettings, rule: SelectionRule, results: Path) -> SearchStatus:
    """Where the search stands, from a results folder (a job's state or a download)."""
    return resolve(settings, rule, load_book(results))


def search_status(run: SearchRun) -> SearchStatus:
    """Where the search stands, from m1's state's tables."""
    return status_of(run.settings, run.rule, run.results)


def target_answers(run: SearchRun, part: str, target: str) -> WeekAnswers:
    """The target's labels and slices; the read recorded first in label_access_{part}.csv."""
    return week_answers(run.answers_view, target, (part, run.settings.label_purpose))
