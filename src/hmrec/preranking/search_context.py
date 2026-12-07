"""What every job of v2-s3-m1's search holds, and where the search stands (docs/proposal.md §5.8).

A job runs on m1's state (configs/v2/preranking_search.yaml: state) and reads, never writes,
m0's state (prerank_state): its tables, samples and sums. The run it starts is the one the plan
names as runnable when the job begins (search_status over the state's own tables), with the
configuration the plan gives it.

This module imports neither torch nor lightgbm.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from hmrec.cloud_costs import V2CloudConfig, load_v2_cloud_config
from hmrec.config import SelectionRule, load_selection_rule
from hmrec.eval.label_access import PRERANK_SEARCH_LABELS_PURPOSE
from hmrec.frozen_candidates.job import committed_stamp
from hmrec.gpu_compute.settings import load_gpu_compute_settings
from hmrec.paths import ProjectPaths, RecallDiagnosisPaths
from hmrec.preranking.answers import WeekAnswers, week_answers
from hmrec.preranking.context import PrerankRun, other_paths
from hmrec.preranking.job import prerank_run
from hmrec.preranking.search_plan import (
    LIGHTGBM,
    ArmsInputs,
    RunSpec,
    SearchStatus,
    resolve,
)
from hmrec.preranking.search_records import arm_costs, load_finished, m0_baselines
from hmrec.preranking.search_settings import SearchSettings, load_search_settings
from hmrec.preranking.settings import load_prerank_settings
from hmrec.recall_diagnosis.context import V2Process, load_v2_process, new_run_id, use_local_inputs
from hmrec.run_records import RunStamp

STATE_RESULTS = "results"


@dataclass(frozen=True)
class SearchRun:
    """One job of the search.

    Attributes:
        prerank: m0's context, its paths on m0's state (read only): the tables, samples, the
            columns, the lock, the fold manifest, the runtime and the commit.
        paths: The same inputs with m1's state root: everything the job writes.
        settings: configs/v2/preranking_search.yaml.
        rule: configs/selection_rule.yaml.
        prices: configs/v2/cloud.yaml.
        purpose: The purpose every read of a target's labels is recorded with (the search's;
            v2-s3-m2's runs record their own).
    """

    prerank: PrerankRun
    paths: RecallDiagnosisPaths
    settings: SearchSettings
    rule: SelectionRule
    prices: V2CloudConfig
    purpose: str = PRERANK_SEARCH_LABELS_PURPOSE

    @property
    def run_id(self) -> str:
        """The job's run id."""
        return self.prerank.run_id

    @property
    def answers_view(self) -> PrerankRun:
        """m0's context with m1's state: a label read is recorded in m1's state."""
        return replace(self.prerank, paths=self.paths)


def search_run(
    process: V2Process, paths: RecallDiagnosisPaths, stamp: RunStamp, ids: tuple[str, str]
) -> SearchRun:
    """The context of a job on `paths` (m1's state root; ids: the run id, the script).

    Raises:
        ValueError: If the state root is not m1's state.
    """
    prerank = prerank_run(process, other_paths(paths, load_settings(paths).prerank_state),
                          stamp, ids)  # fmt: skip
    settings = load_search_settings(paths.preranking_search_file, prerank.settings.sample_weeks)
    if paths.state_root != paths.other_state_root(settings.state):
        raise ValueError(f"v2-s3-m1 runs on {settings.state}, not on {paths.state_root}")
    return SearchRun(prerank, paths, settings, load_selection_rule(paths.selection_rule_file),
                     load_v2_cloud_config(paths.v2_cloud_config_file))  # fmt: skip


def load_settings(paths: ProjectPaths) -> SearchSettings:
    """The search's settings (m0's sample weeks checked)."""
    sample_weeks = load_prerank_settings(paths.preranking_config_file).sample_weeks
    return load_search_settings(paths.preranking_search_file, sample_weeks)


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


def search_status(run: SearchRun) -> SearchStatus:
    """Where the search stands, from m1's state's tables and m0's sums."""
    return status_from(
        (run.settings, run.rule),
        (run.paths.state_root / STATE_RESULTS, run.prerank.paths.state_root / STATE_RESULTS),
        run.prerank.settings.sampling.negatives_per_positive,
    )


def status_from(
    rules: tuple[SearchSettings, SelectionRule], folders: tuple[Path, Path], stored: int
) -> SearchStatus:
    """Where the search stands (a job's state, or the records downloaded to the laptop).

    Args:
        rules: (configs/v2/preranking_search.yaml, configs/selection_rule.yaml).
        folders: (m1's results folder, m0's results folder: baseline_sums_{week}.csv).
        stored: The negatives per positive m0's samples hold.
    """
    settings, rule = rules
    results_folder, m0_folder = folders
    targets = list(settings.targets)
    results, done = load_finished(results_folder, targets)
    measure = settings.measure
    baselines = m0_baselines(m0_folder, targets, measure.final_depths, measure.k)
    status = resolve(settings, rule, (results, done), stored, ArmsInputs({}, baselines))
    points = {arm: (point.run, point.point) for arm, point in status.points.items()}
    costs = arm_costs(results_folder, points, f"final-{LIGHTGBM}")
    return resolve(settings, rule, (results, done), stored, ArmsInputs(costs, baselines))


def target_answers(run: SearchRun, spec: RunSpec, target: str) -> WeekAnswers:
    """The target's labels and slices, the read recorded first in label_access_{run}.csv."""
    return week_answers(run.answers_view, target, (spec.name, run.purpose))


def runnable(run: SearchRun, name: str) -> RunSpec:
    """The run the job may start now (the plan names it as runnable).

    Raises:
        ValueError: If it is not runnable now.
    """
    return search_status(run).runnable_run(name)
