"""What a job of R12's repeats holds (v2-s6-m3, part C3; configs/v2/r12_repeats.yaml).

A job runs on the measurement's own state (its results/ holds every table) and writes each variant's
week into that variant's state. V4 goes through stage 5's path by import: RepeatView is stage 5's
context (hmrec.final_test.context.FinalTestRun) on one variant's state, with

    - V4 as an ordinary week, not as stage 5's rehearsal week: its R12 checkpoint is the variant's
      own (chains/r12/V3/V3.pt of its state), as a T week's is;
    - V4's frozen candidates of part C (states/s2m3-candidates), R5's factors and R6's vectors with
      them: never generated again;
    - no training week: no model is trained here, the three models of V4 are the record's.

This module imports neither torch nor lightgbm.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from hmrec.cloud_costs import load_v2_cloud_config
from hmrec.config import load_selection_rule
from hmrec.data.folds import FoldManifest, load_fold_manifest
from hmrec.eval.label_access import R12_REPEATS_LABELS_PURPOSE
from hmrec.final_test.context import (
    CANDIDATES,
    DCN_SEARCH_CONFIG,
    RANK_LOCK,
    RANKING,
    SEARCH_CONFIG,
    FinalTestRun,
)
from hmrec.final_test.eval_settings import load_eval_settings
from hmrec.final_test.settings import FinalTestSettings, load_final_test_settings
from hmrec.frozen_candidates.job import committed_stamp
from hmrec.gpu_compute.settings import load_gpu_compute_settings
from hmrec.kept_weeks.history_settings import bucket_folder
from hmrec.kept_weeks.repeats_settings import RepeatPart, RepeatSettings, load_repeat_settings
from hmrec.paths import ProjectPaths, RecallDiagnosisPaths
from hmrec.preranking.context import other_paths
from hmrec.ranking.context import RankingRun
from hmrec.ranking.dcn_search_settings import load_dcn_search_settings
from hmrec.ranking.final_lock import read_lock
from hmrec.ranking.job import ranking_run
from hmrec.ranking.search_settings import load_search_settings
from hmrec.recall_diagnosis.context import V2Process, load_v2_process, new_run_id, use_local_inputs
from hmrec.run_records import RunStamp

TABLES = "repeats"  # {state}/results/repeats_{name}.csv


@dataclass(frozen=True)
class RepeatView(FinalTestRun):
    """Stage 5's context for V4 on one variant's state (see the module docstring).

    Attributes:
        variant: The variant's name.
    """

    variant: str

    def is_rehearsal_week(self, week: str) -> bool:
        """V4 is an ordinary week here: its checkpoint is the variant's own."""
        return False

    def purpose(self, key: str) -> str:
        """The purpose of a label read: this measurement's, whatever stage 5's key."""
        return R12_REPEATS_LABELS_PURPOSE

    def candidates_paths(self, week: str) -> RecallDiagnosisPaths:
        """V4's frozen candidates (part C's state); never generated."""
        return self.state(CANDIDATES)


@dataclass(frozen=True)
class RepeatRun:
    """One job of R12's repeats, or one of its step processes.

    Attributes:
        settings: configs/v2/r12_repeats.yaml.
        own: Stage 4's context on the measurement's own state (its records, its label reads).
        views: Variant -> stage 5's context on the variant's state.
    """

    settings: RepeatSettings
    own: RankingRun
    views: Mapping[str, RepeatView]

    @property
    def manifest(self) -> FoldManifest:
        """The fold manifest."""
        return self.own.manifest

    @property
    def results(self) -> Path:
        """{the measurement's state}/results/."""
        return self.own.paths.state_root / "results"

    def table_file(self, name: str) -> Path:
        """{the measurement's state}/results/repeats_{name}.csv."""
        return self.results / f"{TABLES}_{name}.csv"

    def record_folder(self, relative: str) -> Path:
        """A folder of V4's record (read only)."""
        return bucket_folder(self.own.paths.state_root, f"{self.settings.record.state}/{relative}")


def view_settings(
    stage5: FinalTestSettings, settings: RepeatSettings, manifest: FoldManifest, variant: str
) -> FinalTestSettings:
    """Stage 5's settings for one variant: its state, V4 as the only target, nothing to rehearse."""
    names = [fold.name for fold in manifest.folds]
    end = names.index(settings.week)
    return replace(
        stage5,
        milestone=settings.milestone,
        state=settings.variant_state(variant),
        rehearsal_week="",
        targets=(settings.week,),
        windows={settings.week: tuple(names[end - 4 : end])},
        parts={},
    )


def repeat_run(
    process: V2Process, paths: RecallDiagnosisPaths, stamp: RunStamp, ids: tuple[str, str]
) -> RepeatRun:
    """The context of a job or step on `paths` (ids: the run id, the script).

    Raises:
        ValueError: If the state is not the measurement's, or a lock or a frozen config changed.
    """
    root = paths.project_root
    manifest = load_fold_manifest(paths.fold_manifest_file)
    settings = load_repeat_settings(paths.r12_repeats_config_file, manifest)
    if paths.state_root != paths.other_state_root(settings.state):
        raise ValueError(f"the repeats run on {settings.state}, not on {paths.state_root}")
    stage5 = load_final_test_settings(paths.final_test_config_file, manifest, root)
    stage4 = ranking_run(process, other_paths(paths, stage5.read_states[RANKING]), stamp, ids)
    rule = load_selection_rule(paths.selection_rule_file)
    evaluation = load_eval_settings(paths.final_eval_config_file)
    search = load_search_settings(root / SEARCH_CONFIG)
    phase_b = load_dcn_search_settings(root / DCN_SEARCH_CONFIG, root, rule)
    lock = read_lock(root, root / RANK_LOCK)
    prices = load_v2_cloud_config(paths.v2_cloud_config_file)
    views = {}
    for name in settings.variants:
        views[name] = RepeatView(
            paths=other_paths(paths, settings.variant_state(name)), m0=stage4,
            settings=view_settings(stage5, settings, manifest, name), evaluation=evaluation,
            search=search, phase_b=phase_b, lock=lock, rule=rule, prices=prices, variant=name,
        )  # fmt: skip
    return RepeatRun(settings, replace(stage4, paths=paths), views)


def start_repeats_job(
    project: ProjectPaths, environment: Mapping[str, str], part: str, script: str
) -> RepeatRun:
    """Check the process, copy the inputs to the local disk, and build the job's context.

    Raises:
        RuntimeError: On uncommitted code.
        ValueError: If this is not a v2 process on the measurement's state.
    """
    process = load_v2_process(project, environment)
    stamp = committed_stamp(project)
    folder = load_gpu_compute_settings(project.gpu_compute_config_file).local_inputs_folder
    manifests = [process.paths.article_departments_manifest_file]
    local, _ = use_local_inputs(process.paths, folder, manifests)
    return repeat_run(process, local, stamp, (new_run_id(part), script))


def repeats_step_run(
    project: ProjectPaths, environment: Mapping[str, str], run_id: str, script: str
) -> RepeatRun:
    """The context of one step process (its inputs root is the job's local copy)."""
    process = load_v2_process(project, environment)
    return repeat_run(process, process.paths, committed_stamp(project), (run_id, script))


def require_machine(run: RepeatRun, part: RepeatPart) -> None:
    """A part runs on its device's machine type.

    Raises:
        ValueError: If the job runs elsewhere.
    """
    runtime, planned = run.own.runtime, run.settings.machines[part.device]
    if (runtime.machine_type, runtime.device) != (planned, part.device):
        raise ValueError(f"{part.name} runs on {planned} ({part.device}), not on "
                         f"{runtime.machine_type} ({runtime.device})")  # fmt: skip
