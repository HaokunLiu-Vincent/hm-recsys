"""What a job of v2-s5-m3 holds (docs/proposal.md §5.16; configs/v2/depth_followup.yaml).

ADDED AFTER THE T WEEKS WERE OPENED; ONE CONFIGURATION; REPORTED ONLY.

A job runs on m3's state (states/s5m3-depth) and reads, never writes, the states named under
read_states. m3 runs stage 5's path (hmrec.final_test) and, through it, stages 2-4's code, by
import: DepthView is m0's context (hmrec.final_test.context.FinalTestRun) with

    - the pre-ranker's depth replaced IN MEMORY: stage 4's table depth (configs/v2/ranking.yaml,
      v_tables.keep_depth) and the pre-ranker lock's depth (configs/v2/prerank.lock.yaml,
      model.depth). Neither file is edited; their sha256 are checked by the settings;
    - m3's targets (V1-V4, T1-T4) and windows, and no rehearsal week of m0's;
    - the weeks' inputs where they are (see the methods below).

Two views exist (DepthRun): the main one at depth 1,500 on m3's state, and the control check's
at depth 800 on its own state (states/s5m3-depth-control-2: a state root lies directly in states/,
so it cannot be a folder inside m3's), which reads the frozen inputs at 800 of stage 4 for its
training windows. Every job runs on m3's state; the parts' rows of both views go to m3's own
results/ (DepthRun.results), so the walk sees one state.

This module imports neither torch nor lightgbm.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from hmrec.cloud_costs import load_v2_cloud_config
from hmrec.config import load_selection_rule
from hmrec.data.folds import load_fold_manifest
from hmrec.depth_followup.settings import DepthSettings, load_depth_settings
from hmrec.eval.label_access import DEPTH_FV_LABELS_PURPOSE
from hmrec.final_test.context import FinalTestRun
from hmrec.final_test.eval_settings import load_eval_settings
from hmrec.final_test.settings import FinalTestSettings, Part, load_final_test_settings
from hmrec.frozen_candidates.job import committed_stamp
from hmrec.gpu_compute.settings import load_gpu_compute_settings
from hmrec.paths import ProjectPaths, RecallDiagnosisPaths
from hmrec.preranking.context import other_paths
from hmrec.ranking.context import RankingRun
from hmrec.ranking.dcn_search_settings import load_dcn_search_settings
from hmrec.ranking.final_lock import read_lock
from hmrec.ranking.job import ranking_run
from hmrec.ranking.search_settings import load_search_settings
from hmrec.recall_diagnosis.context import V2Process, load_v2_process, new_run_id, use_local_inputs
from hmrec.run_records import RunStamp

# The read states of configs/v2/depth_followup.yaml.
CANDIDATES, STAGE2, PRERANK, PRERANK_SEARCH = "candidates", "stage2", "prerank", "prerank_search"
RANKING, LGB, TEST = "ranking", "lgb", "test"
RESULTS = "results"
SEARCH_CONFIG = "configs/v2/ranking_search.yaml"
DCN_SEARCH_CONFIG = "configs/v2/ranking_dcnv2_search.yaml"
RANK_LOCK = "configs/v2/rank.lock.yaml"
T_PHASE, V_PHASE = "T", "V"
CPU = "cpu"


@dataclass(frozen=True)
class DepthView(FinalTestRun):
    """m0's context at one depth on m3's state (see the module docstring).

    Attributes:
        depth: The pre-ranker's depth of this view (1,500, or 800 for the control check).
        control: True for the control check's view.
    """

    depth: int
    control: bool

    @property
    def bucket_root(self) -> Path:
        """The folder that holds the bucket's states.

        A file of the view's state is recorded by its key below it (states/<state>/...; AGENTS.md
        §13), for the main view and the control's alike.
        """
        return self.paths.state_root.parent.parent

    def phase(self, week: str) -> str:
        """The week's phase in the fold manifest (D, F, V or T)."""
        return self.manifest.get(week).phase

    def is_rehearsal_week(self, week: str) -> bool:
        """m3 has no rehearsal week of m0's (its control check is its own)."""
        return False

    def purpose(self, key: str) -> str:
        """The purpose of an F or V week's read: m3's own, whatever m0's key."""
        return DEPTH_FV_LABELS_PURPOSE

    def candidates_paths(self, week: str) -> RecallDiagnosisPaths:
        """A week's frozen candidates: part C's state (F, V) or m0's (T); never generated."""
        return self.state(TEST) if self.phase(week) == T_PHASE else self.state(CANDIDATES)

    def frozen_paths(self, week: str) -> RecallDiagnosisPaths:
        """The state of a V or T week's frozen inputs at 800 (sources, table, samples, panel).

        Raises:
            ValueError: For a week that is neither a V nor a T week.
        """
        phase = self.phase(week)
        if phase not in (V_PHASE, T_PHASE):
            raise ValueError(f"{week} ({phase}) has no frozen inputs of stage 4 or 5")
        return self.state(TEST) if phase == T_PHASE else self.state(RANKING)

    def prerank_samples_paths(self, week: str) -> RecallDiagnosisPaths:
        """Where a training week's pre-ranker samples are.

        Stage 3's state for a D or F week (drawn over every depth). For a V week: stage 4's at
        800 for the control check, m3's own at 1,500 otherwise. For a T week: m3's own.
        """
        phase = self.phase(week)
        if phase in ("D", "F"):
            return self.state(PRERANK)
        if phase == V_PHASE and self.control:
            return self.state(RANKING)
        return self.paths

    def ranking_week_paths(self, week: str) -> RecallDiagnosisPaths:
        """Where a training week's wide table and ranker samples are.

        Stage 4's state (at 800) for the control check; m3's own (at 1,500) otherwise.
        """
        return self.state(RANKING) if self.control else self.paths


@dataclass(frozen=True)
class DepthRun:
    """One job or step of v2-s5-m3.

    Attributes:
        settings: configs/v2/depth_followup.yaml.
        main: The view at depth 1,500 on m3's state.
        control: The control check's view at depth 800 on states/s5m3-depth-control-2.
    """

    settings: DepthSettings
    main: DepthView
    control: DepthView

    @property
    def paths(self) -> RecallDiagnosisPaths:
        """The inputs (the local copy) and m3's state root."""
        return self.main.paths

    @property
    def results(self) -> Path:
        """{m3's state}/results/: every part's row, the control check's included."""
        return self.main.results

    @property
    def run_id(self) -> str:
        """The run."""
        return self.main.run_id

    def view(self, part: str) -> DepthView:
        """The control check's view for a control part, the main view otherwise."""
        return self.control if self.settings.part(part).is_control else self.main


def at_depth(stage4: RankingRun, depth: int) -> RankingRun:
    """Stage 4's context with the pre-ranker's depth replaced in memory (no file is edited)."""
    tables = replace(stage4.settings.v_tables, keep_depth=depth)
    lock = replace(stage4.prerank_lock, model=replace(stage4.prerank_lock.model, depth=depth))
    return replace(stage4, settings=replace(stage4.settings, v_tables=tables), prerank_lock=lock)


def view_settings(m0: FinalTestSettings, settings: DepthSettings) -> FinalTestSettings:
    """m0's settings for m3: its targets, windows, read states and parts; no rehearsal week."""
    parts = {name: Part(name, part.side, CPU, part.weeks, part.after)
             for name, part in settings.parts.items()}  # fmt: skip
    return replace(
        m0,
        milestone=settings.milestone,
        state=settings.state,
        read_states=dict(settings.read_states),
        rehearsal_week="",
        targets=settings.all_targets(),
        windows=dict(settings.windows),
        lightgbm_train_trees=settings.train_trees,
        lightgbm_read_trees=settings.read_trees,
        parts=parts,
        machine=settings.machine,
        parallel_cpu_jobs=settings.parallel_cpu_jobs,
        cap_usd=settings.cap_usd,
    )


def depth_run(
    process: V2Process, paths: RecallDiagnosisPaths, stamp: RunStamp, ids: tuple[str, str]
) -> DepthRun:
    """The context of a job or step on `paths` (ids: the run id, the script).

    Raises:
        ValueError: If the state is not m3's, or a lock, a frozen config or a record changed.
    """
    root = paths.project_root
    manifest = load_fold_manifest(paths.fold_manifest_file)
    settings = load_depth_settings(paths.depth_followup_config_file, manifest, root)
    if paths.state_root != paths.other_state_root(settings.state):
        raise ValueError(f"v2-s5-m3 runs on {settings.state}, not on {paths.state_root}")
    m0_settings = load_final_test_settings(paths.final_test_config_file, manifest, root)
    final = view_settings(m0_settings, settings)
    rule = load_selection_rule(paths.selection_rule_file)
    stage4 = ranking_run(process, other_paths(paths, settings.read_states[RANKING]), stamp, ids)
    common = {
        "settings": final, "evaluation": load_eval_settings(paths.final_eval_config_file),
        "search": load_search_settings(root / SEARCH_CONFIG),
        "phase_b": load_dcn_search_settings(root / DCN_SEARCH_CONFIG, root, rule),
        "lock": read_lock(root, root / RANK_LOCK), "rule": rule,
        "prices": load_v2_cloud_config(paths.v2_cloud_config_file),
    }  # fmt: skip
    main = DepthView(paths=paths, m0=at_depth(stage4, settings.depth), depth=settings.depth,
                     control=False, **common)  # fmt: skip
    control_paths = other_paths(paths, settings.control_state)
    control = DepthView(paths=control_paths, m0=at_depth(stage4, settings.control_depth),
                        depth=settings.control_depth, control=True, **common)  # fmt: skip
    return DepthRun(settings, main, control)


def start_depth_job(
    project: ProjectPaths, environment: Mapping[str, str], part: str, script: str
) -> DepthRun:
    """Check the process, copy the inputs to the local disk, and build the job's context.

    Raises:
        RuntimeError: On uncommitted code.
        ValueError: If this is not a v2 process on m3's state.
    """
    process = load_v2_process(project, environment)
    stamp = committed_stamp(project)
    folder = load_gpu_compute_settings(project.gpu_compute_config_file).local_inputs_folder
    # The departments table too: R8 reads it for F3 (hmrec.recall_v2.inputs).
    manifests = [process.paths.article_departments_manifest_file]
    local, _ = use_local_inputs(process.paths, folder, manifests)
    return depth_run(process, local, stamp, (new_run_id(part), script))


def depth_step_run(
    project: ProjectPaths, environment: Mapping[str, str], run_id: str, script: str
) -> DepthRun:
    """The context of one step process (its inputs root is the job's local copy)."""
    process = load_v2_process(project, environment)
    stamp = committed_stamp(project)
    return depth_run(process, process.paths, stamp, (run_id, script))


def require_machine(run: DepthRun) -> None:
    """Every part runs on the config's machine type, on the CPU.

    Raises:
        ValueError: If the job runs elsewhere.
    """
    runtime = run.main.runtime
    if (runtime.machine_type, runtime.device) != (run.settings.machine, CPU):
        raise ValueError(f"v2-s5-m3 runs on {run.settings.machine} (cpu), not on "
                         f"{runtime.machine_type} ({runtime.device})")  # fmt: skip
