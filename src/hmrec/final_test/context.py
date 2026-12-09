"""What a job of v2-s5-m0 holds (docs/proposal.md §5.14).

A job runs on m0's state (configs/v2/final_test.yaml: states/s5m0-test) and reads, never writes,
the states of stages 2-4 named under read_states. Stage 5 runs the code of those stages by import
(AGENTS.md §5: hmrec.final_test may import hmrec.frozen_candidates, hmrec.preranking and
hmrec.ranking), through views whose state root is m0's, so nothing it writes goes to an earlier
state:

    frozen_view   part C's context (hmrec.frozen_candidates.context.FrozenRun) whose weeks may
                  be T weeks (FrozenSettings.stage5_t_weeks, set here and nowhere else): the
                  chains and the candidates of T1-T4, and the rehearsal's candidates of V4
    week_view     stage 4's context (hmrec.ranking.context.RankingRun) and its stage-3 view for
                  ONE week: that week is its only "V week" and "panel week", and its candidates
                  are part C's state's for the rehearsal's V4 (the frozen ones stage 4 used) and
                  m0's own state's for a T week
    lgb_view      m1's search context (S2-f1's settings) on m0's state
    dcn_view      phase B's context (C's settings) on m0's state

The weeks a training reads lie in three states: the pre-ranker's samples of F4 in stage 3's,
those of V1-V4 and every F and V week's wide table and ranker samples in stage 4's, and T1-T3's
in m0's own (prerank_samples_paths, ranking_week_paths); the training modules read each week's
folders there (hmrec.final_test.prerank, .lgb, .dcn).

This module imports neither torch nor lightgbm.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from hmrec.cloud_costs import V2CloudConfig, load_v2_cloud_config
from hmrec.config import BaseConfig, SelectionRule, load_selection_rule
from hmrec.data.folds import FoldManifest, load_fold_manifest
from hmrec.eval import label_access
from hmrec.final_test.eval_settings import EvalSettings, load_eval_settings
from hmrec.final_test.settings import FinalTestSettings, Part, load_final_test_settings
from hmrec.frozen_candidates.context import FrozenRun
from hmrec.frozen_candidates.job import committed_stamp
from hmrec.frozen_candidates.steps import trained_week
from hmrec.gpu_compute.settings import load_gpu_compute_settings
from hmrec.paths import ProjectPaths, RecallDiagnosisPaths
from hmrec.preranking.context import PrerankRun, other_paths
from hmrec.ranking.context import RankingRun, prerank_view
from hmrec.ranking.dcn_context import DcnRun
from hmrec.ranking.dcn_search_context import DcnSearchRun
from hmrec.ranking.dcn_search_settings import DcnSearchSettings, load_dcn_search_settings
from hmrec.ranking.final_lock import read_lock
from hmrec.ranking.job import ranking_run
from hmrec.ranking.search_context import SearchRun
from hmrec.ranking.search_settings import SearchSettings, load_search_settings
from hmrec.recall_diagnosis.context import V2Process, load_v2_process, new_run_id, use_local_inputs
from hmrec.run_records import RunStamp
from hmrec.v2_runtime import V2Runtime

RESULTS = "results"
RANK_LOCK = "configs/v2/rank.lock.yaml"
SEARCH_CONFIG = "configs/v2/ranking_search.yaml"
DCN_SEARCH_CONFIG = "configs/v2/ranking_dcnv2_search.yaml"
CANDIDATES, STAGE3, RANKING = "candidates", "prerank", "ranking"
# The label purposes the config names, as hmrec.eval.label_access defines them.
PURPOSES = {
    "FINAL_REHEARSAL_LABELS_PURPOSE": label_access.FINAL_REHEARSAL_LABELS_PURPOSE,
    "FINAL_TRAINING_LABELS_PURPOSE": label_access.FINAL_TRAINING_LABELS_PURPOSE,
}


@dataclass(frozen=True)
class FinalTestRun:
    """One job or step of v2-s5-m0.

    Attributes:
        paths: The inputs (the local copy) and m0's state root: everything it writes.
        m0: Stage 4's context on its own state (read only); it carries stage 3's context, the
            columns, the pre-ranker's lock, the base config, the runtime and this run's ids.
        settings: configs/v2/final_test.yaml.
        evaluation: configs/v2/final_eval.yaml.
        search: m1's settings (configs/v2/ranking_search.yaml: S2-f1).
        phase_b: phase B's settings (configs/v2/ranking_dcnv2_search.yaml: C, with phase A's).
        lock: configs/v2/rank.lock.yaml, its sources checked.
        rule: configs/selection_rule.yaml.
        prices: configs/v2/cloud.yaml.
    """

    paths: RecallDiagnosisPaths
    m0: RankingRun
    settings: FinalTestSettings
    evaluation: EvalSettings
    search: SearchSettings
    phase_b: DcnSearchSettings
    lock: Mapping[str, Any]
    rule: SelectionRule
    prices: V2CloudConfig

    @property
    def results(self) -> Path:
        """{m0's state}/results/."""
        return self.paths.state_root / RESULTS

    @property
    def manifest(self) -> FoldManifest:
        """The fold manifest."""
        return self.m0.manifest

    @property
    def base(self) -> BaseConfig:
        """configs/base.yaml with the v2 runtime."""
        return self.m0.base

    @property
    def runtime(self) -> V2Runtime:
        """The v2 runtime of the job."""
        return self.m0.runtime

    @property
    def stamp(self) -> RunStamp:
        """The commit of the code."""
        return self.m0.stamp

    @property
    def run_id(self) -> str:
        """The run."""
        return self.m0.run_id

    @property
    def script(self) -> str:
        """The script (for the records)."""
        return self.m0.script

    def state(self, name: str) -> RecallDiagnosisPaths:
        """The inputs with a read state's root (read only), by its name in read_states."""
        return other_paths(self.paths, self.settings.read_states[name])

    def purpose(self, key: str) -> str:
        """A label purpose of the config ("v4" or "t_training"), as label_access defines it."""
        return PURPOSES[self.settings.labels_purposes[key]]

    def is_rehearsal_week(self, week: str) -> bool:
        """True for the rehearsal's week (V4)."""
        return week == self.settings.rehearsal_week

    def candidates_paths(self, week: str) -> RecallDiagnosisPaths:
        """Where a week's candidates are: part C's state for V4 (the frozen ones), m0's for T."""
        return self.state(CANDIDATES) if self.is_rehearsal_week(week) else self.paths

    def prerank_samples_paths(self, week: str) -> RecallDiagnosisPaths:
        """Where a training week's pre-ranker samples are.

        Stage 3's state for an F week, stage 4's for a V week, m0's own for a T week.
        """
        phase = self.manifest.get(week).phase
        if phase == "T":
            return self.paths
        return self.state(STAGE3) if phase == "F" else self.state(RANKING)

    def ranking_week_paths(self, week: str) -> RecallDiagnosisPaths:
        """Where a training week's wide table and ranker samples are.

        Stage 4's state for an F or V week, m0's own for a T week.
        """
        return self.paths if self.manifest.get(week).phase == "T" else self.state(RANKING)


def frozen_view(run: FinalTestRun, weeks: tuple[str, ...], first_update_week: str) -> FrozenRun:
    """Part C's context on m0's state whose generated weeks are `weeks` (T weeks allowed)."""
    stage3 = run.m0.stage3
    settings = replace(stage3.frozen, weeks=weeks, first_update_week=first_update_week,
                       state=run.settings.state, d_weeks=(), stage5_t_weeks=True)  # fmt: skip
    return FrozenRun(
        paths=run.paths, stage2=stage3.stage2, base=run.base, runtime=run.runtime,
        preprocess=stage3.preprocess, settings=settings, lock=run.m0.lock, manifest=run.manifest,
        device=run.runtime.device, stamp=run.stamp, run_id=run.run_id, script=run.script,
    )  # fmt: skip


def week_view(run: FinalTestRun, week: str) -> tuple[RankingRun, PrerankRun]:
    """Stage 4's and stage 3's contexts for one week on m0's state (see the module docstring)."""
    stage3 = run.m0.stage3
    frozen = replace(stage3.frozen, state=run.settings.state, stage5_t_weeks=True)
    stage3 = replace(stage3, candidates=run.candidates_paths(week), frozen=frozen)
    previous = trained_week(run.manifest, week)
    settings = run.m0.settings
    chain = replace(settings.chain, start_predicts=week, update_weeks=(previous,),
                    predicts=(week,))  # fmt: skip
    settings = replace(settings, state=run.settings.state, f_weeks=(), v_weeks=(week,),
                       panel_weeks=(week,), baseline_weeks=(), chain=chain)  # fmt: skip
    ranking = replace(run.m0, paths=run.paths, stage3=stage3, settings=settings)
    prerank = prerank_view(ranking)
    prerank = replace(prerank, settings=replace(prerank.settings, sample_weeks=(week,)))
    return ranking, prerank


def lgb_view(run: FinalTestRun, ranking: RankingRun) -> SearchRun:
    """m1's search context (S2-f1) on m0's state, with the rehearsal's label purpose."""
    settings = replace(run.search, state=run.settings.state, label_purpose=run.purpose("v4"))
    return SearchRun(run.paths, ranking, settings, run.rule, run.prices)


def dcn_view(run: FinalTestRun, ranking: RankingRun) -> DcnSearchRun:
    """Phase B's context (C) on m0's state, with the rehearsal's label purpose."""
    purpose = run.purpose("v4")
    phase_a = replace(run.phase_b.phase_a, labels_purpose=purpose)
    dcn = DcnRun(run.paths, ranking, run.state("lgb"), phase_a, run.search.measure.slices,
                 run.prices)  # fmt: skip
    settings = replace(run.phase_b, phase_a=phase_a, state=run.settings.state,
                       labels_purpose=purpose)  # fmt: skip
    return DcnSearchRun(dcn, settings, run.rule)


def check_purposes(settings: FinalTestSettings) -> None:
    """The config names hmrec.eval.label_access's two purposes of m0.

    Raises:
        ValueError: Otherwise.
    """
    names = set(settings.labels_purposes.values())
    if names != set(PURPOSES):
        raise ValueError(f"the label purposes {sorted(names)} are not {sorted(PURPOSES)}")


def final_test_run(
    process: V2Process, paths: RecallDiagnosisPaths, stamp: RunStamp, ids: tuple[str, str]
) -> FinalTestRun:
    """The context of a job or step on `paths` (ids: the run id, the script).

    Raises:
        ValueError: If the state is not m0's, a lock or a source changed, or the purposes are
            not label_access's.
    """
    root = paths.project_root
    manifest = load_fold_manifest(paths.fold_manifest_file)
    settings = load_final_test_settings(paths.final_test_config_file, manifest, root)
    if paths.state_root != paths.other_state_root(settings.state):
        raise ValueError(f"v2-s5-m0 runs on {settings.state}, not on {paths.state_root}")
    check_purposes(settings)
    rule = load_selection_rule(paths.selection_rule_file)
    m0 = ranking_run(process, other_paths(paths, settings.read_states[RANKING]), stamp, ids)
    return FinalTestRun(
        paths=paths, m0=m0, settings=settings,
        evaluation=load_eval_settings(paths.final_eval_config_file),
        search=load_search_settings(root / SEARCH_CONFIG),
        phase_b=load_dcn_search_settings(root / DCN_SEARCH_CONFIG, root, rule),
        lock=read_lock(root, root / RANK_LOCK), rule=rule,
        prices=load_v2_cloud_config(paths.v2_cloud_config_file),
    )  # fmt: skip


def start_final_test_job(
    project: ProjectPaths, environment: Mapping[str, str], part: str, script: str
) -> FinalTestRun:
    """Check the process, copy the inputs to the local disk, and build the job's context.

    Raises:
        RuntimeError: On uncommitted code.
        ValueError: If this is not a v2 process on m0's state.
    """
    process = load_v2_process(project, environment)
    stamp = committed_stamp(project)
    folder = load_gpu_compute_settings(project.gpu_compute_config_file).local_inputs_folder
    # The departments table too: R8 reads it for F3 (hmrec.recall_v2.inputs).
    manifests = [process.paths.article_departments_manifest_file]
    local, _ = use_local_inputs(process.paths, folder, manifests)
    return final_test_run(process, local, stamp, (new_run_id(part), script))


def final_test_step_run(
    project: ProjectPaths, environment: Mapping[str, str], run_id: str, script: str
) -> FinalTestRun:
    """The context of one step process (its inputs root is the job's local copy)."""
    process = load_v2_process(project, environment)
    stamp = committed_stamp(project)
    return final_test_run(process, process.paths, stamp, (run_id, script))


def require_machine(run: FinalTestRun, part: Part) -> None:
    """A part runs on its machine type and device.

    Raises:
        ValueError: If the job runs elsewhere.
    """
    machine = run.settings.machine_type(part)
    device = "cuda" if part.machine == "gpu" else "cpu"
    runtime = run.runtime
    if (runtime.machine_type, runtime.device) != (machine, device):
        raise ValueError(f"{part.name} runs on {machine} ({device}), not on "
                         f"{runtime.machine_type} ({runtime.device})")  # fmt: skip
