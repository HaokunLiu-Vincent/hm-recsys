"""What a job of v2-s5-m2 holds (docs/proposal.md §5.15; configs/v2/kaggle.yaml).

A job runs on m2's state (states/s5m2-kaggle) and reads, never writes, m0's state
(states/s5m0-test, the read state "test") and the states of stages 2-4. m2 runs m0's code
(hmrec.final_test) and, through it, stages 2-4's, by import: KaggleView is m0's context
(hmrec.final_test.context.FinalTestRun) on m2's state with

    - a view of the fold manifest (hmrec.kaggle.weeks): K after T4 for K's models, or one shard
      as the week after T4 (a rehearsal shard after T3);
    - m0's settings with K as the one target (window T1-T4), the chains' plans from m0's models
      that predict T4, and no rehearsal week of m0's;
    - the training weeks where they are: the samples of T1-T3 in m0's state, T4's in m2's own.

The models a shard reads (ModelSet) are named here: m0's models of T4 for a rehearsal shard
(nothing trained again), K's own for a K shard.

This module imports neither torch nor lightgbm.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from hmrec.cloud_costs import load_v2_cloud_config
from hmrec.config import load_selection_rule
from hmrec.data.folds import FoldManifest, load_fold_manifest
from hmrec.final_test.context import FinalTestRun
from hmrec.final_test.eval_settings import load_eval_settings
from hmrec.final_test.settings import ChainPlan, FinalTestSettings, load_final_test_settings
from hmrec.frozen_candidates.job import committed_stamp
from hmrec.gpu_compute.settings import load_gpu_compute_settings
from hmrec.kaggle.settings import KaggleSettings, load_kaggle_settings
from hmrec.kaggle.weeks import k_manifest, shard_manifest
from hmrec.paths import ProjectPaths, RecallDiagnosisPaths
from hmrec.preranking.context import other_paths
from hmrec.ranking.dcn_search_settings import load_dcn_search_settings
from hmrec.ranking.final_lock import read_lock
from hmrec.ranking.job import ranking_run
from hmrec.ranking.search_settings import load_search_settings
from hmrec.ranking.steps import MODELS_RUN
from hmrec.recall_diagnosis.context import V2Process, load_v2_process, new_run_id, use_local_inputs
from hmrec.run_records import RunStamp

TEST, OWN, RANKING = "test", "own", "ranking"
CHAINS = ("r6", "r12")
LGB_MODEL, DCN_MODEL = "lgb_model", "dcn_model"
R5_FACTORS = "r5_factors"
SEARCH_CONFIG = "configs/v2/ranking_search.yaml"
DCN_SEARCH_CONFIG = "configs/v2/ranking_dcnv2_search.yaml"
RANK_LOCK = "configs/v2/rank.lock.yaml"


@dataclass(frozen=True)
class KaggleView(FinalTestRun):
    """m0's context on m2's state (see the module docstring).

    Attributes:
        window: K's training weeks (T1-T4); the last one's samples are m2's own.
    """

    window: tuple[str, ...]

    def own_training_week(self, week: str) -> bool:
        """True for T4, whose samples m2 builds; False for T1-T3, m0's.

        Raises:
            ValueError: For a week outside K's window.
        """
        if week not in self.window:
            raise ValueError(f"{week} is not a training week of K ({self.window})")
        return week == self.window[-1]

    def prerank_samples_paths(self, week: str) -> RecallDiagnosisPaths:
        """Where a training week's pre-ranker samples are: m0's state, or m2's for T4."""
        return self.paths if self.own_training_week(week) else self.state(TEST)

    def ranking_week_paths(self, week: str) -> RecallDiagnosisPaths:
        """Where a training week's wide table is: m0's state (T4's too: m0 built it)."""
        self.own_training_week(week)
        return self.state(TEST)


@dataclass(frozen=True)
class ModelSet:
    """The models a shard is scored with.

    Attributes:
        r6: R6's chain model, "<read state>/<path>" (hmrec.final_test.chains.located).
        r12: R12's chain model, the same form.
        r5: The folder of R5's fit (the factors), whose rows the shard reads.
        r5_fold: The week the fit's folder is tagged with (T4 or K).
        prerank: The pre-ranker's model folder.
        lgb: S2-f1's model folder.
        dcn: C's model folder.
    """

    r6: str
    r12: str
    r5: Path
    r5_fold: str
    prerank: Path
    lgb: Path
    dcn: Path


@dataclass(frozen=True)
class KaggleRun:
    """One job or step of v2-s5-m2.

    Attributes:
        settings: configs/v2/kaggle.yaml.
        manifest: configs/fold_manifest.yaml as it is (no K).
        base: m0's context on m2's state with the plain manifest.
    """

    settings: KaggleSettings
    manifest: FoldManifest
    base: KaggleView

    @property
    def paths(self) -> RecallDiagnosisPaths:
        """The inputs (the local copy) and m2's state root: everything it writes."""
        return self.base.paths

    @property
    def results(self) -> Path:
        """{m2's state}/results/."""
        return self.base.results

    @property
    def run_id(self) -> str:
        """The run."""
        return self.base.run_id

    def test(self) -> RecallDiagnosisPaths:
        """m0's state (read only)."""
        return self.base.state(TEST)

    def view(self, manifest: FoldManifest) -> KaggleView:
        """m0's context with a view of the manifest."""
        stage3 = replace(self.base.m0.stage3, manifest=manifest)
        return replace(self.base, m0=replace(self.base.m0, stage3=stage3))

    def k_view(self) -> KaggleView:
        """The context of K's models: K follows T4."""
        return self.view(k_manifest(self.settings, self.manifest))

    def shard_view(self, shard: str) -> KaggleView:
        """The context of one shard: the shard is the week after T4 (after T3 for R01, R02)."""
        return self.view(shard_manifest(self.settings, self.manifest, shard))

    def is_rehearsal(self, shard: str) -> bool:
        """True for R01 and R02."""
        return shard in self.settings.rehearsal.shards

    def models(self, shard: str) -> ModelSet:
        """m0's models of T4 for a rehearsal shard; K's own for a K shard."""
        t3, t4 = self.settings.week.window[-2], self.settings.week.window[-1]
        if self.is_rehearsal(shard):
            test = self.test()
            return ModelSet(
                r6=f"{TEST}/chains/r6/{t3}/{t3}.pt",
                r12=f"{TEST}/chains/r12/{t3}/{t3}.pt",
                r5=test.search_week_dir(t4) / R5_FACTORS,
                r5_fold=t4,
                prerank=test.prerank_search_dir(MODELS_RUN, t4),
                lgb=test.final_test_dir(LGB_MODEL, t4),
                dcn=test.final_test_dir(DCN_MODEL, t4),
            )
        k = self.settings.week.name
        own = self.paths
        return ModelSet(
            r6=f"{OWN}/chains/r6/{t4}/{t4}.pt",
            r12=f"{OWN}/chains/r12/{t4}/{t4}.pt",
            r5=own.search_week_dir(k) / R5_FACTORS,
            r5_fold=k,
            prerank=own.prerank_search_dir(MODELS_RUN, k),
            lgb=own.final_test_dir(LGB_MODEL, k),
            dcn=own.final_test_dir(DCN_MODEL, k),
        )


def view_settings(m0: FinalTestSettings, settings: KaggleSettings) -> FinalTestSettings:
    """m0's settings for m2 (see the module docstring).

    The chains continue from m0's models that predict T4 (after the update on T3) with one
    update on T4, whose model predicts K.
    """
    t3, t4 = settings.week.window[-2], settings.week.window[-1]
    chains = {
        chain: ChainPlan(f"{TEST}/chains/{chain}/{t3}/{t3}.pt", t4, (t4,)) for chain in CHAINS
    }
    read_states = {**m0.read_states, **settings.read_states, OWN: settings.state}
    return replace(
        m0,
        milestone=settings.milestone,
        state=settings.state,
        read_states=read_states,
        rehearsal_week="",
        targets=(settings.week.name,),
        windows={settings.week.name: settings.week.window},
        chains=chains,
    )


def kaggle_run(
    process: V2Process, paths: RecallDiagnosisPaths, stamp: RunStamp, ids: tuple[str, str]
) -> KaggleRun:
    """The context of a job or step on `paths` (ids: the run id, the script).

    Raises:
        ValueError: If the state is not m2's, or a lock or a frozen config changed.
    """
    root = paths.project_root
    manifest = load_fold_manifest(paths.fold_manifest_file)
    settings = load_kaggle_settings(paths.kaggle_config_file, root)
    if paths.state_root != paths.other_state_root(settings.state):
        raise ValueError(f"v2-s5-m2 runs on {settings.state}, not on {paths.state_root}")
    m0_settings = load_final_test_settings(paths.final_test_config_file, manifest, root)
    final = view_settings(m0_settings, settings)
    rule = load_selection_rule(paths.selection_rule_file)
    stage4 = ranking_run(process, other_paths(paths, final.read_states[RANKING]), stamp, ids)
    base = KaggleView(
        paths=paths,
        m0=stage4,
        settings=final,
        evaluation=load_eval_settings(paths.final_eval_config_file),
        search=load_search_settings(root / SEARCH_CONFIG),
        phase_b=load_dcn_search_settings(root / DCN_SEARCH_CONFIG, root, rule),
        lock=read_lock(root, root / RANK_LOCK),
        rule=rule,
        prices=load_v2_cloud_config(paths.v2_cloud_config_file),
        window=settings.week.window,
    )
    return KaggleRun(settings, manifest, base)


def start_kaggle_job(
    project: ProjectPaths, environment: Mapping[str, str], part: str, script: str
) -> KaggleRun:
    """Check the process, copy the inputs to the local disk, and build the job's context.

    Raises:
        RuntimeError: On uncommitted code.
        ValueError: If this is not a v2 process on m2's state.
    """
    process = load_v2_process(project, environment)
    stamp = committed_stamp(project)
    folder = load_gpu_compute_settings(project.gpu_compute_config_file).local_inputs_folder
    # The departments table too: R8 reads it for F3 (hmrec.recall_v2.inputs).
    manifests = [process.paths.article_departments_manifest_file]
    local, _ = use_local_inputs(process.paths, folder, manifests)
    return kaggle_run(process, local, stamp, (new_run_id(part), script))


def kaggle_step_run(
    project: ProjectPaths, environment: Mapping[str, str], run_id: str, script: str
) -> KaggleRun:
    """The context of one step process (its inputs root is the job's local copy)."""
    process = load_v2_process(project, environment)
    stamp = committed_stamp(project)
    return kaggle_run(process, process.paths, stamp, (run_id, script))
