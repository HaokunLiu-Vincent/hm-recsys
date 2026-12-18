"""The tick's view of stage 5 m0's context, on an attempt's work state (docs/mlops_v2.md §4.2).

A tick calls the functions of stages 2-5 as stage 5's full-customer run (hmrec.kaggle) and its
buyers path (hmrec.final_test) call them: through m0's context (hmrec.final_test.context.
FinalTestRun), here on the attempt's work state, with

    - the tick's week as the one target, and its training window (the locks' rule);
    - every training week read from the state that holds it: the bootstrap state for the weeks of
      the bootstrap's window (V4, T1, T2, T3), the work state of the tick that closed the week for
      a later one (T4: the K tick's own, which c3-samples writes);
    - the chains continued from the checkpoint of the previous release's work state (or the
      bootstrap's on the state's first tick): one locked update on the closed week;
    - for the tick of the Kaggle week, a view of the fold manifest with K after T4 (K has no
      labels; configs/fold_manifest.yaml is not changed), as v2-s5-m2 made it;
    - in full-customer mode, for one shard, a view in which the shard is the week after the
      window's last week, with the tick's anchor and label end (shard_view), as v2-s5-m2 made a
      shard of K a week of its own. In buyers mode the shard is the tick's week itself.

The read states it adds have names of their own: "boot" (the bootstrap state), "prev" (the previous
release's work state). This module imports neither torch nor lightgbm.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import date

from hmrec.cloud_costs import load_v2_cloud_config
from hmrec.config import load_selection_rule
from hmrec.data.folds import Fold, FoldManifest, load_fold_manifest
from hmrec.final_test.context import FinalTestRun
from hmrec.final_test.eval_settings import load_eval_settings
from hmrec.final_test.settings import ChainPlan, FinalTestSettings, load_final_test_settings
from hmrec.paths import RecallDiagnosisPaths
from hmrec.preranking.context import other_paths
from hmrec.ranking.dcn_search_settings import load_dcn_search_settings
from hmrec.ranking.final_lock import read_lock
from hmrec.ranking.job import ranking_run
from hmrec.ranking.search_settings import load_search_settings
from hmrec.recall_diagnosis.context import V2Process
from hmrec.run_records import RunStamp
from hmrec.tick_v2.layout import SHARD_PHASE
from hmrec.tick_v2.settings import TickSettings

BOOT, PREV, RANKING = "boot", "prev", "ranking"
CHAINS = ("r6", "r12")
SEARCH_CONFIG = "configs/v2/ranking_search.yaml"
DCN_SEARCH_CONFIG = "configs/v2/ranking_dcnv2_search.yaml"
RANK_LOCK = "configs/v2/rank.lock.yaml"
KAGGLE_PHASE = "K"


@dataclass(frozen=True)
class TickWeek:
    """What the view needs to know of one tick.

    Attributes:
        week: The week the tick predicts ("T4", "K").
        anchor: Its anchor.
        milestone: The job's milestone (v2-s6-m1 or v2-s6-m2).
        work_state: The attempt's work state ("states/<pipeline>-<yyyymmdd>-a<n>").
        bootstrap_state: The bootstrap state ("states/<pipeline>-boot").
        previous_state: The previous release's work state, or "" on the state's first tick.
        week_states: For each training week, the read state that holds its samples and its wide
            table ("boot", or "prev"/"own" for a week the pipeline built).
    """

    week: str
    anchor: date
    milestone: str
    work_state: str
    bootstrap_state: str
    previous_state: str
    week_states: Mapping[str, str]


@dataclass(frozen=True)
class TickView(FinalTestRun):
    """m0's context on a tick's work state (see the module docstring).

    Attributes:
        tick: The tick.
    """

    tick: TickWeek

    def prerank_samples_paths(self, week: str) -> RecallDiagnosisPaths:
        """Where a training week's pre-ranker samples are."""
        return self.week_state(week)

    def ranking_week_paths(self, week: str) -> RecallDiagnosisPaths:
        """Where a training week's wide table and ranker samples are."""
        return self.week_state(week)

    def week_state(self, week: str) -> RecallDiagnosisPaths:
        """The state that holds a training week's samples and wide table.

        Raises:
            ValueError: For a week outside the tick's window.
        """
        name = self.tick.week_states.get(week)
        if name is None:
            raise ValueError(f"{week} is not a training week of the tick of {self.tick.week}")
        return self.paths if name == "own" else self.state(name)


def with_week_after(manifest: FoldManifest, last: str, fold: Fold) -> FoldManifest:
    """The manifest's folds up to and including `last`, then `fold` (a view; the file is unchanged).

    Raises:
        ValueError: If `fold` does not start after `last`'s label week.
    """
    names = list(manifest.names)
    kept = manifest.folds[: names.index(last) + 1]
    if fold.anchor <= kept[-1].label_end:
        raise ValueError(f"{fold.name} ({fold.anchor}) does not follow {last}")
    return FoldManifest(folds=(*kept, fold))


def tick_manifest(settings: TickSettings, manifest: FoldManifest, week: str) -> FoldManifest:
    """The fold manifest the tick of `week` sees: as it is, or with K after the last T week (T4).

    Raises:
        ValueError: If the week is neither in the manifest nor a week of the config with a label
            end, or the manifest holds no T week.
    """
    if week in manifest.names:
        return manifest
    entry = settings.weeks[week]
    if entry.label_end is None:
        raise ValueError(f"{week} is not in the fold manifest and has no label end in the config")
    t_weeks = [fold.name for fold in manifest.folds if fold.phase == "T"]
    if not t_weeks:
        raise ValueError("the fold manifest holds no T week")
    fold = Fold(week, KAGGLE_PHASE, entry.anchor, entry.label_end)
    return with_week_after(manifest, t_weeks[-1], fold)


def shard_view(view: TickView, shard: str, phase: str) -> TickView:
    """The view of one shard (see the module docstring).

    The view itself when the "shard" is a week of the view's manifest: the tick's week in buyers
    mode, or a week the exact check of §7 builds in buyers mode.

    Args:
        view: The tick's view.
        shard: The shard ("S01"), or a week of the manifest.
        phase: The phase a shard has in its view (configs/v2/tick.yaml, shard_phase).
    """
    if shard in view.manifest.names:
        return view
    week = view.manifest.get(view.tick.week)
    window = view.settings.windows[view.tick.week]
    fold = Fold(shard, phase, week.anchor, week.label_end)
    stage3 = replace(view.m0.stage3, manifest=with_week_after(view.manifest, window[-1], fold))
    return replace(view, m0=replace(view.m0, stage3=stage3))


def is_full_shard(view: TickView, shard: str) -> bool:
    """True if `shard` is a full-customer shard in the view (its phase is SHARD_PHASE)."""
    return shard in view.manifest.names and view.manifest.get(shard).phase == SHARD_PHASE


def chain_week(view: TickView, chain: str) -> str:
    """The week whose name the work state's checkpoint that predicts the tick's week has.

    The update's week (the closed week) after an update; the window's last week on the state's
    first tick, whose checkpoint is the bootstrap's copy.
    """
    plan = view.settings.chains[chain]
    return plan.update_weeks[-1] if plan.update_weeks else view.settings.windows[view.tick.week][-1]


def chain_location(view: TickView, chain: str) -> str:
    """The checkpoint that predicts the tick's week, as "own/chains/<chain>/<w>/<w>.pt"."""
    week = chain_week(view, chain)
    return f"own/chains/{chain}/{week}/{week}.pt"


def chain_plans(tick: TickWeek, window: tuple[str, ...]) -> dict[str, ChainPlan]:
    """Where each chain starts, and its update (docs/mlops_v2.md §9.4).

    A tick at week W closes the window's last week C. It updates the checkpoint that predicts C
    (the one after the window's second-to-last week, in the previous release's work state) on
    C's purchases; the result predicts W. The state's first tick updates nothing: the bootstrap's
    checkpoint after the window's last week already predicts W, and c4 copies it.
    """
    plans = {}
    for chain in CHAINS:
        if tick.previous_state:
            before = window[-2]
            plans[chain] = ChainPlan(
                f"{PREV}/chains/{chain}/{before}/{before}.pt", window[-1], (window[-1],)
            )
        else:
            last = window[-1]
            plans[chain] = ChainPlan(f"{BOOT}/chains/{chain}/{last}/{last}.pt", tick.week, ())
    return plans


def tick_settings_view(
    m0: FinalTestSettings, tick: TickWeek, window: tuple[str, ...]
) -> FinalTestSettings:
    """m0's settings for the tick (see the module docstring)."""
    read_states = {**m0.read_states, BOOT: tick.bootstrap_state, "own": tick.work_state}
    if tick.previous_state:
        read_states[PREV] = tick.previous_state
    return replace(
        m0,
        milestone=tick.milestone,
        state=tick.work_state,
        read_states=read_states,
        rehearsal_week="",
        targets=(tick.week,),
        windows={tick.week: window},
        chains=chain_plans(tick, window),
    )


def tick_view(
    process: V2Process,
    paths: RecallDiagnosisPaths,
    settings: TickSettings,
    tick: TickWeek,
    ids: tuple[RunStamp, str, str],
) -> TickView:
    """The context of a task or a step on the work state `paths` (ids: the commit, run, script).

    Raises:
        ValueError: If `paths` is not the work state, or a lock or a source changed.
    """
    stamp, run_id, script = ids
    root = paths.project_root
    if paths.state_root != paths.other_state_root(tick.work_state):
        raise ValueError(f"the tick works on {tick.work_state}, not on {paths.state_root}")
    manifest = tick_manifest(settings, load_fold_manifest(paths.fold_manifest_file), tick.week)
    m0 = load_final_test_settings(
        paths.final_test_config_file, load_fold_manifest(paths.fold_manifest_file), root
    )
    window = window_of(manifest, tick.week)
    final = tick_settings_view(m0, tick, window)
    rule = load_selection_rule(paths.selection_rule_file)
    stage4 = ranking_run(
        process, other_paths(paths, final.read_states[RANKING]), stamp, (run_id, script)
    )
    stage3 = replace(stage4.stage3, manifest=manifest)
    return TickView(
        paths=paths,
        m0=replace(stage4, stage3=stage3),
        settings=final,
        evaluation=load_eval_settings(paths.final_eval_config_file),
        search=load_search_settings(root / SEARCH_CONFIG),
        phase_b=load_dcn_search_settings(root / DCN_SEARCH_CONFIG, root, rule),
        lock=read_lock(root, root / RANK_LOCK),
        rule=rule,
        prices=load_v2_cloud_config(paths.v2_cloud_config_file),
        tick=tick,
    )


def window_of(manifest: FoldManifest, week: str) -> tuple[str, ...]:
    """The locks' training rule: the four weeks before `week` in the manifest.

    Raises:
        ValueError: If fewer than four weeks come before it.
    """
    names = list(manifest.names)
    position = names.index(week)
    if position < 4:
        raise ValueError(f"{week} has fewer than four weeks before it")
    return tuple(names[position - 4 : position])
