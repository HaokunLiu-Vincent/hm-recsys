"""The release's check that its features come from its checkpoints (v2-s6-m3; mlops_v2.md §8.4).

A pre-ranking table's record names the folders its dot and pair scores were computed from and the
model behind each (hmrec.ranking.trace). Before a release is published, the check `trace` holds:

    every shard's table         names the release's R6 and R12 checkpoints and the week's one R5 fit
    every shard's wide table    was made from that table (the sha256 of its record), and carries the
                                same sources
    the closed week's two       (a tick that closed a week) carry the checkpoints and the R5 fit of
    samples folders             the PREVIOUS release: the ones that week was predicted with

So a table left over from another checkpoint, or an R12 served from a wrong one, is refused before
the pointer moves. A week of the bootstrap has no trace (it was made before v2-s6-m3): its samples
are named by the manifest's training windows, by the sha256 of their records.

This module imports neither torch nor lightgbm.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path

from hmrec.paths import RecallDiagnosisPaths
from hmrec.r6_search.records import output_record
from hmrec.ranking.trace import MADE_FROM, R5, SOURCES, models_of, record_sha256
from hmrec.tick_v2.release import Check
from hmrec.tick_v2.settings import file_sha256
from hmrec.tick_v2.view import PREV, TickView

R5_FOLDER = "r5_factors"
TABLE, WIDE, SAMPLES = "table", "wide", "samples"


def models_behind(
    checkpoints: Mapping[str, Path], paths: RecallDiagnosisPaths, week: str
) -> dict[str, str]:
    """Source -> the sha256 of the model a week's features must come from.

    Args:
        checkpoints: Chain -> the checkpoint that predicts the week.
        paths: The work state that predicted it.
        week: The week (its one R5 fit is search/<week>/r5_factors).
    """
    models = {chain: file_sha256(file) for chain, file in checkpoints.items()}
    return {**models, R5: record_sha256(paths.search_week_dir(week) / R5_FOLDER)}


def shard_problems(paths: RecallDiagnosisPaths, shard: str, models: Mapping[str, str]) -> list[str]:
    """What is wrong with the trace of a shard's table and wide table."""
    table = paths.prerank_output_dir(shard, TABLE)
    wide = output_record(paths.ranking_output_dir(shard, WIDE))
    problems = []
    if models_of(output_record(table).get(SOURCES)) != models:
        problems.append(f"{shard}'s table")
    if wide.get(MADE_FROM) != record_sha256(table) or models_of(wide.get(SOURCES)) != models:
        problems.append(f"{shard}'s wide table")
    return problems


def previous_checkpoints(view: TickView) -> dict[str, Path]:
    """Chain -> the checkpoint that predicted the week this tick closed (the update's start)."""
    files = {}
    for chain, plan in view.settings.chains.items():
        state, relative = plan.start.split("/", 1)
        files[chain] = view.state(state).state_root / relative
    return files


def check_trace(view: TickView, shards: Sequence[str], checkpoints: Mapping[str, Path]) -> Check:
    """The check `trace` (see the module docstring).

    Args:
        view: The tick's view.
        shards: Every shard of the release.
        checkpoints: Chain -> the work state's checkpoint that predicts the tick's week.
    """
    own = models_behind(checkpoints, view.paths, view.tick.week)
    problems = [found for shard in shards for found in shard_problems(view.paths, shard, own)]
    closed = "none"
    if view.tick.previous_state:
        closed = view.settings.windows[view.tick.week][-1]
        before = models_behind(previous_checkpoints(view), view.state(PREV), closed)
        for folder in (
            view.paths.prerank_output_dir(closed, SAMPLES),
            view.paths.ranking_output_dir(closed, SAMPLES),
        ):
            if models_of(output_record(folder).get(SOURCES)) != before:
                problems.append(f"{closed}'s {folder.parent.parent.name} samples")
    named = ", ".join(f"{name} {sha256[:12]}" for name, sha256 in sorted(own.items()))
    detail = f"{len(shards)} shards name {named}; the closed week: {closed}; problems: {problems}"
    return Check("trace", not problems, detail)
