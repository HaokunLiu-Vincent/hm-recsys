"""v2-s6-m5's smoke beside m3's: what only the files in the bucket can say (torch side).

docs/mlops_v2.md §14.4. v2-s6-m5 adds two checks of a chain's checkpoint to the tick and changes
nothing that a tick computes, so its smoke is m3's smoke run again from its own images: the same
customers and the same two ticks. The control is m3's smoke. Most of the two is compared on the
laptop, from the records of the states (hmrec.drills.judge_smoke); the part repeat-smoke compares
what no record holds. It runs on m5's smoke after its K tick and writes acceptance_repeat-smoke.csv
of that state:

    rule       each chain's update on T4 has m3's parent and m3's rows, and every tensor of the
               updated model equals m3's; every checkpoint of the two ticks names the week the tick
               expects of it, and its release's check `chains` says the same. The file is loaded
               with torch here, while the tick reads its metadata without it
               (hmrec.checkpoint_metadata): two readings of one field
    reported   for each week C's tensors, DCNv2's scores, and both arms' Top-12 of every customer;
               and the same of m3's own repeat of K (configs/v2/tick.yaml, repeat_k: the copy's tick
               against the first one), which says what a second training of a week changes anyway

m5 has no section of its own in configs/v2/tick.yaml's acceptance: its rows and their rules are
configs/v2/drills_m5.yaml's (smoke). This module reads no label. It loads torch, never lightgbm.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import polars as pl
import torch

from hmrec.csv_records import read_rows
from hmrec.data.folds import FoldManifest
from hmrec.r6_search.records import verified_folder
from hmrec.tick_v2.chain_weeks import WEEK_FIELD, checkpoint_file, says_week
from hmrec.tick_v2.compare import Outcome, acceptance_row, closed_attempt, dcn_report
from hmrec.tick_v2.compare_chains import R6, R12, tensors_report
from hmrec.tick_v2.compare_k import ARTICLE, QUERY
from hmrec.tick_v2.compare_repeat import Repeat, shards_of, top12_measured, update_rows
from hmrec.tick_v2.layout import PipelineState, release_id, state_root_of
from hmrec.tick_v2.publish import RELEASE_CHECKS_TABLE
from hmrec.tick_v2.release import CHECK_COLUMNS
from hmrec.tick_v2.settings import TickSettings
from hmrec.tick_v2.view import tick_manifest, window_of

PART = "repeat-smoke"
SMOKE_KEY = "smoke_checks"  # m5's smoke in configs/v2/tick.yaml, states
OWN_WEEK = "own_week"  # the rows of the week a file names
M3S_REPEAT = "m3's repeat of K"
DCN_MODEL = "final_test/dcn_model/{week}/model.pt"
DCN_SCORES = "final_test/dcn_scores/{week}"
SCORE = "score"


@dataclass(frozen=True)
class SameWeek:
    """Two ticks of one week.

    Attributes:
        name: The rows' name in the table: "T4", "K", or M3S_REPEAT.
        week: The week the two ticks predict.
        release: The id of the first tick's release.
        ticks: Their work states and the shards both have.
    """

    name: str
    week: str
    release: str
    ticks: Repeat


def same_week(
    settings: TickSettings, name: str, states: tuple[PipelineState, PipelineState], anchor: date
) -> SameWeek:
    """The closed ticks of two pipeline states at one anchor.

    Raises:
        ValueError: If a state has no closed tick there, or the two ticks have other shards.
    """
    mine, theirs = (closed_attempt(settings, state, anchor) for state in states)
    shards = shards_of(mine.work_root)
    if shards != shards_of(theirs.work_root):
        raise ValueError(f"{name}: the two ticks have other shards")
    against = f"{settings.state_folder}/{theirs.work_root.name}"
    ticks = Repeat(mine.work_root, theirs.work_root, against, shards, settings.buyers_view_readers)
    release = release_id(anchor, mine.attempt)
    return SameWeek(name, settings.week_at(anchor).name, release, ticks)


def weeks_of(settings: TickSettings, state: PipelineState) -> tuple[SameWeek, SameWeek, SameWeek]:
    """T4 and K of m5's smoke, each against m3's smoke, and m3's own repeat of K.

    Raises:
        ValueError: If the job's state is not m5's smoke, or R12's deterministic setting is off
            (without it two updates need not have equal tensors).
    """
    (own,) = [one.name for one in settings.states.values() if one.key == SMOKE_KEY]
    if state.root.name != own:
        raise ValueError(f"{PART} runs on the state {own}, not on {state.root.name}")
    if not settings.r12_deterministic:
        raise ValueError(f"{PART} compares two ticks of the deterministic setting, which is off")
    first, copy = (
        PipelineState(state_root_of(state.root, f"{settings.state_folder}/{name}"))
        for name in (settings.raw["repeat_k"]["first"], settings.raw["repeat_k"]["copy"])
    )
    t4, k = settings.replay_anchors
    return (
        same_week(settings, "T4", (state, first), t4),
        same_week(settings, "K", (state, first), k),
        same_week(settings, M3S_REPEAT, (copy, first), k),
    )


def week_in_file(chain: str, file: Path) -> str:
    """The week a checkpoint names, read with torch; "" if it names none."""
    loaded = torch.load(file, map_location="cpu", weights_only=True)
    return str(loaded["metadata"].get(WEEK_FIELD[chain], ""))


def own_week_rows(
    settings: TickSettings, manifest: FoldManifest, state: PipelineState, week: SameWeek
) -> list[dict[str, str]]:
    """The rule: a tick's two checkpoints name the expected week, and so does the release's check.

    Args:
        settings: configs/v2/tick.yaml.
        manifest: configs/fold_manifest.yaml.
        state: m5's smoke.
        week: One of its two ticks.
    """
    expected = window_of(tick_manifest(settings, manifest, week.week), week.week)[-1]
    (check,) = [
        row
        for row in read_rows(state.results / RELEASE_CHECKS_TABLE, CHECK_COLUMNS)
        if (row["release"], row["check"]) == (week.release, "chains")
    ]
    rows = []
    for chain in (R12, R6):
        named = week_in_file(chain, checkpoint_file(week.ticks.mine, chain, expected))
        said = says_week(chain, named, expected)
        outcome = Outcome(named == expected and said in check["detail"],
                          f"with torch: {said}; the check: {check['detail']}")  # fmt: skip
        pair = (f"chains/{chain}/{expected}: the week the file names",
                f"the check chains of {week.release}")  # fmt: skip
        rows.append(acceptance_row(PART, OWN_WEEK, pair, "the expected week, twice", outcome))
    return rows


def trained_rows(week: SameWeek, orders: Sequence[str]) -> list[dict[str, str]]:
    """Reported: C's tensors, DCNv2's scores and both arms' Top-12, over every customer."""
    ticks = week.ticks
    models = [root / DCN_MODEL.format(week=week.week) for root in (ticks.mine, ticks.theirs)]
    for model in models:
        verified_folder(model.parent)
    pairs = [ticks.frames(DCN_SCORES, shard, [QUERY, ARTICLE, SCORE]) for shard in ticks.shards]
    mine, theirs = (pl.concat(frames) for frames in zip(*pairs, strict=True))
    measured = [
        ("C: the tensors", tensors_report(models[0], models[1])),
        ("DCNv2's scores, every shard", dcn_report(mine, theirs)),
        *((f"top12-{order}, every customer", top12_measured(ticks, order)) for order in orders),
    ]
    return [acceptance_row(PART, week.name, (compared, ticks.against), "reported", text)
            for compared, text in measured]  # fmt: skip


def smoke_rows(
    settings: TickSettings, manifest: FoldManifest, state: PipelineState, orders: Sequence[str]
) -> list[dict[str, str]]:
    """The rows of acceptance_repeat-smoke.csv (see the module docstring).

    Args:
        settings: configs/v2/tick.yaml.
        manifest: configs/fold_manifest.yaml.
        state: m5's smoke (the job's state).
        orders: The served arms' orders (acceptance_m2.served_orders).
    """
    weeks = weeks_of(settings, state)
    t4, k, _ = weeks
    rows = [row for chain in (R12, R6) for row in update_rows(k.ticks, chain, PART)]
    rows += [row for week in (t4, k) for row in own_week_rows(settings, manifest, state, week)]
    return rows + [row for week in weeks for row in trained_rows(week, orders)]
