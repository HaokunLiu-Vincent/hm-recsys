"""The walk of R12's repeats, their contexts and what each variant's state starts from (part C3)."""

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from r12_repeats_example import SETTINGS, repeat_run

from hmrec.csv_records import append_rows
from hmrec.kept_weeks import repeats_inputs
from hmrec.kept_weeks.records import finish_part
from hmrec.kept_weeks.repeats_context import RepeatRun
from hmrec.kept_weeks.repeats_job import (
    REFUSED,
    TRAINED,
    UPDATE_COLUMNS,
    part_steps,
    runnable,
    start_part,
)
from hmrec.ranking.context import RankingRun
from hmrec.v2_runtime import V2Runtime

UPDATED = ("today1", "today2", "today3", "det1", "det2")


def write_updates(run: RepeatRun, outcomes: dict[str, str]) -> None:
    """The updates' rows: variant -> trained or refused."""
    for name, outcome in outcomes.items():
        row = dict.fromkeys(UPDATE_COLUMNS, "") | {"variant": name, "outcome": outcome}
        append_rows(run.table_file(f"update_{name}"), UPDATE_COLUMNS, [row])


def on_machine(run: RepeatRun, machine: str, device: str) -> RepeatRun:
    """The run on another machine."""
    fields = {**vars(run.own.runtime), "machine_type": machine, "device": device}
    runtime = cast(V2Runtime, SimpleNamespace(**fields))
    own = SimpleNamespace(**{**vars(run.own), "runtime": runtime})
    return replace(run, own=cast(RankingRun, own))


def test_the_parts_run_in_order_and_two_side_by_side() -> None:
    order: Sequence[tuple[set[str], tuple[str, ...]]] = [
        (set(), ("control-week",)),
        ({"control-week"}, ("control-dcn",)),
        ({"control-week", "control-dcn"}, ("control-check",)),
        ({"control-week", "control-dcn", "control-check"}, ("updates",)),
    ]
    for finished, expected in order:
        assert runnable(SETTINGS, finished) == expected
    done = {"control-week", "control-dcn", "control-check", "updates"}
    assert runnable(SETTINGS, done) == ("weeks-a", "weeks-b")
    assert runnable(SETTINGS, {*done, "weeks-a"}) == ("weeks-b",)
    assert runnable(SETTINGS, {*done, "weeks-a", "weeks-b"}) == ("dcn",)
    assert runnable(SETTINGS, {*done, "weeks-a", "weeks-b", "dcn"}) == ("evaluate",)


def test_a_part_starts_only_in_its_turn_and_on_its_machine(tmp_path: Path) -> None:
    run = repeat_run(tmp_path)
    cpu, gpu = on_machine(run, "c4-highcpu-16", "cpu"), on_machine(run, "n1-standard-8", "cuda")
    assert start_part(cpu, "control-week").name == "control-week"
    with pytest.raises(ValueError, match="control-week runs on c4-highcpu-16"):
        start_part(gpu, "control-week")
    with pytest.raises(ValueError, match="updates is not runnable now"):
        start_part(gpu, "updates")
    finish_part(run.own, "control-week")
    assert start_part(gpu, "control-dcn").variants == ("kept",)
    # A finished part does not run again.
    with pytest.raises(ValueError, match="control-week is not runnable now"):
        start_part(cpu, "control-week")


def test_the_steps_of_a_part(tmp_path: Path) -> None:
    run = repeat_run(tmp_path)
    week = ["inputs", "r12_vectors", "table", "panel", "wide", "lgb_scores"]
    assert part_steps(run, SETTINGS.part("control-week")) == [("kept", step) for step in week]
    assert part_steps(run, SETTINGS.part("control-check")) == [("kept", "check")]
    expected = [*((name, "update") for name in UPDATED), ("updates", "tensors")]
    assert part_steps(run, SETTINGS.part("updates")) == expected
    write_updates(run, dict.fromkeys(UPDATED, TRAINED))
    steps = part_steps(run, SETTINGS.part("weeks-b"))
    assert steps == [(name, step) for name in ("today3", "det1") for step in week]


def test_a_refused_update_leaves_its_week_out(tmp_path: Path) -> None:
    run = repeat_run(tmp_path)
    write_updates(run, {**dict.fromkeys(UPDATED, TRAINED), "det1": REFUSED, "det2": REFUSED})
    assert {name for name, _ in part_steps(run, SETTINGS.part("weeks-b"))} == {"today3"}
    scored = [name for name, step in part_steps(run, SETTINGS.part("dcn")) if step == "top12"]
    assert scored == ["today1", "today2", "today3"]


# ---------------------------------------------------------------- the contexts


def test_a_variants_view_writes_its_own_state_and_reads_the_frozen_ones(tmp_path: Path) -> None:
    run = repeat_run(tmp_path)
    view = run.views["det1"]
    assert view.settings.state == "states/s6m3-r12-det1"
    assert view.settings.windows == {"V4": ("F4", "V1", "V2", "V3")}
    # V4 is an ordinary week: its checkpoint is the variant's own, its candidates part C's.
    assert not view.is_rehearsal_week("V4")
    assert view.candidates_paths("V4").state_root.name == "s2m3-candidates"
    assert run.record_folder("prerank/V4/table").parts[-5:] == (
        "states", "s5m0-test", "prerank", "V4", "table")  # fmt: skip


def test_only_the_control_starts_from_the_kept_checkpoint(tmp_path: Path) -> None:
    run = repeat_run(tmp_path)
    record = [("states/s5m0-test", "prerank/V4/r4_source"),
              ("states/s5m0-test", "prerank/V4/lookups")]  # fmt: skip
    kept = ("states/s4m0-ranking", "chains/r12/V3")
    entries = {
        name: [(entry.state, entry.path) for entry in repeats_inputs.copied_entries(run, name)]
        for name in SETTINGS.variants
    }
    assert entries.pop("kept") == [*record, kept]
    assert all(found == record for found in entries.values())
