"""No task computes from a chain checkpoint that names another week (docs/mlops_v2.md §8.5).

A made-up tick of both kinds, with checkpoints by the chains' own savers:

    the first tick (T4)    the bootstrap's checkpoint after T3 is copied; no update
    a later tick (K)       the parent is the previous tick's checkpoint after T3; the update on T4

What a checkpoint is used for is replaced by a recorder, so each test sees whether anything would
have been computed. The refusal at o8-publish with every record agreeing is in
test_tick_v2_degraded.py.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from test_tick_v2_job import args_of, smoke_context
from tick_v2_example import (
    IDENTITY,
    MANIFEST,
    SETTINGS,
    SMOKE,
    T4,
    K,
    checkpoint_bytes,
    commit,
    finish_unit,
    pipeline_state,
    state_paths,
    tick_and_publish,
)

from hmrec.paths import RecallDiagnosisPaths, get_paths
from hmrec.recall_diagnosis.context import V2Process
from hmrec.tick_v2 import job, job_tasks, shards_torch, steps_torch
from hmrec.tick_v2.chain_weeks import (
    CheckpointWeekError,
    checkpoint_file,
    named_week,
    require_finished,
    week_problem,
)
from hmrec.tick_v2.guard import TickPlan, decide, encode_plan
from hmrec.tick_v2.job import run_task
from hmrec.tick_v2.layout import PipelineState
from hmrec.tick_v2.publish import check_chains
from hmrec.tick_v2.records import read_json, task_rows
from hmrec.tick_v2.view import TickView, TickWeek, chain_plans, tick_manifest, window_of

CHAINS = ("r6", "r12")


@dataclass(frozen=True)
class Tick:
    """A made-up tick: its view and the paths of its work state and of where its chains start."""

    view: TickView
    work: RecallDiagnosisPaths
    start: RecallDiagnosisPaths

    def put(self, paths: RecallDiagnosisPaths, chain: str, name: str, names: str, **fields: Any
            ) -> Path:  # fmt: skip
        """Commit chains/<chain>/<name>/<name>.pt, a checkpoint that names the week `names`."""
        files = {f"{name}.pt": checkpoint_bytes(chain, names)}
        return commit(paths.chain_model_dir(chain, name), files, fields) / f"{name}.pt"


def made_tick(tmp_path: Path, week: str) -> Tick:
    """The view of the tick at T4 (a state's first) or at K, on empty states."""
    window = window_of(tick_manifest(SETTINGS, MANIFEST, week), week)
    work = state_paths(tmp_path, f"work-{week.lower()}")
    start = state_paths(tmp_path, "boot" if week == "T4" else "previous")
    previous = "" if week == "T4" else "states/previous"
    tick = TickWeek(week, T4 if week == "T4" else K, "v2-s6-m5", "states/work", "states/boot",
                    previous, {})  # fmt: skip
    view = SimpleNamespace(
        tick=tick, paths=work, base=SimpleNamespace(num_threads=1),
        settings=SimpleNamespace(windows={week: window}, chains=chain_plans(tick, window)),
        state=lambda name: {"boot": start, "prev": start}[name],
    )  # fmt: skip
    return Tick(cast(TickView, view), work, start)


def never(name: str) -> Callable[..., Any]:
    """Stands in for what would compute from the checkpoint; it must not be reached."""

    def computed(*_: Any, **__: Any) -> Any:
        raise AssertionError(f"{name} computed from a refused checkpoint")

    return computed


# ---------------------------------------------------------------- the file and its words


@pytest.mark.parametrize("chain", CHAINS)
def test_a_checkpoint_is_asked_for_the_week_of_its_update(tmp_path: Path, chain: str) -> None:
    file = checkpoint_file(tmp_path, chain, "T4")
    file.parent.mkdir(parents=True)
    file.write_bytes(checkpoint_bytes(chain, "T3"))
    assert named_week(chain, file) == "T3"
    assert week_problem(chain, file, "T3") == ""
    assert week_problem(chain, file, "T4") == (
        f"{chain}'s checkpoint chains/{chain}/T4/T4.pt names the week T3, and the tick expects T4"
    )
    # A base model: no weekly update wrote it, so nothing says which week it has seen last.
    file.write_bytes(checkpoint_bytes(chain, ""))
    assert week_problem(chain, file, "T4") == (
        f"{chain}'s checkpoint chains/{chain}/T4/T4.pt names no week (no weekly update wrote it), "
        "and the tick expects T4"
    )
    file.unlink()
    with pytest.raises(FileNotFoundError, match=rf"^{chain}'s checkpoint chains/{chain}/T4/T4\.pt"):
        named_week(chain, file)


# ---------------------------------------------------------------- c4-chain-*


@pytest.mark.parametrize("chain", CHAINS)
def test_the_first_ticks_copy_is_refused_before_it_is_made(tmp_path: Path, chain: str) -> None:
    right = made_tick(tmp_path / "right", "T4")
    right.put(right.start, chain, "T3", "T3", predicts="T4")
    copy = steps_torch.chain_step(right.view, chain, True, True)
    assert copy == checkpoint_file(right.work.state_root, chain, "T3") and copy.exists()
    for names in ("T2", ""):  # one update behind, and a base model
        tick = made_tick(tmp_path / f"wrong-{names}", "T4")
        tick.put(tick.start, chain, "T3", names, predicts="T4")  # its record says nothing wrong
        with pytest.raises(CheckpointWeekError, match="and the tick expects T3"):
            steps_torch.chain_step(tick.view, chain, True, True)
        assert not (tick.work.state_root / "chains").exists()


@pytest.mark.parametrize("chain", CHAINS)
def test_an_update_does_not_start_from_a_parent_of_another_week(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, chain: str
) -> None:
    tick = made_tick(tmp_path, "K")
    tick.put(tick.start, chain, "T3", "T2", predicts="T4")
    monkeypatch.setattr(steps_torch, "run_t_chain", never("the update"))
    with pytest.raises(CheckpointWeekError, match=f"chains/{chain}/T3/T3.pt names the week T2, "
                                                  "and the tick expects T3"):  # fmt: skip
        steps_torch.chain_step(tick.view, chain, False, True)


@pytest.mark.parametrize("chain", CHAINS)
@pytest.mark.parametrize("names", ["T4", "T3", ""])
def test_the_checkpoint_after_an_update_names_the_closed_week(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, chain: str, names: str
) -> None:
    # The update's file, or the file an earlier try left: either stands at chains/<chain>/T4.
    tick = made_tick(tmp_path, "K")
    tick.put(tick.start, chain, "T3", "T3", predicts="T4")

    def update(*_: Any) -> None:
        tick.put(tick.work, chain, "T4", names, predicts="K")

    monkeypatch.setattr(steps_torch, "run_t_chain", update)
    if names == "T4":
        assert steps_torch.chain_step(tick.view, chain, False, True).name == "T4.pt"
        return
    with pytest.raises(CheckpointWeekError, match="and the tick expects T4"):
        steps_torch.chain_step(tick.view, chain, False, True)


def statuses(state: PipelineState, unit: str) -> list[str]:
    """The statuses of a unit's rows, sorted (each try's row is a file of its own)."""
    return sorted(row["status"] for row in task_rows(state.results) if row["unit"] == unit)


def finished_chain(tmp_path: Path, week: str, chain: str, names: str) -> tuple[str, Path]:
    """A smoke state whose chain task of the tick is finished; (the plan's text, task.json)."""
    state = pipeline_state(tmp_path, SMOKE)
    if week == "K":
        tick_and_publish(tmp_path, SETTINGS, SMOKE)
    plan: TickPlan = decide(SETTINGS, SMOKE, state, IDENTITY)
    assert plan.week == week and plan.anchor is not None
    expected = "T4" if week == "K" else "T3"
    commit(state_paths(tmp_path, plan.work_state).chain_model_dir(chain, expected),
           {f"{expected}.pt": checkpoint_bytes(chain, names)}, {"predicts": week})  # fmt: skip
    finish_unit(state, plan, f"c4-chain-{chain}")
    return encode_plan(plan), state.task_file(plan.anchor, plan.attempt, f"c4-chain-{chain}")


@pytest.mark.parametrize(("week", "expected"), [("T4", "T3"), ("K", "T4")])
@pytest.mark.parametrize("chain", CHAINS)
def test_a_finished_chain_task_is_skipped_only_if_its_file_names_the_week(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    week: str, expected: str, chain: str,
) -> None:  # fmt: skip
    plan, record = finished_chain(tmp_path, week, chain, expected)
    context = smoke_context(tmp_path)
    monkeypatch.setattr(job, "task_context", lambda *_: context)
    assert run_task(get_paths(), {}, args_of(f"c4-chain-{chain}", plan), Path("s")) == 0
    assert statuses(context.state, f"c4-chain-{chain}") == ["done", "skipped"] and record.exists()
    assert "hmrec_alert" not in capsys.readouterr().out


@pytest.mark.parametrize("chain", CHAINS)
def test_a_finished_chain_task_with_a_stale_file_fails_like_any_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], chain: str
) -> None:
    # Drill 10's case: the parent's file stands under the update's name, and the task is finished.
    plan, record = finished_chain(tmp_path, "K", chain, "T3")
    before, context = record.read_bytes(), smoke_context(tmp_path)
    monkeypatch.setattr(job, "task_context", lambda *_: context)
    capsys.readouterr()
    with pytest.raises(CheckpointWeekError):
        run_task(get_paths(), {}, args_of(f"c4-chain-{chain}", plan), Path("s"))
    message = (f"{chain}'s checkpoint chains/{chain}/T4/T4.pt names the week T3, and the tick "
               "expects T4: nothing is computed from it")  # fmt: skip
    failed = read_json(context.state.failed_file(K, 1, f"c4-chain-{chain}", f"c4-chain-{chain}-7"))
    assert (failed["error_type"], failed["error"]) == ("CheckpointWeekError", message)
    (line,) = [json.loads(text) for text in capsys.readouterr().out.splitlines()
               if "hmrec_alert" in text]  # fmt: skip
    assert line["hmrec_alert"] == "step_failed" and message in line["message"]
    assert statuses(context.state, f"c4-chain-{chain}") == ["done", "failed"]
    assert record.read_bytes() == before  # the task's record stays as it was


def test_the_other_tasks_check_nothing_before_a_skip(tmp_path: Path) -> None:
    context = smoke_context(tmp_path)
    plan = decide(SETTINGS, SMOKE, context.state, IDENTITY)
    for task in ("c1-ingest", "c3-samples", "o3-lgb", "o5-shard", "o8-publish"):
        assert job.finished_check(context, args_of(task), plan) is None
    assert job.finished_check(context, args_of("c4-chain-r6"), plan) is not None


def test_the_check_before_a_skip_and_the_steps_expect_the_same_week(tmp_path: Path) -> None:
    # The skip's check has no view: it takes the week from the config and the fold manifest.
    for week, expected in (("T4", "T3"), ("K", "T4")):
        tick = made_tick(tmp_path / week, week)
        tick.put(tick.work, "r12", expected, expected)
        steps_torch.require_own(tick.view, "r12")
        require_finished(SETTINGS, MANIFEST, (tick.work.state_root, week), "r12")


# ---------------------------------------------------------------- o5-shard


@pytest.mark.parametrize("stale", CHAINS)
def test_a_shard_stops_before_its_first_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stale: str
) -> None:
    tick = made_tick(tmp_path, "K")
    for chain in CHAINS:
        tick.put(tick.work, chain, "T4", "T3" if chain == stale else "T4")
    monkeypatch.setattr(job_tasks, "run_steps_in_processes", never("a step"))
    context = SimpleNamespace(project=get_paths(), process=cast(V2Process, None))
    with pytest.raises(CheckpointWeekError, match=f"{stale}'s checkpoint"):
        job_tasks.shard(cast(Any, context), tick.view, args_of("o5-shard"), cast(Any, None),
                        cast(Any, None), Path("s"))  # fmt: skip


@pytest.mark.parametrize("names", ["T3", ""])
def test_a_step_stops_before_it_opens_the_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, names: str
) -> None:
    # Each step is a process of its own, so each asks the file again: both modes, both chains.
    tick = made_tick(tmp_path, "K")
    for chain in CHAINS:
        tick.put(tick.work, chain, "T4", names)
    for module, name in ((shards_torch, "located"), (steps_torch, "run_candidate_step"),
                         (steps_torch, "run_week_step")):  # fmt: skip
        monkeypatch.setattr(module, name, never(name))
    # The two views of a shard: neither step is done yet.
    frozen = SimpleNamespace(base=SimpleNamespace(num_threads=1), settings=None)
    monkeypatch.setattr(shards_torch, "candidates_view", lambda *_: frozen)
    monkeypatch.setattr(shards_torch, "require_week", lambda *_: None)
    monkeypatch.setattr(shards_torch, "step_is_done", lambda *_: False)
    prerank = SimpleNamespace(paths=state_paths(tmp_path, "work-k"))
    monkeypatch.setattr(shards_torch, "week_view", lambda *_: (None, prerank))
    steps: list[Callable[[], None]] = [
        lambda: shards_torch.r6_vectors_step(tick.view, "S01"),
        lambda: shards_torch.full_week_step(tick.view, "S01", "r12_vectors"),
        lambda: steps_torch.candidates_step(tick.view, "K", "r6v2_vectors"),
        lambda: steps_torch.week_step(tick.view, "K", "r12_vectors"),
    ]
    for step in steps:
        with pytest.raises(CheckpointWeekError, match="and the tick expects T4"):
            step()


def test_a_step_that_opens_no_checkpoint_asks_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tick, ran = made_tick(tmp_path, "K"), []  # the work state holds no checkpoint at all
    monkeypatch.setattr(
        steps_torch, "run_candidate_step", lambda view, week, step: ran.append(step)
    )
    monkeypatch.setattr(steps_torch, "run_week_step", lambda view, week, step: ran.append(step))
    steps_torch.candidates_step(tick.view, "K", "r1_popularity")
    steps_torch.week_step(tick.view, "K", "table")
    assert ran == ["r1_popularity", "table"]


# ---------------------------------------------------------------- the release check


def later_tick(tmp_path: Path, r6: str, r12: str) -> Tick:
    """The K tick's checkpoints with records that agree with everything; the files name r6, r12."""
    tick = made_tick(tmp_path, "K")
    for chain, names in (("r6", r6), ("r12", r12)):
        parent = tick.put(tick.start, chain, "T3", "T3", predicts="T4")
        sha256 = str(read_json(parent.parent.with_name("T3.json"))["files"]["T3.pt"])
        tick.put(tick.work, chain, "T4", names, predicts="K", parent_sha256=sha256)
    return tick


def test_the_row_of_a_release_says_which_week_each_file_names(tmp_path: Path) -> None:
    check = check_chains(later_tick(tmp_path / "right", "T4", "T4").view)
    assert (check.name, check.passed) == ("chains", True)
    assert check.detail == (
        "r6's file names T4, expected T4; r12's file names T4, expected T4; problems: []"
    )
    for r6, r12, stale in (("T4", "T3", "r12"), ("T3", "T4", "r6"), ("T4", "", "r12")):
        tick = later_tick(tmp_path / f"{r6}-{r12}", r6, r12)
        check = check_chains(tick.view)
        assert not check.passed
        named = {"r6": r6, "r12": r12}[stale] or "no week"
        assert f"{stale}'s file names {named}, expected T4" in check.detail
        assert f"{stale}'s checkpoint chains/{stale}/T4/T4.pt names" in check.detail
