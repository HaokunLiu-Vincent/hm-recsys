"""guard's answer on a drill state, on this machine, before anything is paid for (v2-s6-m4).

A copied attempt continues only if guard, run by the images that opened it, finds it open and finds
its finished tasks. guard's decision is a function of the state's records and of the tick's config
alone (hmrec.tick_v2.guard.decide), so it is made here on the downloaded records of the drill's
pipeline state, in a temporary copy: guard writes the record of an attempt it opens.

The same answer is the plan of a drill that runs ONE task of the tick as a job of its own (drills 3,
4, 6 and 9a): guard's plan, encoded as the pipeline would hand it to the task. The task then does
what it does inside a run.

This module reads no bucket. It imports only the standard library, the drills' settings and the
tick's plain modules.
"""

import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from hmrec.drills.settings import Images
from hmrec.tick_v2.guard import RunIdentity, TickPlan, decide, encode_plan, previous_release
from hmrec.tick_v2.layout import PipelineState
from hmrec.tick_v2.records import utc_now
from hmrec.tick_v2.settings import TickSettings

PREVIEW_COLUMNS = (
    "written_at_utc",
    "state",
    "when",
    "decision",
    "anchor",
    "week",
    "attempt",
    "work_state",
    "previous_release",
    "finished_units",
    "shards_to_run",
)


@dataclass(frozen=True)
class Preview:
    """guard's answer on a state.

    Attributes:
        state: The pipeline state's name.
        plan: guard's plan.
        previous: The release the tick would continue from ("" for the bootstrap or no tick).
        finished: The units of the attempt whose record exists.
    """

    state: str
    plan: TickPlan
    previous: str
    finished: tuple[str, ...]

    def encoded(self) -> str:
        """The plan as a task's --plan argument."""
        return encode_plan(self.plan)

    def row(self, when: str) -> dict[str, str]:
        """A row of PREVIEW_COLUMNS; `when` says at which point of the drill it was asked."""
        plain = self.plan.plain()
        return {
            "written_at_utc": utc_now(),
            "state": self.state,
            "when": when,
            "decision": self.plan.decision(),
            "anchor": plain["anchor"],
            "week": self.plan.week,
            "attempt": str(self.plan.attempt),
            "work_state": self.plan.work_state,
            "previous_release": self.previous,
            "finished_units": " ".join(self.finished),
            "shards_to_run": " ".join(self.plan.shards),
        }


def identity_of(images: Images, run: str) -> RunIdentity:
    """The identity of a run of the drills' images."""
    return RunIdentity(run, images.commit, images.pipeline, images.gpu)


def finished_units(state: PipelineState, plan: TickPlan) -> tuple[str, ...]:
    """The units of the plan's attempt that are finished (their task.json exists), sorted."""
    if plan.anchor is None:
        return ()
    folder = state.attempt_dir(plan.anchor, plan.attempt)
    return tuple(sorted(path.parent.name for path in folder.glob("*/task.json")))


def guard_answer(
    settings: TickSettings, name: str, records: Path, images: Images, run: str = "preview"
) -> Preview:
    """Guard's answer on a state whose downloaded records are in `records`.

    Args:
        settings: configs/v2/tick.yaml.
        name: The pipeline state's name.
        records: Its downloaded records (its JSON and CSV files, at their keys). Not changed.
        images: The images the run would use.
        run: The run guard would write into a new attempt's record.

    Raises:
        FileNotFoundError: If the folder does not exist.
        ValueError: If guard refuses (an open attempt of other code).
    """
    if not records.is_dir():
        raise FileNotFoundError(f"no downloaded records of {name}")
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder) / settings.state_folder / name
        shutil.copytree(records, root)
        state = PipelineState(root)
        plan = decide(settings, name, state, identity_of(images, run))
        previous = "" if plan.anchor is None else previous_release(state, plan.anchor) or ""
        return Preview(name, plan, previous, finished_units(state, plan))


def task_command(
    preview: Preview, task: str, images: Images, extra: Mapping[str, str]
) -> list[str]:
    """The command of ONE task of the tick as a job of its own, on guard's plan.

    Args:
        preview: guard's answer on the drill's state.
        task: The task ("o8-publish", "c2-evaluate", "o5-shard").
        images: The drills' images.
        extra: More options of scripts/v2_tick.py, e.g. {"--served": "blend"}, {"--shard": "S01"}.

    Raises:
        ValueError: If guard would open a new attempt or has nothing to do: the drill's task
            belongs to the copied attempt.
    """
    if preview.plan.anchor is None or preview.plan.opened:
        raise ValueError(f"{preview.state}: guard says {preview.plan.decision()!r}; the task "
                         "belongs to an attempt that is open")  # fmt: skip
    command = ["python", "scripts/v2_tick.py", "--task", task, "--plan", preview.encoded(),
               "--pipeline-digest", images.pipeline, "--gpu-digest", images.gpu]  # fmt: skip
    for option, value in extra.items():
        command.extend((option, value))
    return command
