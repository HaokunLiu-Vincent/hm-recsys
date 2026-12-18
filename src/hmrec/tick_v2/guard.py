"""guard: which tick a run makes, from the pipeline's state alone (docs/mlops_v2.md §6.3, §6.4).

No task asks a clock: the scheduler only starts a run, and guard takes the anchor from the state.

    the anchor   the first anchor of the state (configs/v2/tick.yaml) whose tick is not done.
                 An opening tick is done when its release exists and is not withdrawn; a
                 close-only tick when every close task of an attempt that is not superseded has
                 its record. With every anchor done, the run has "nothing to do" and writes
                 nothing.
    the attempt  the latest attempt at that anchor if it is still open (a rerun resumes it:
                 its finished tasks skip); a new one (n + 1) when there is none or the latest is
                 closed: published, refused (refused.json), withdrawn, or superseded
                 (superseded.json, hmrec.tick_v2.supersede: a person's decision when new code
                 replaces an open attempt; docs/mlops_v2.md §6.3, 2026-12-18). A new attempt
                 starts from nothing of the earlier ones: it has a work state of its own, and no
                 output of a superseded attempt is ever read again.
    the code     an attempt is continued only with the commit and the two image digests it was
                 opened with (consistency check 1 of docs/mlops_v2.md §8.3).
    the shards   the shards whose o6-dcn record is missing, so a finished shard costs no job.

This module imports only the standard library and the tick's own plain modules.
"""

import base64
import json
import re
from dataclasses import dataclass
from datetime import date
from typing import Any

from hmrec.tick_v2.layout import PipelineState, release_attempt, release_id
from hmrec.tick_v2.records import read_json, utc_now, write_new_json
from hmrec.tick_v2.settings import CLOSE_TASKS, TickSettings

OPEN, CLOSE_ONLY = "open", "close-only"
REFUSED_FILE, WITHDRAWN_FILE = "refused.json", "withdrawn.json"
SUPERSEDED_FILE = "superseded.json"
FIRST_TASKS = ("c1-ingest", *CLOSE_TASKS)


@dataclass(frozen=True)
class RunIdentity:
    """What a run is made of.

    Attributes:
        run: The pipeline run's number ({{$.pipeline_job_uuid}}).
        git_commit: The commit of the images.
        pipeline_digest: The pipeline image's digest.
        gpu_digest: The GPU image's digest.
    """

    run: str
    git_commit: str
    pipeline_digest: str
    gpu_digest: str


@dataclass(frozen=True)
class TickPlan:
    """guard's answer.

    Attributes:
        anchor: The tick's anchor (None: nothing to do).
        week: The week it predicts ("T4", "K").
        attempt: The attempt's number.
        kind: "open" or "close-only".
        work_state: The attempt's work state ("states/<pipeline>-<yyyymmdd>-a<n>").
        first: True for the state's first anchor (its close half has nothing to close).
        shards: The shards still to run (empty for a close-only tick).
        opened: True if this run opened the attempt; False if it continues an open one.
    """

    anchor: date | None
    week: str
    attempt: int
    kind: str
    work_state: str
    first: bool
    shards: tuple[str, ...]
    opened: bool = False

    def decision(self) -> str:
        """Guard's decision in words: nothing to do, or the attempt it opened or continues."""
        if self.anchor is None:
            return "nothing to do"
        verb = "opened" if self.opened else "continues"
        return f"{self.kind}: {verb} attempt {self.attempt}"

    def plain(self) -> dict[str, Any]:
        """The plan as JSON fields (the pipeline passes it to every task)."""
        return {
            "anchor": "" if self.anchor is None else self.anchor.isoformat(),
            "week": self.week,
            "attempt": self.attempt,
            "kind": self.kind,
            "work_state": self.work_state,
            "first": self.first,
            "shards": list(self.shards),
            "opened": self.opened,
        }


NOTHING = TickPlan(None, "", 0, "", "", False, ())


# How the plan travels as a task's argument. Vertex AI's custom-job component puts a task's
# arguments into the JSON of the job's request without escaping them, so an argument that holds a
# double quote makes the request unreadable: T4's first run (v2-s6-m1) failed so at c1-ingest,
# before any task ran. The plan's JSON is therefore passed as base64url, which holds only
# A-Z, a-z, 0-9, "-", "_" and "=".
PLAN_ARGUMENT = re.compile(r"^[A-Za-z0-9_=-]*$")


def encode_plan(plan: TickPlan) -> str:
    """The plan as one task argument: base64url of its JSON (sorted keys, no spaces)."""
    text = json.dumps(plan.plain(), sort_keys=True, separators=(",", ":"))
    return base64.urlsafe_b64encode(text.encode("utf-8")).decode("ascii")


def decode_plan(argument: str) -> TickPlan:
    """The plan from its task argument (encode_plan).

    Raises:
        ValueError: If the argument holds a character base64url does not use.
    """
    if not PLAN_ARGUMENT.fullmatch(argument):
        raise ValueError("a plan argument is base64url (encode_plan)")
    return plan_of(json.loads(base64.urlsafe_b64decode(argument.encode("ascii"))))


def plan_of(fields: dict[str, Any]) -> TickPlan:
    """A plan from its JSON fields (TickPlan.plain)."""
    anchor = str(fields["anchor"])
    return TickPlan(
        anchor=date.fromisoformat(anchor) if anchor else None,
        week=str(fields["week"]),
        attempt=int(fields["attempt"]),
        kind=str(fields["kind"]),
        work_state=str(fields["work_state"]),
        first=bool(fields["first"]),
        shards=tuple(str(shard) for shard in fields["shards"]),
        opened=bool(fields.get("opened", False)),
    )


def withdrawn(state: PipelineState, release: str) -> bool:
    """True if the release was withdrawn (m2's withdraw writes the file)."""
    return (state.release_dir(release) / WITHDRAWN_FILE).exists()


def superseded(state: PipelineState, anchor: date, attempt: int) -> bool:
    """True if the attempt was superseded (its superseded.json exists)."""
    return (state.attempt_dir(anchor, attempt) / SUPERSEDED_FILE).exists()


def attempt_closed(state: PipelineState, anchor: date, attempt: int, kind: str) -> bool:
    """True if the attempt is closed: superseded, published, refused or withdrawn, or done."""
    if superseded(state, anchor, attempt):
        return True
    if kind == CLOSE_ONLY:
        return all(state.task_file(anchor, attempt, task).exists() for task in FIRST_TASKS)
    release = release_id(anchor, attempt)
    if state.manifest_file(release).exists():
        return True
    return (state.attempt_dir(anchor, attempt) / REFUSED_FILE).exists()


def tick_done(state: PipelineState, anchor: date, kind: str) -> bool:
    """True if the tick at this anchor is done (see the module docstring)."""
    for attempt in state.attempts(anchor):
        if superseded(state, anchor, attempt):
            continue  # closed, but its tick is not done: the next attempt makes it again
        if kind == CLOSE_ONLY and attempt_closed(state, anchor, attempt, kind):
            return True
        release = release_id(anchor, attempt)
        if state.manifest_file(release).exists() and not withdrawn(state, release):
            return True
    return False


def next_anchor(settings: TickSettings, name: str, state: PipelineState) -> date | None:
    """The first anchor of the state whose tick is not done; None if every one is."""
    for anchor in settings.anchors_of(name):
        kind = CLOSE_ONLY if settings.is_close_only(name, anchor) else OPEN
        if not tick_done(state, anchor, kind):
            return anchor
    return None


def require_same_code(record: dict[str, Any], identity: RunIdentity) -> None:
    """An open attempt continues only with the code it was opened with.

    Raises:
        ValueError: Naming what differs.
    """
    opened = (record["git_commit"], record["pipeline_digest"], record["gpu_digest"])
    now = (identity.git_commit, identity.pipeline_digest, identity.gpu_digest)
    if opened != now:
        raise ValueError(
            f"attempt {record['attempt']} at {record['anchor']} was opened with "
            f"{opened} and continues only with it, not {now}"
        )


def open_attempt(state: PipelineState, fields: dict[str, Any]) -> None:
    """Write the new attempt's record, once."""
    write_new_json(
        state.attempt_file(date.fromisoformat(fields["anchor"]), fields["attempt"]),
        {**fields, "opened_at_utc": utc_now()},
    )


def decide(
    settings: TickSettings, name: str, state: PipelineState, identity: RunIdentity
) -> TickPlan:
    """The tick this run makes; a new attempt's record is written here (see the docstring).

    Raises:
        ValueError: If an open attempt was opened with other code.
    """
    anchor = next_anchor(settings, name, state)
    if anchor is None:
        return NOTHING
    week = settings.week_at(anchor).name
    kind = CLOSE_ONLY if settings.is_close_only(name, anchor) else OPEN
    attempts = state.attempts(anchor)
    latest = attempts[-1] if attempts else 0
    if latest and not attempt_closed(state, anchor, latest, kind):
        attempt = latest
        require_same_code(read_json(state.attempt_file(anchor, attempt)), identity)
    else:
        attempt = latest + 1
    work_state = settings.names(name).work_key(anchor, attempt)
    first = anchor == settings.anchors_of(name)[0]
    if attempt != latest:
        open_attempt(
            state,
            {
                "anchor": anchor.isoformat(),
                "week": week,
                "attempt": attempt,
                "kind": kind,
                "mode": settings.state(name).mode,
                "work_state": work_state,
                "opened_by_run": identity.run,
                "git_commit": identity.git_commit,
                "pipeline_digest": identity.pipeline_digest,
                "gpu_digest": identity.gpu_digest,
            },
        )
    shards: tuple[str, ...] = ()
    if kind == OPEN:
        shards = tuple(
            shard
            for shard in settings.shards_of(name, week)
            if not state.task_file(anchor, attempt, f"o6-dcn-{shard.lower()}").exists()
        )
    return TickPlan(anchor, week, attempt, kind, work_state, first, shards, attempt != latest)


def previous_release(state: PipelineState, anchor: date) -> str | None:
    """The latest release before the anchor that is not withdrawn (None: the bootstrap's)."""
    earlier = [
        release
        for release in state.releases()
        if date.fromisoformat(release[:10]) < anchor and not withdrawn(state, release)
    ]
    return earlier[-1] if earlier else None


def release_work_state(state: PipelineState, release: str) -> str:
    """The work state a release's files lie in ("states/<pipeline>-<yyyymmdd>-a<n>").

    It is read from the record of the release's attempt (weeks/<anchor>/a<n>/attempt.json,
    written once by guard), which names it; the release's manifest names the release's files
    and checkpoints, not the work state (docs/mlops_v2.md §8.1). The K tick of v2-s6-m1 stopped
    reading it from the manifest.

    Raises:
        ValueError: If the release id is not "<yyyy-mm-dd>-a<n>".
    """
    anchor, attempt = release_attempt(release)
    return str(read_json(state.attempt_file(anchor, attempt))["work_state"])
