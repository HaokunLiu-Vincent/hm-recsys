"""The judge of drill 10 (v2-s6-m5; docs/mlops_v2.md §15.7): a chain's file names another week.

R12's update of T4 was replaced by the file it started from, and every record names that file. The
tick must stop at the first task that asks the file, and nothing may be computed from it.

The open half of a tick starts only after the whole close half succeeded, so in a run the task that
stops is c4-chain-r12 (it is skipped by its record, but it asks the file first), and no task of the
open half has a job. The same check at the start of a shard is shown by one o5-shard task that runs
as a job of its own.
"""

from collections.abc import Collection
from fnmatch import fnmatchcase

from hmrec.drills.case import (
    K_WORK,
    POINTER,
    Case,
    Outcome,
    incidents_row,
    lines_row,
    read_record,
    read_table,
    run_failed,
    untouched_row,
)
from hmrec.drills.evidence import FAILED_RUN, OPENED, THE_RUN, seconds
from hmrec.drills.preview import guard_answer
from hmrec.drills.settings import ScanCheckpoint

CHAIN_TASK, SHARD_UNIT, PUBLISH = "c4-chain-r12", "o5-shard-s01", "o8-publish"
CLOSED = "T4"  # the week the K tick closes: the one the file must name
OPEN_HALF = ("o1-base", "o2-prerank", "o3-lgb", "o4-dcn", "o4-ready", "o5-shard", "o6-dcn",
             "o7-decide", PUBLISH)  # fmt: skip
TICKS_TABLE = "results/ticks.csv"  # guard's row of the run is appended to it
SHOWN = 200  # characters of an error message in a measured text
# What a run or a job adds to a pipeline state, by kind: the records of its tries and jobs.
RECORDS_OF_TRIES = {
    "job records": "jobs/*.json",
    "rows of tries": "results/tasks/*.csv",
    "start records": "weeks/*/a1/.started/*.json",
    "failed records": "weeks/*/a1/.failed/*.json",
}


def refusal_of(checkpoint: ScanCheckpoint) -> str:
    """What the check says of the drill's file (hmrec.tick_v2.chain_weeks)."""
    return (f"r12's checkpoint chains/r12/{CLOSED}/{CLOSED}.pt names the week {checkpoint.after}, "
            f"and the tick expects {CLOSED}")  # fmt: skip


def failed_tries(case: Case, unit: str) -> list[str]:
    """The error of every failed try of a unit that the drill's runs and jobs made."""
    folder = case.path(f"{case.attempt_folder}/.failed")
    return [read_record(path)["error"] for path in sorted(folder.glob(f"{unit}.*.json"))]


def refused_try(case: Case, unit: str) -> tuple[str, bool]:
    """A unit's one failed try, as text, and whether its record names the chain and both weeks."""
    stale = case.drill.raw["stale"]
    (checkpoint,) = [one for one in case.settings.scan.checkpoints
                     if one.predicts == stale["predicts"]]  # fmt: skip
    errors = failed_tries(case, unit)
    said = f"{unit}: {len(errors)} failed try, {[error[:SHOWN] for error in errors]}"
    return said, len(errors) == 1 and errors[0].startswith(refusal_of(checkpoint))


def stopped(case: Case) -> Outcome:
    """The run ended at the chain's task, whose record says why."""
    status, failed = run_failed(case, "run-1")
    published = [row["job_id"] for row in case.tasks_of("run-1") if row["task"] == PUBLISH]
    said, named = refused_try(case, CHAIN_TASK)
    return Outcome(f"the run {status}; failed tasks: {failed}; jobs of {PUBLISH}: "
                   f"{[job for job in published if job]}; {said}",
                   (status, failed) == ("FAILED", [CHAIN_TASK]) and not any(published)
                   and named)  # fmt: skip


def nothing_published(case: Case) -> Outcome:
    """No object of a K release, and the pointer is the copy's."""
    control = case.settings.control
    before, after = case.listing("before"), case.listing("after")
    release = [key for key in after if key.startswith(f"releases/{control.release}/")]
    names = read_record(case.path(POINTER))["release"]
    same = before[POINTER] == after.get(POINTER)
    return Outcome(f"objects below releases/{control.release}/: {release}; the pointer names "
                   f"{names} and is the same object: {same}",
                   not release and same and names == control.previous)  # fmt: skip


def new_keys(case: Case, suffix: str = "") -> list[str]:
    """The objects that a state has after the drill and did not have before."""
    return sorted(set(case.listing("after", suffix)) - set(case.listing("before", suffix)))


def nothing_computed(case: Case) -> Outcome:
    """No task of the open half ran, and the run left records of its tries only."""
    ran = sorted({row["task"] for row in case.tasks_of("run-1") if row["job_id"]})
    opened = [task for task in ran if task in OPEN_HALF]
    data = [f"{suffix.removeprefix('-')}: {key}" for suffix in (K_WORK, "-boot")
            for key in new_keys(case, suffix)]  # fmt: skip
    records = new_keys(case)
    kinds = {name: [key for key in records if fnmatchcase(key, pattern)]
             for name, pattern in RECORDS_OF_TRIES.items()}  # fmt: skip
    known: Collection[str] = {key for keys in kinds.values() for key in keys}
    others = [key for key in records if key not in known]
    counted = ", ".join(f"{len(keys)} {name}" for name, keys in kinds.items())
    return Outcome(f"tasks with a job: {ran}; of the open half: {opened}; new objects of the work "
                   f"state and the bootstrap: {data}; of the pipeline state: {counted}, others: "
                   f"{others}", not opened and not data and not others)  # fmt: skip


def shard_alone(case: Case) -> Outcome:
    """One shard's task, on its own, stops at the same check before its first step."""
    said, named = refused_try(case, SHARD_UNIT)
    # The copy holds the rows of the T4 tick, too: its own shard S01 was finished long ago.
    tries = [row for row in case.unit_rows()
             if (row["anchor"], row["unit"]) == (case.anchor, SHARD_UNIT)]  # fmt: skip
    took = [f"{row['status']} after {row['seconds']} s" for row in tries]
    return Outcome(f"{said}; tries: {took}",
                   named and [row["status"] for row in tries] == ["failed"])  # fmt: skip


def lines(case: Case) -> Outcome:
    """One line of the run's task and one of the shard's, each with the note, and no other."""
    outcome = lines_row(case, ("step_failed", "step_failed"))
    units = [row["unit"] for row in case.alerts() if row["kind"] != FAILED_RUN]
    return Outcome(f"{outcome.measured}; of {units}",
                   outcome.passed is True and units == [CHAIN_TASK, SHARD_UNIT])  # fmt: skip


def incidents(case: Case) -> Outcome:
    """The run's line opened an incident of 'a tick stopped', and the failed run one of its own."""
    outcome = incidents_row(case, ("step_failed", FAILED_RUN))
    opened = [row["unit"] for row in case.alerts()
              if (row["kind"], row["incident"]) == ("step_failed", OPENED)]  # fmt: skip
    joined = [f"{row['unit']}: {row['incident']}" for row in case.alerts()
              if row["kind"] == "step_failed"]  # fmt: skip
    return Outcome(f"{outcome.measured}; {joined}",
                   outcome.passed is True and CHAIN_TASK in opened)  # fmt: skip


def cost(case: Case) -> Outcome:
    """The minutes and the USD of the run up to its stop, the run's fee with them."""
    run = case.run("run-1")[THE_RUN]
    minutes = (seconds(run["ended_at_utc"]) - seconds(run["started_at_utc"])).total_seconds() / 60
    mine = {row["job_id"] for row in case.tasks_of("run-1") if row["job_id"]} | {run["run"]}
    jobs = [row for row in read_table(case.tables / "jobs.csv") if row["job_id"] in mine]
    usd = sum(float(row["cost_usd"]) for row in jobs)
    return Outcome(f"{minutes:.1f} minutes, {len(jobs) - 1} jobs, {usd:.4f} USD with the run's fee",
                   None)  # fmt: skip


def stopped_by_check(case: Case) -> dict[str, Outcome]:
    """Drill 10: the parent's file under the update's name stops the tick."""
    answer = guard_answer(case.tick, case.name, case.path(""), case.settings.images)
    return {
        "stopped": stopped(case),
        "nothing_published": nothing_published(case),
        "nothing_computed": nothing_computed(case),
        "shard_alone": shard_alone(case),
        "untouched": untouched_row(case, grown=(TICKS_TABLE,)),
        "lines": lines(case),
        "incidents": incidents(case),
        "guard_after": Outcome(
            f"guard: {answer.plan.decision()}, {len(answer.finished)} units finished; so a resumed "
            "run stops at the same check. The runbook (docs/mlops_v2.md §12.7): find what wrote "
            "the file, then supersede the attempt, a person's decision; the next run opens the "
            "next attempt and updates both chains again", None),
        "cost": cost(case),
    }  # fmt: skip
