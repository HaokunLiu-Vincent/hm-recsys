"""The judges of the drills that move the pointer (v2-s6-m4): 5 and 7."""

import hashlib
from collections.abc import Collection, Sequence
from datetime import datetime

from hmrec.bucket_listing import ListedObject
from hmrec.drills.case import (
    POINTER,
    Case,
    Outcome,
    incidents_row,
    lines_row,
    read_record,
    read_table,
    run_failed,
)
from hmrec.drills.copies import LEFT_OUT, WRITTEN
from hmrec.drills.evidence import THE_RUN, last_part, seconds
from hmrec.drills.settings import STATES
from hmrec.drills.watch import NO_RELEASE, NOT_ASKED

M2_RECORDS = "v2_s6_m2/state_records/s6m2-pipeline"  # below results/
LOAD_FAILED = "prediction_set_load_failed"
OPENING_ROWS = ("load_failed", "load_failed_incident", "no_pointer", "first_answer")
ROLLED_BACK = "rollback"
SECOND_ATTEMPT = "-20200923-a2"
CHAIN_UNITS = {"r12": "c4-chain-r12", "r6": "c4-chain-r6"}
DIGESTS = "state_digests.csv"
DIGEST_COLUMNS = ("recorded_at_utc", "state", "when", "objects", "size_bytes", "sha256")


# ---------------------------------------------------------------- drill 5


def switch_times(rows: Sequence[dict[str, str]]) -> list[tuple[str, str]]:
    """(the release, when it was first named) each time the answers' release changed."""
    found: list[tuple[str, str]] = []
    for row in rows:
        if row["release"] and (not found or found[-1][0] != row["release"]):
            found.append((row["release"], row["asked_at_utc"]))
    return found


def moment(text: str) -> datetime:
    """A time with its zone."""
    return datetime.fromisoformat(text)


def alike(values: Collection[object]) -> str:
    """What the distinct values of several readings say: all equal, or how many there are.

    Drill 7's committed table still words it "1 different" for one distinct value.
    """
    return "all equal" if len(values) == 1 else f"{len(values)} distinct values"


def started_without_a_pointer(case: Case) -> dict[str, Outcome]:
    """Drill 5's start: the service on a state it cannot load from, then the pointer is written."""
    asked = read_table(case.tables / f"opening_{case.name}.csv")
    if asked[0]["route"] == NOT_ASKED:
        return dict.fromkeys(OPENING_ROWS, Outcome(f"not provoked: {asked[0]['said']}", None))
    (pointer,) = read_table(case.tables / f"pointer_written_{case.name}.csv")
    written = seconds(pointer["written_at_utc"])
    lines = [row for row in case.alerts() if row["kind"] == LOAD_FAILED]
    noted = [row for row in lines if row["note"] == case.tick.drill_note(case.name)]
    late = [row["line_at_utc"] for row in lines if seconds(row["line_at_utc"]) > written]
    before = [row for row in asked if seconds(row["asked_at_utc"]) < written]
    own = [row for row in before if (row["http_status"], row["said"]) == ("503", NO_RELEASE)]
    right = [row for row in asked if row["http_status"] == "200"]
    routes = {row["route"] for row in asked}
    first = (moment(right[0]["asked_at_utc"]) - written).total_seconds() if right else None
    return {
        "load_failed": Outcome(
            f"{len(lines)} line(s) at {[row['line_at_utc'][:19] for row in lines]}, {len(noted)} "
            f"with the note; the pointer was written at {pointer['written_at_utc']}, lines after "
            f"it: {late}", bool(lines) and len(noted) == len(lines) and not late),
        "load_failed_incident": incidents_row(case, (LOAD_FAILED,)),
        "no_pointer": Outcome(
            f"{len(before)} questions before the write, {len(own)} of them 503 "
            f"({NO_RELEASE!r}); 200 in the end: {sorted({row['route'] for row in right})}",
            bool(before) and len(own) == len(before) and len(routes) == 2
            and {row["route"] for row in right} == routes),
        "first_answer": Outcome("no HTTP 200 came" if first is None else
                                f"{first:.1f} s from the pointer's write to the first 200", None),
    }  # fmt: skip


def rollback_and_forward(case: Case) -> dict[str, Outcome]:
    """Drill 5: the start, two moves of the pointer, and what the drill service answered."""
    newest, older = "2020-09-23-a1", "2020-09-16-a1"
    moves = [row for row in case.table("pointer_moves.csv") if row["by"] == ROLLED_BACK]
    began = read_record(case.results_root / M2_RECORDS / POINTER)
    ended = read_record(case.path(POINTER))
    fields = ("release", "state", "manifest_sha256")
    asked = read_table(case.tables / f"watch_{case.name}.csv")
    named = switch_times(asked)
    rules = case.settings.watch
    planned = rules.poll_seconds + rules.planned_load_seconds
    followed = [(moment(at) - moment(move["moved_at_utc"])).total_seconds()
                for move, (_, at) in zip(moves, named[1:], strict=False)]  # fmt: skip
    failed = [row for row in asked if row["http_status"] != "200"]
    wrong = [row["detail"] for row in asked if row["right"] != "True"]
    previews = [row for row in read_table(case.tables / "drill_preview.csv")
                if row["state"] == case.name]  # fmt: skip
    answers = {(row["decision"], row["anchor"], row["attempt"], row["previous_release"])
               for row in previews}  # fmt: skip
    pointers = {row["what"]: row["sha256"]
                for row in read_table(case.tables / f"drill_copy_{case.name}.csv")
                if row["key"] == POINTER}  # fmt: skip
    live = read_table(case.tables / "live_service.csv")
    same = {tuple(value for name, value in row.items() if name not in ("when", "recorded_at_utc"))
            for row in live}  # fmt: skip
    span = (moment(asked[-1]["asked_at_utc"]) - moment(asked[0]["asked_at_utc"])).total_seconds()
    shares = [float(row["share"]) for row in read_table(case.tables / f"memory_{case.name}.csv")]
    return {
        **started_without_a_pointer(case),
        "moves": Outcome(f"{[(row['release'], row['moved_at_utc'][:19]) for row in moves]}",
                         [row["release"] for row in moves] == [older, newest]),
        "pointer": Outcome(f"sha256 of the source's pointer and of the written one: {pointers}; it "
                           f"began and ended at {[began[name] for name in fields]} and "
                           f"{[ended[name] for name in fields]}",
                           set(pointers) == {LEFT_OUT, WRITTEN} and len(set(pointers.values())) == 1
                           and all(began[name] == ended[name] for name in fields)),
        "follows": Outcome(f"seconds from the move to the first answer: {followed}; planned "
                           f"{planned:g}, the limit {rules.follow_seconds:g}",
                           len(followed) == 2
                           and all(0 <= gap <= rules.follow_seconds for gap in followed)),
        "no_failure": Outcome(f"{len(asked)} questions, {len(failed)} without HTTP 200",
                              bool(asked) and not failed),
        "right_lists": Outcome(f"{len(wrong)} answers were not the named release's: {wrong[:5]}",
                               bool(asked) and not wrong),
        "switches": Outcome(f"{[release for release, _ in named]}",
                            [release for release, _ in named] == [newest, older, newest]),
        "next_tick": Outcome(f"guard's answers at {[row['when'] for row in previews]}: "
                             f"{sorted(answers)}", len(previews) >= 3 and len(answers) == 1),
        "live": Outcome(f"{len(live)} readings ({[row['when'] for row in live]}), "
                        f"{alike(same)}", len(live) >= 2 and len(same) == 1),
        "rate": Outcome(f"{(len(asked) - 1) / span:.2f} questions a second over {span:.0f} s",
                        None),
        "memory": Outcome(f"highest share of the service's memory, a minute: {max(shares):.3f}; "
                          f"{len(shares)} minutes read" if shares else "no value was read", None),
    }  # fmt: skip


# ---------------------------------------------------------------- drill 7


def digest_row(state: str, when: str, objects: dict[str, ListedObject], recorded_at: str
               ) -> dict[str, str]:  # fmt: skip
    """A whole listing as one row: its objects, bytes, and the sha256 of its sorted lines."""
    lines = [f"{key},{one.size_bytes},{one.md5},{one.crc32c}\n" for key, one in objects.items()]
    content = "".join(sorted(lines)).encode("utf-8")
    return {"recorded_at_utc": recorded_at, "state": state, "when": when,
            "objects": str(len(objects)),
            "size_bytes": str(sum(one.size_bytes for one in objects.values())),
            "sha256": hashlib.sha256(content).hexdigest()}  # fmt: skip


def withdrawn_release(case: Case) -> dict[str, Outcome]:
    """Drill 7: a withdrawn release, and the two chains made again from the release before it."""
    control = case.settings.control
    mark = read_record(case.path(f"releases/{control.release}/withdrawn.json"))
    pointer = read_record(case.path(POINTER))["release"]
    tick = [row for row in case.table("ticks.csv") if row["anchor"] == case.anchor][-1]
    run = case.run("chains")
    status, failed = run_failed(case, "chains")
    rows = [row for row in case.unit_rows() if row["run"] == run[THE_RUN]["run"]]
    units = sorted((row["unit"], row["status"]) for row in rows)
    before = read_record(case.path(f"releases/{control.previous}/manifest.json"))["chains"]
    parents, recorded = {}, {}
    for chain, unit in CHAIN_UNITS.items():
        parents[chain] = read_record(case.path(f"chains/{chain}/T4.json", SECOND_ATTEMPT))[
            "parent_sha256"]  # fmt: skip
        reads = read_table(case.path(f"results/label_access_chain_{chain}.csv", SECOND_ATTEMPT))
        made = read_table(case.path(f"results/chain_{chain}.csv", SECOND_ATTEMPT))
        recorded[unit] = ([row["week"] for row in reads],
                          moment(f"{reads[0]['recorded_at']}+00:00")
                          < moment(made[0]["finished_at_utc"]))  # fmt: skip
    remade = case.table("acceptance_remade-chains.csv")
    judged = [row for row in remade if row["passed"] != "reported"]
    broken = [row["compared"] for row in judged if row["passed"] != "yes"]
    digests = [row for row in read_table(case.tables / DIGESTS)
               if row["state"] == f"{STATES}/{control.k_work}"]  # fmt: skip
    same = {(row["objects"], row["size_bytes"], row["sha256"]) for row in digests}
    work_state = last_part(tick["work_state"])
    return {
        "withdrawn": Outcome(f"reason: {mark['reason']!r}; the pointer names {pointer}",
                             bool(mark["reason"]) and pointer == control.previous),
        "attempt": Outcome(f"{tick['decision']}, work state {tick['work_state']}",
                           "opened attempt 2" in tick["decision"]
                           and work_state == f"{case.name}{SECOND_ATTEMPT}"),
        "only_chains": Outcome(f"the run {status}, failed {failed}; units: {units}",
                               status == "SUCCEEDED" and units == [
                                   ("c1-ingest", "done"), ("c4-chain-r12", "done"),
                                   ("c4-chain-r6", "done")]),
        "parents": Outcome(f"{({chain: sha[:12] for chain, sha in parents.items()})}; the "
                           f"{control.previous} release's "
                           f"{({chain: before[chain]['sha256'][:12] for chain in parents})}",
                           all(before[chain]["sha256"] == sha for chain, sha in parents.items())),
        "remade": Outcome(f"{len(judged)} judged rows, not passed: {broken}",
                          bool(judged) and not broken),
        "recorded_first": Outcome(f"weeks read, recorded before the checkpoint: {recorded}",
                                  all(weeks == ["T4"] and first
                                      for weeks, first in recorded.values())),
        "untouched": Outcome(f"{len(digests)} listings of the smoke's K work state, "
                             f"{alike(same)}", len(digests) >= 2 and len(same) == 1),
        "lines": lines_row(case, ()),
    }  # fmt: skip
