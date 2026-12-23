"""CLI for what the drills of stage 6 showed (v2-s6-m4, m5; docs/mlops_v2.md §15; hmrec.drills).

It runs on the laptop, on answers that infra/operate.sh read and saved to files OUTSIDE the
repository, and writes the tables of the milestone's folder of results/ from which a drill is judged
(m5's smoke is judged the same way, as the drill "smoke"):

    spec DRILL TRY RUN --mine F --smoke F     the spec compiled for a run (v2-pipeline-compile)
                                              against the control's (v2-pipeline-spec): appended to
                                              spec_differences.csv; exit 1 on an unknown difference
    listing STATE WHEN --listing F            a state's objects (v2-state-objects) as
                                              listing_<state>.<when>.csv, written once
    digest STATE WHEN --listing F             the same as one row of state_digests.csv
    run DRILL TRY RUN --description F         a run (v2-pipeline-describe ... json): runs.csv
    alerts DRILL TRY --entries F --incidents F [--service NAME]
                                              its alert lines (v2-log-entries) and incidents
                                              (v2-incidents json): alerts_<state>.csv, written once
    live WHEN --pointer F --health F          the live service's pointer and health answer
    memory DRILL TRY --points F               the drill service's memory (service-metric)
    opening DRILL TRY [--not-created TEXT]    drill 5's start: asks the drill service, created on a
                                              state without a pointer, until it answers 200; with
                                              --not-created it records why there was no such start
    pointer DRILL TRY --times F               when the pointer was written after that start
                                              (v2-state-times): pointer_written_<state>.csv, once
    watch DRILL TRY --newest F --older F      drill 5's main series of questions, while the pointer
                                              moves twice; asks through infra/operate.sh v2-ask
    reached DRILL TRY --platform F --service F --messages F
                                              the series beside the requests that the platform's log
                                              and the service's own lines hold in the same time
                                              (v2-log-entries): reached_<state>.csv, written once
    folders smoke 1                           every kind of folder of the smoke's two ticks against
                                              the control's: folders_<state>.csv, written once
    judge DRILL TRY                           the drill's rows: acceptance_<state>.csv, written
                                              once; exit 1 if a row does not pass

A table that is written once accepts the same rows again and refuses any other.

Nothing here reads a label. No table holds a customer id or a private name of the project.
"""

import argparse
import csv
import hashlib
import json
import logging
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hmrec.bucket_listing import ListedObject, objects_below, write_listing_record
from hmrec.cloud_costs import V2_JOB_COLUMNS
from hmrec.csv_records import append_row, append_rows, read_rows
from hmrec.drills.case import (
    NO,
    POINTER,
    ROW_COLUMNS,
    Case,
    listing_name,
    read_record,
    read_table,
)
from hmrec.drills.copies import COPY_RECORD_COLUMNS, WRITTEN
from hmrec.drills.evidence import (
    ALERT_COLUMNS,
    RUN_COLUMNS,
    alert_rows,
    read_incidents,
    read_lines,
    run_rows,
    sources_of,
)
from hmrec.drills.folders import FOLDER_COLUMNS
from hmrec.drills.judge import judged_rows, table_name
from hmrec.drills.judge_moves import DIGEST_COLUMNS, DIGESTS, digest_row
from hmrec.drills.judge_smoke import smoke_folders
from hmrec.drills.reached import REACHED_COLUMNS, reached_row
from hmrec.drills.settings import (
    STATES,
    Drill,
    DrillsSettings,
    config_of_drill,
    config_of_state,
    every_config,
)
from hmrec.drills.spec import SPEC_COLUMNS, RunNames, spec_rows, unknown
from hmrec.drills.watch import (
    NOT_ASKED,
    OPENING_COLUMNS,
    WATCH_COLUMNS,
    Form,
    opening_series,
    series,
    watched_rows,
)
from hmrec.logging_utils import get_logger, setup_logging
from hmrec.paths import ProjectPaths, get_paths
from hmrec.ranking.records import write_once
from hmrec.serving_set import load_serving_set
from hmrec.tick_v2.compare import load_acceptance
from hmrec.tick_v2.records import utc_now
from hmrec.tick_v2.service_check import ServiceSession
from hmrec.tick_v2.settings import load_tick_settings

LOGGER = get_logger("scripts.v2_drill_results")
ASK_DRILL = ("bash", "infra/operate.sh", "v2-ask", "drill")
CHAINS_RUN = "chains"  # drill 7's run is the pipeline tick-chains
LIVE_COLUMNS = ("when", "recorded_at_utc", "pointer_sha256", "release", "manifest_sha256", "health")
MEMORY_COLUMNS = ("at_utc", "share")
WRITTEN_COLUMNS = ("object", "bytes", "written_at_utc")  # as infra/operate.sh v2-state-times prints
PROGRESS_EVERY = 30  # questions between two progress lines of the watch


@dataclass(frozen=True)
class Now:
    """One call of the script.

    Attributes:
        args: Its arguments.
        paths: The project's paths.
        settings: The config of the drill or the state that the call names.
        downloaded: Where v2-download-records puts the states' records: <downloaded>/<state name>/.
    """

    args: argparse.Namespace
    paths: ProjectPaths
    settings: DrillsSettings
    downloaded: Path

    @property
    def tables(self) -> Path:
        """The folder of the milestone's records, e.g. results/v2_s6_m5/."""
        folder = self.paths.project_root / self.settings.records
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    @property
    def drill(self) -> Drill:
        """The drill the call names."""
        return self.settings.drill(self.args.drill)

    @property
    def state(self) -> str:
        """The drill's state name on this try."""
        return self.drill.state(self.args.number)

    @property
    def case(self) -> Case:
        """The drill with everything its judge reads."""
        config = self.paths.tick_config_file
        return Case(self.drill, self.state, self.settings, load_tick_settings(config),
                    load_acceptance(config), self.downloaded, self.paths.results_root,
                    self.tables)  # fmt: skip


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="What a drill of stage 6 showed.")
    actions = parser.add_subparsers(dest="action", required=True)
    files = {
        "spec": ("mine", "smoke"), "run": ("description",), "alerts": ("entries", "incidents"),
        "memory": ("points",), "watch": ("newest", "older"), "judge": (), "folders": (),
        "opening": (), "pointer": ("times",), "reached": ("platform", "service", "messages"),
        "listing": ("listing",), "digest": ("listing",), "live": ("pointer", "health"),
    }  # fmt: skip
    for name, options in files.items():
        action = actions.add_parser(name)
        if name in ("listing", "digest"):
            action.add_argument("state", help="states/<name>")
        elif name != "live":
            action.add_argument("drill")
            action.add_argument("number", type=int, help="which of the drill's three names")
        if name in ("spec", "run"):
            action.add_argument("run_name", help="the run's name in the drill's config")
        if name in ("listing", "digest", "live"):
            action.add_argument("when", help="before, after, or after a run: run-1")
        for option in options:
            action.add_argument(f"--{option}", type=Path, required=True)
    actions.choices["alerts"].add_argument("--service", default="", help="the drill service's name")
    actions.choices["opening"].add_argument(
        "--not-created", default="", help="why the service could not start without a pointer"
    )
    return parser.parse_args()


def saved(path: Path) -> Any:
    """A saved answer of an API (JSON; a status text can hold a raw control character)."""
    return json.loads(path.read_text(encoding="utf-8"), strict=False)


def saved_object(path: Path) -> dict[str, Any]:
    """A saved answer that is one JSON object.

    Raises:
        ValueError: If it is not (the saved text is an error message, for example).
    """
    answer = saved(path)
    if not isinstance(answer, dict):
        raise ValueError(f"{path.name} holds no JSON object")
    return answer


def listed(path: Path, state: str) -> dict[str, ListedObject]:
    """A saved listing of a state; empty for a state without an object."""
    with path.open(encoding="utf-8", newline="") as file:
        return objects_below(list(csv.reader(file)), state)


# ---------------------------------------------------------------- before and after a run


def control_images(now: Now) -> tuple[str, str]:
    """The digests of the two images that the control's K tick ran from (its attempt's record)."""
    control = now.settings.control
    folder = now.paths.results_root / control.records / control.pipeline
    attempt = read_record(folder / f"weeks/{control.release[:10]}/a1/attempt.json")
    return attempt["pipeline_digest"], attempt["gpu_digest"]


def spec(now: Now) -> None:
    """spec: how a run's compiled spec differs from its control's, by kind."""
    drill, args, control = now.drill, now.args, now.settings.control
    (run,) = [one for one in drill.raw["runs"] if one["name"] == args.run_name]
    limit = drill.raw.get("limit") if "--limit" in run["what"] else None
    inputs = f"{now.state}-inputs" if "--inputs" in run["what"] else ""
    tick = load_tick_settings(now.paths.tick_config_file)
    note = tick.drill_note(now.state) if tick.is_drill(now.state) else ""
    images = (control_images(now), (now.settings.images.pipeline, now.settings.images.gpu))
    # Only where the two ran from other images is a digest a difference of a known kind.
    theirs, mine = images if images[0] != images[1] else ((), ())
    names = (
        RunNames(control.pipeline, control.milestone, images=theirs),
        RunNames(now.state, now.settings.milestone, note,
                 {str(limit["task"]): int(limit["minutes"])} if limit else None, inputs, mine),
    )  # fmt: skip
    only = args.run_name == CHAINS_RUN
    rows = spec_rows(saved_object(args.smoke), saved_object(args.mine), names, only)
    against = f"the K tick of {control.pipeline}{', task by task' if only else ''}"
    common = {"drill": drill.key, "state": now.state, "run_name": args.run_name,
              "compared_with": against}  # fmt: skip
    append_rows(now.tables / "spec_differences.csv", SPEC_COLUMNS,
                [{**common, **row} for row in rows])  # fmt: skip
    LOGGER.info("%s", {row["difference"]: row["count"] for row in rows})
    if unknown(rows):
        LOGGER.error("%d difference(s) of no known kind: the run does not start", unknown(rows))
        sys.exit(1)


def listing(now: Now) -> None:
    """listing: every object of a state at one point of a drill."""
    state = now.args.state.split("/")[-1]
    objects = listed(now.args.listing, now.args.state)
    write_listing_record(now.tables / listing_name(state, now.args.when), objects)
    LOGGER.info("%s %s: %d objects", state, now.args.when, len(objects))


def digest(now: Now) -> None:
    """digest: a whole listing as one row."""
    objects = listed(now.args.listing, now.args.state)
    append_row(now.tables / DIGESTS, DIGEST_COLUMNS,
               digest_row(now.args.state, now.args.when, objects, utc_now()))  # fmt: skip


def run(now: Now) -> None:
    """run: a pipeline run and its tasks."""
    description = saved_object(now.args.description)
    if description["labels"]["state"] != now.state:
        raise ValueError(f"this is no run of {now.state}")
    rows = run_rows(description, now.drill.key, now.args.run_name)
    append_rows(now.tables / "runs.csv", RUN_COLUMNS, rows)
    LOGGER.info("%s %s: %s", now.state, now.args.run_name, rows[0]["status"])


def alerts(now: Now) -> None:
    """alerts: the drill's lines and their incidents; a table with its header only if none."""
    jobs = read_rows(now.tables / "jobs.csv", V2_JOB_COLUMNS)
    runs = read_rows(now.tables / "runs.csv", RUN_COLUMNS)
    services = (now.args.service,) if now.args.service else ()
    sources = sources_of(now.drill.key, now.state, jobs, runs, services)
    entries, answer = saved(now.args.entries), saved_object(now.args.incidents)
    if not isinstance(entries, list):
        raise ValueError("--entries is a list of log entries")
    rows = alert_rows(read_lines(entries), read_incidents(answer), now.settings.policies, sources,
                      services)  # fmt: skip
    write_once(now.tables / f"alerts_{now.state}.csv", ALERT_COLUMNS, rows)
    for row in rows:
        LOGGER.info("%s at %s: incident %s", row["kind"], row["line_at_utc"], row["incident"])
    LOGGER.info("%s: %d line(s)", now.state, len(rows))


# ---------------------------------------------------------------- drill 5


def live(now: Now) -> None:
    """live: the live service's pointer (its sha256) and its health answer, word for word."""
    content = now.args.pointer.read_bytes()
    pointer, health = json.loads(content), saved_object(now.args.health)
    append_row(now.tables / "live_service.csv", LIVE_COLUMNS, {
        "when": now.args.when, "recorded_at_utc": utc_now(),
        "pointer_sha256": hashlib.sha256(content).hexdigest(), "release": pointer["release"],
        "manifest_sha256": pointer["manifest_sha256"],
        "health": json.dumps(health, sort_keys=True),
    })  # fmt: skip


def memory(now: Now) -> None:
    """memory: the share of its memory the drill service used, a minute (99th percentile)."""
    lines = now.args.points.read_text(encoding="utf-8").splitlines()
    points = [line.split(" ", 2)[:2] for line in lines]  # <end of the minute> <share> {labels}
    rows = [{"at_utc": at, "share": f"{float(share):.4f}"} for at, share in points]
    write_once(now.tables / f"memory_{now.state}.csv", MEMORY_COLUMNS, rows)


def new_table(path: Path) -> Path:
    """The table of a series, which must not exist.

    Raises:
        FileExistsError: If it does: a series is recorded once.
    """
    if path.exists():
        raise FileExistsError(f"{path.name} exists; a series is recorded once")
    return path


def opening(now: Now) -> None:
    """opening: ask the drill service that started without a pointer; a row a question."""
    table = new_table(now.tables / f"opening_{now.state}.csv")
    if now.args.not_created:
        no_start = {"position": "0", "route": NOT_ASKED, "said": now.args.not_created}
        append_row(table, OPENING_COLUMNS, {**dict.fromkeys(OPENING_COLUMNS, ""), **no_start})
        return
    said = ("", "")
    with ServiceSession(ASK_DRILL) as session:
        for row in opening_series(session.ask, now.settings.watch):
            append_row(table, OPENING_COLUMNS, row)
            if (row["http_status"], row["said"]) != said:
                said = (row["http_status"], row["said"])
                LOGGER.info("question %s: %s, %s", row["position"], *said)
    LOGGER.info("the start is recorded: %s", table.name)


def pointer(now: Now) -> None:
    """pointer: when the bucket got the pointer that was written after the start.

    Raises:
        ValueError: If the listed pointer is not the written one: a move has replaced it, and its
            time is the move's.
    """
    with now.args.times.open(encoding="utf-8", newline="") as file:
        (listed_pointer,) = [row for row in csv.DictReader(file) if row["object"] == POINTER]
    record = read_rows(now.tables / f"drill_copy_{now.state}.csv", COPY_RECORD_COLUMNS)
    sizes = {row["size_bytes"] for row in record if (row["key"], row["what"]) == (POINTER, WRITTEN)}
    if sizes != {listed_pointer["bytes"]}:
        raise ValueError(
            f"the pointer has {listed_pointer['bytes']} bytes, not the written {sizes}"
        )
    write_once(now.tables / f"pointer_written_{now.state}.csv", WRITTEN_COLUMNS, [listed_pointer])
    LOGGER.info("the pointer was written at %s", listed_pointer["written_at_utc"])


def reached(now: Now) -> None:
    """reached: the main series beside what the platform and the service logged."""
    asked = read_table(now.tables / f"watch_{now.state}.csv")
    messages = now.args.messages.read_text(encoding="utf-8")
    row = reached_row(asked, saved(now.args.platform), saved(now.args.service), messages)
    write_once(now.tables / f"reached_{now.state}.csv", REACHED_COLUMNS, [row])
    LOGGER.info("%s", {name: row[name] for name in REACHED_COLUMNS[2:]})


def form(folder: Path) -> Form:
    """A downloaded serving form, loaded with every check; the folder is named after its release."""
    serving = load_serving_set(folder)
    return Form(folder.parent.name, "blend", serving)


def watch(now: Now) -> None:
    """watch: ask the drill service until the pointer has moved twice; a row a question."""
    rules, forms = now.settings.watch, [form(now.args.newest), form(now.args.older)]
    rows = watched_rows(forms[0], forms[1], rules.customers, rules.seed)
    table = new_table(now.tables / f"watch_{now.state}.csv")
    with ServiceSession(ASK_DRILL) as session:
        asked = series(session.ask, {one.release: one for one in forms}, rows, rules)
        for position, row in enumerate(asked):
            append_row(table, WATCH_COLUMNS, row)
            if position % PROGRESS_EVERY == 0:
                LOGGER.info("question %d: %s, %s", position, row["release"], row["http_status"])
    LOGGER.info("the series ended: %s", table.name)


# ---------------------------------------------------------------- the judge


def folders(now: Now) -> None:
    """folders: m5's smoke folder by folder against m3's, beside m3's repeat of K."""
    rows = smoke_folders(now.case)
    write_once(now.tables / f"folders_{now.state}.csv", FOLDER_COLUMNS, rows)
    for row in rows:
        LOGGER.info("%s %s: %s of %s folders equal", row["week"], row["kind"],
                    row["equal_folders"], row["folders"])  # fmt: skip


def judge(now: Now) -> None:
    """judge: the drill's acceptance rows."""
    rows = judged_rows(now.case)
    write_once(now.tables / table_name(now.state), ROW_COLUMNS, rows)
    for row in rows:
        LOGGER.info("%-8s %s: %s", row["passed"], row["row"], row["measured"])
    failed = [row["row"] for row in rows if row["passed"] == NO]
    if failed:
        LOGGER.error("drill %s: %s did not pass", now.drill.key, failed)
        sys.exit(1)


ACTIONS: dict[str, Callable[[Now], None]] = {
    "spec": spec, "listing": listing, "digest": digest, "run": run, "alerts": alerts,
    "live": live, "memory": memory, "opening": opening, "pointer": pointer, "watch": watch,
    "reached": reached, "folders": folders, "judge": judge,
}  # fmt: skip


def settings_of(args: argparse.Namespace, paths: ProjectPaths) -> DrillsSettings:
    """The config of the drill or the state that the call names; else the newest milestone's."""
    if hasattr(args, "drill"):
        return config_of_drill(paths, args.drill)
    if hasattr(args, "state"):
        return config_of_state(paths, args.state)
    return every_config(paths)[0]


def main() -> None:
    """Run one action."""
    args = parse_args()
    setup_logging(logging.INFO)
    paths = get_paths()
    downloaded = paths.project_root / "artifacts" / "v2_cloud" / STATES
    ACTIONS[args.action](Now(args, paths, settings_of(args, paths), downloaded))


if __name__ == "__main__":
    main()
