"""CLI for the drills of stage 6 on the laptop (v2-s6-m4, m5; docs/mlops_v2.md §15; hmrec.drills).

A drill's number, or its state's name, says which milestone's config is read
(configs/v2/drills.yaml, configs/v2/drills_m5.yaml) and into which folder of results/ the tables go.

Called by infra/operate.sh's drill commands, which do everything that touches the bucket:

    copies DRILL TRY                 the copies of a drill: source, target, exclude pattern
    rule-check DRILL TARGET ...      gcloud's dry run of a copy against its rule, with the sizes
    check-copy DRILL TARGET ...      a finished copy against its rule; writes its record once
    written STATE --folder F         the uploaded files against the listing on standard input;
                                     appends them to the state's record
    object STATE --key K ...         an object copied from another state; appended the same way
    note STATE                       the note of a drill state's alert lines

Called by hand:

    make DRILL TRY --out F           the rewound and doctored files of a drill, below
                                     F/<state name>/, for infra/operate.sh v2-drill-put; for the
                                     drills that put another checkpoint in the update's place
                                     (9b: the scan's choice; 10: the update's parent) the command
                                     that copies its file is printed
    inputs --out F                   drill 1's transactions file and the real metadata.json
    copy-plan --listings F           what every copy of a milestone would take, from the listings
                                     saved with infra/operate.sh v2-bucket-listings: copy_plan.csv,
                                     once. A source that does not exist yet is planned on the
                                     listing of another state (--stand-in s6m5-smoke=s6m3-smoke)
    preview DRILL TRY --when TEXT    guard's answer on the drill's downloaded records; appended to
                                     drill_preview.csv; --task prints the command of one task as a
                                     job of its own (for infra/operate.sh v2-submit)

Nothing here reads a label or the network.
"""

import argparse
import csv
import logging
import shlex
import shutil
import sys
from datetime import date
from pathlib import Path

from hmrec.bucket_listing import ListedObject, files_only, objects_below, read_listing_record
from hmrec.config import load_preprocess_config
from hmrec.csv_records import append_rows, read_rows
from hmrec.data.metadata import scan_processed_parquet
from hmrec.drills.copies import (
    COPY_PLAN_COLUMNS,
    COPY_RECORD_COLUMNS,
    CopiedState,
    check_copy,
    check_dry_run,
    copy_plan_row,
    copy_record_rows,
    object_row,
    recorded_sha256,
    sizes,
    split_listing,
    unrecorded,
    without_sha256,
    written_rows,
)
from hmrec.drills.preview import PREVIEW_COLUMNS, guard_answer, task_command
from hmrec.drills.scan import (
    SCAN_COLUMNS,
    SCAN_TABLE,
    chosen_checkpoint,
    recorded_values,
)
from hmrec.drills.settings import (
    CONFIGS,
    STATES,
    Drill,
    DrillsSettings,
    config_of_drill,
    config_of_state,
    drills_config_file,
    is_drill_state,
    load_drills,
)
from hmrec.drills.written import (
    REWOUND,
    Chosen,
    Originals,
    check_rewound,
    cut_transactions,
    updates_parent,
    write_out,
    written_files,
)
from hmrec.logging_utils import get_logger, setup_logging
from hmrec.paths import ProjectPaths, get_paths
from hmrec.tick_v2.monitoring import MONITORING_COLUMNS
from hmrec.tick_v2.records import utc_now
from hmrec.tick_v2.settings import load_tick_settings

LOGGER = get_logger("scripts.v2_drill")
# Below results/: the committed records of m2's pipeline state, drill 5's source. Every other
# original is the control's.
PIPELINE_RECORDS = "v2_s6_m2/state_records"
INPUTS_DRILL = "1"  # the drill whose doctored inputs `inputs` makes


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Prepare and check a drill of stage 6.")
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("copies", "make", "preview"):
        action = actions.add_parser(name)
        action.add_argument("drill")
        action.add_argument("number", type=int, help="which of the drill's three names")
    for name in ("rule-check", "check-copy"):
        action = actions.add_parser(name)
        action.add_argument("drill")
        action.add_argument("target", help="states/<drill state>")
        action.add_argument("--source-listing", type=Path, required=True)
    actions.choices["rule-check"].add_argument("--keys", type=Path, required=True)
    actions.choices["check-copy"].add_argument("--target-listing", type=Path, required=True)
    for name in ("written", "object", "note"):
        actions.add_parser(name).add_argument("state", help="states/<drill state>")
    actions.choices["written"].add_argument("--folder", type=Path, required=True)
    copied = actions.choices["object"]
    copied.add_argument("--key", required=True)
    copied.add_argument("--object", required=True)
    copied.add_argument("--source-listing", type=Path, required=True)
    copied.add_argument("--target-listing", type=Path, required=True)
    make = actions.choices["make"]
    make.add_argument("--out", type=Path, required=True)
    make.add_argument("--fetched", type=Path, help="objects fetched with v2-drill-fetch")
    inputs = actions.add_parser("inputs")
    inputs.add_argument("--out", type=Path, required=True)
    plan = actions.add_parser("copy-plan")
    plan.add_argument("--listings", type=Path, required=True)
    plan.add_argument("--milestone", choices=CONFIGS, default=list(CONFIGS)[-1])
    plan.add_argument("--stand-in", default="", help="FROM=TO: a source not made yet, by name")
    preview = actions.choices["preview"]
    preview.add_argument("--when", required=True, help="e.g. 'before the job'")
    preview.add_argument("--task", default="", help="print the command of this one task")
    preview.add_argument("--task-id", default="", help="the try's number (digits)")
    preview.add_argument("--served", default="")
    preview.add_argument("--shard", default="", help="the shard of --task o5-shard")
    return parser.parse_args()


def listing(path: Path, folder: str) -> dict[str, ListedObject]:
    """The objects of a folder in a saved listing (name, size, md5, crc32c)."""
    with path.open(encoding="utf-8", newline="") as file:
        return objects_below(list(csv.reader(file)), folder)


def outside(folder: Path, paths: ProjectPaths) -> Path:
    """The folder, which must lie outside the repository.

    Raises:
        ValueError: If it is inside.
    """
    resolved = folder.resolve()
    if resolved.is_relative_to(paths.project_root.resolve()):
        raise ValueError("the drill's files are made outside the repository")
    return resolved


def record_file(paths: ProjectPaths, settings: DrillsSettings, state: str) -> Path:
    """<the milestone's records>/drill_copy_<state name>.csv."""
    return paths.project_root / settings.records / f"drill_copy_{state.split('/')[-1]}.csv"


def fail_on(problems: list[str], what: str) -> None:
    """Log every problem and exit 1 if there is one."""
    for problem in problems[:20]:
        LOGGER.error("%s", problem)
    if problems:
        LOGGER.error("%s: %d problem(s)", what, len(problems))
        sys.exit(1)


def checked_copy(args: argparse.Namespace, paths: ProjectPaths, settings: DrillsSettings) -> None:
    """rule-check and check-copy."""
    drill = settings.drill(args.drill)
    suffixes = {f"{STATES}/{drill.state(number)}{copy.suffix}": copy
                for number in (1, 2, 3) for copy in drill.on_try(number).copies}  # fmt: skip
    copy = suffixes[args.target]
    source_key = f"{STATES}/{copy.source}"
    source = listing(args.source_listing, source_key)
    for name, (count, size) in sizes(source, copy.rule).items():
        LOGGER.info("%s from %s: %s %d objects, %.3f GiB", args.target, source_key, name, count,
                    size / 2**30)  # fmt: skip
    taken, left_out = split_listing(source, copy.rule)
    records = paths.project_root / "artifacts" / "v2_cloud" / source_key
    known = recorded_sha256(records, files_only(source)) if records.is_dir() else {}
    what = f"the sha256 of what is left out (first: v2-download-records {source_key})"
    fail_on(without_sha256(left_out, known), what)
    if args.action == "rule-check":
        keys = args.keys.read_text(encoding="utf-8").split()
        markers = [key for key in keys if key.endswith("/")]
        fail_on(check_dry_run(source, set(keys) - set(markers), copy.rule), "the dry run")
        LOGGER.info("gcloud would copy exactly these")
        return
    target = listing(args.target_listing, args.target)
    fail_on(check_copy(source, target, copy.rule), "the copy")
    copied = CopiedState(source_key, args.target, taken, left_out, known)
    record = record_file(paths, settings, args.target)
    if record.exists():
        raise FileExistsError(f"{record.name} exists; the record of a copy is written once")
    append_rows(record, COPY_RECORD_COLUMNS, copy_record_rows(copied))
    LOGGER.info("the copy equals its rule; recorded in %s", record.name)


def planned_on(listings: Path, source: str, stand_in: str) -> str:
    """The state whose saved listing a copy is planned on: its source, or what stands in for it.

    Args:
        listings: The folder of the saved listings, <states_name>.csv each.
        source: The copy's source, "states/<name>".
        stand_in: "FROM=TO": in the name of a source without a listing, FROM becomes TO.

    Raises:
        FileNotFoundError: If neither has a listing.
    """
    old, _, new = stand_in.partition("=")
    for state in (source, source.replace(old, new) if old else source):
        if (listings / f"{state.replace('/', '_')}.csv").is_file():
            return state
    raise FileNotFoundError(f"no saved listing of {source}")


def plan_copies(args: argparse.Namespace, paths: ProjectPaths, settings: DrillsSettings) -> None:
    """copy_plan.csv: one row per copied state of every drill, on the name it would take first."""
    rows = []
    for drill in settings.drills.values():
        # A second form and an added check take the next free name.
        number = 1 if drill.name_of == drill.key else 2
        for copy in drill.copies:
            source = f"{STATES}/{copy.source}"
            listed = planned_on(args.listings, source, args.stand_in)
            objects = listing(args.listings / f"{listed.replace('/', '_')}.csv", listed)
            names = {"drill": drill.key, "state": f"{STATES}/{drill.state(number)}{copy.suffix}",
                     "source": source, "rule": copy.rule_name, "sizes_from": listed}  # fmt: skip
            written = [*copy.written, *([copy.object_key] if copy.object_key else [])]
            rows.append(copy_plan_row(names, objects, copy.rule, written))
    table = paths.project_root / settings.records / "copy_plan.csv"
    table.parent.mkdir(parents=True, exist_ok=True)
    if table.exists():
        raise FileExistsError(f"{table.name} exists; the plan is written once")
    append_rows(table, COPY_PLAN_COLUMNS, [{name: row[name] for name in COPY_PLAN_COLUMNS}
                                           for row in rows])  # fmt: skip
    LOGGER.info("%s: %d copies, %.3f GiB", table.name, len(rows),
                sum(float(row["gib"]) for row in rows))  # fmt: skip


def record_written(args: argparse.Namespace, paths: ProjectPaths, settings: DrillsSettings) -> None:
    """The uploaded files, each compared with the bucket's listing (size, md5), then recorded."""
    found = objects_below(list(csv.reader(sys.stdin)), args.state)
    files = {path.relative_to(args.folder).as_posix(): path.read_bytes()
             for path in sorted(args.folder.rglob("*")) if path.is_file()}  # fmt: skip
    rows = written_rows(args.state, "this machine", files)
    problems = []
    for row in rows:
        listed = found.get(row["key"])
        if listed is None or (str(listed.size_bytes), listed.md5) != (
            row["size_bytes"], row["md5_base64"]):  # fmt: skip
            problems.append(f"{row['key']} is not the uploaded file")
    fail_on(problems, "the upload")
    record = record_file(paths, settings, args.state)
    append_rows(record, COPY_RECORD_COLUMNS,
                unrecorded(rows, read_rows(record, COPY_RECORD_COLUMNS)))  # fmt: skip
    LOGGER.info("%d objects written once into %s", len(rows), args.state)


def record_object(args: argparse.Namespace, paths: ProjectPaths, settings: DrillsSettings) -> None:
    """9b's or 10's checkpoint: the copied object equals its source, and is one the scan knows."""
    state, key = args.object.split("/", 2)[:2], args.object.split("/", 2)[2]
    source = listing(args.source_listing, "/".join(state))[key]
    target = listing(args.target_listing, args.state)[args.key]
    fail_on([] if source == target else [f"{args.key} differs from {args.object}"], "the object")
    (sha256,) = [one.sha256 for one in settings.scan.checkpoints if one.file == args.object]
    record = record_file(paths, settings, args.state)
    rows = [object_row(args.state, args.object, args.key, target, sha256)]
    append_rows(record, COPY_RECORD_COLUMNS,
                unrecorded(rows, read_rows(record, COPY_RECORD_COLUMNS)))  # fmt: skip


def in_the_updates_place(drill: Drill, paths: ProjectPaths, settings: DrillsSettings,
                         originals: Originals) -> Chosen | None:  # fmt: skip
    """The checkpoint a drill puts where the week's update should be; None if it puts none."""
    if "stale" in drill.raw:
        return updates_parent(drill, settings, originals)
    if any(copy.object_key for copy in drill.copies):
        return scans_choice(paths, settings)
    return None


def scans_choice(paths: ProjectPaths, settings: DrillsSettings) -> Chosen:
    """Drill 9b's checkpoint: the rule's choice in the scan's committed table."""
    control = settings.control
    smoke = paths.results_root / control.records / control.pipeline / "results"
    recorded = recorded_values(
        read_rows(smoke / "monitoring.csv", MONITORING_COLUMNS), control.release[:10]
    )
    rows = read_rows(paths.project_root / settings.records / SCAN_TABLE, SCAN_COLUMNS)
    return Chosen(*chosen_checkpoint(rows, recorded, settings.scan))


def make_files(args: argparse.Namespace, paths: ProjectPaths, settings: DrillsSettings) -> None:
    """The rewound and doctored files of a drill, below <out>/<state name>/."""
    drill, out = settings.drill(args.drill), outside(args.out, paths)
    control = settings.control
    records = (paths.results_root / control.records, paths.results_root / PIPELINE_RECORDS)
    originals = Originals(records, args.fetched or out / "none")
    objects = [copy for copy in drill.copies if copy.object_key]
    chosen = in_the_updates_place(drill, paths, settings, originals)
    made = written_files(drill, settings, originals, utc_now(), chosen)
    if set(REWOUND) <= set(made.get("", {})) and drill.key != "6":
        after_t4 = read_listing_record(paths.results_root / control.after_t4)
        check_rewound(made[""], after_t4, control.release[:10])
        LOGGER.info("the rewound files are the smoke's after its T4 tick (md5)")
    for suffix, files in made.items():
        for path in write_out(out, f"{drill.state(args.number)}{suffix}", files):
            LOGGER.info("made %s", path.relative_to(out))
    if chosen is not None:
        ((suffix, key),) = [(copy.suffix, copy.object_key) for copy in objects]
        target = f"{STATES}/{drill.state(args.number)}{suffix}"
        command = ("bash", "infra/operate.sh", "v2-drill-object", chosen.checkpoint.file)
        sys.stdout.write(shlex.join((*command, target, key)) + "\n")


def make_inputs(args: argparse.Namespace, paths: ProjectPaths, settings: DrillsSettings) -> None:
    """Drill 1's inputs: the transactions up to the config's last day, and the real metadata."""
    last_day = settings.drill(INPUTS_DRILL).raw["made"]["last_day"]
    folder = outside(args.out, paths) / "data" / "processed"
    folder.mkdir(parents=True, exist_ok=False)
    preprocess = load_preprocess_config(paths.preprocess_config_file)
    transactions = scan_processed_parquet(
        paths.transactions_file, paths.processed_metadata_file, preprocess
    )
    if not isinstance(last_day, date):
        raise ValueError(f"last_day is a date, not {last_day!r}")
    rows = cut_transactions(transactions, preprocess.day_zero, last_day)
    rows.write_parquet(folder / "transactions.parquet")
    shutil.copyfile(paths.processed_metadata_file, folder / "metadata.json")
    LOGGER.info("%d lines up to %s, and the real metadata.json", rows.height, last_day)


def preview(args: argparse.Namespace, paths: ProjectPaths, drill: Drill,
            settings: DrillsSettings) -> None:  # fmt: skip
    """What guard answers on the downloaded records; with --task, the command of that one task."""
    tick = load_tick_settings(paths.tick_config_file)
    name = drill.state(args.number)
    records = paths.project_root / "artifacts" / "v2_cloud" / STATES / name
    answer = guard_answer(tick, name, records, settings.images)
    table = paths.project_root / settings.records / "drill_preview.csv"
    append_rows(table, PREVIEW_COLUMNS, [answer.row(args.when)])
    LOGGER.info("guard on %s: %s; finished %s; shards to run %s", name, answer.plan.decision(),
                list(answer.finished), list(answer.plan.shards))  # fmt: skip
    if args.task:
        # The run of a job of its own: the state's name without its milestone, e.g. "drill-3".
        extra = {"--run": name.split("-", 1)[1], "--task-id": args.task_id}
        named = {"--served": args.served, "--shard": args.shard}
        extra |= {option: value for option, value in named.items() if value}
        command = task_command(answer, args.task, settings.images, extra)
        sys.stdout.write(shlex.join(command) + "\n")


def settings_of(args: argparse.Namespace, paths: ProjectPaths) -> DrillsSettings:
    """The config of the drill, the state or the milestone that the call names."""
    if args.action == "copy-plan":
        return load_drills(drills_config_file(paths, args.milestone))
    if args.action in ("written", "object", "note"):
        return config_of_state(paths, args.state)
    return config_of_drill(paths, INPUTS_DRILL if args.action == "inputs" else args.drill)


def main() -> None:
    """Run one action."""
    args = parse_args()
    setup_logging(logging.INFO)
    paths = get_paths()
    settings = settings_of(args, paths)
    if args.action == "copies":
        drill = settings.drill(args.drill).on_try(args.number)
        for copy in drill.copies:
            target = f"{STATES}/{drill.state(args.number)}{copy.suffix}"
            pattern = copy.rule.exclude_pattern()
            sys.stdout.write(f"{STATES}/{copy.source}\t{target}\t{pattern}\n")
    elif args.action == "copy-plan":
        plan_copies(args, paths, settings)
    elif args.action in ("rule-check", "check-copy"):
        checked_copy(args, paths, settings)
    elif args.action == "written":
        record_written(args, paths, settings)
    elif args.action == "object":
        record_object(args, paths, settings)
    elif args.action == "make":
        make_files(args, paths, settings)
    elif args.action == "inputs":
        make_inputs(args, paths, settings)
    elif args.action == "preview":
        preview(args, paths, settings.drill(args.drill), settings)
    elif args.action == "note":
        if not is_drill_state(args.state):
            raise ValueError(f"{args.state} is no drill state")
        name = args.state.removeprefix(f"{STATES}/")
        sys.stdout.write(load_tick_settings(paths.tick_config_file).drill_note(name) + "\n")


if __name__ == "__main__":
    main()
