"""CLI for the clean-up of the cloud, on the laptop (v2-s7-m0; hmrec.stage7_cleanup).

The lists, made from new listings (nothing is deleted by any command of this script):

    ... differences --made <folder>             the tables of stage 6, made again from the new
                                                listings, against the committed ones
    ... objects --listings <folder> --loose <file>      objects_keep.csv, objects_delete.csv,
                                                folders.csv, lists.csv
    ... images --registry <file> --resources <file>     images_keep.csv, images_delete.csv
    ... resources --resources <file> --tables <file>    resources.csv
    ... records --local <folder>                small_records.csv: the small records of every state
                                                on the delete list, against this laptop
    ... records-content --local <folder>        small_records_content.csv: the same files, and the
                                                logs, against the hash of their objects

The proof on a mirror (docs/proposal.md §5.24):

    ... mirror-keys --out <file>                the keys to copy
    ... mirror-run --mirror <folder> --checkout <folder> --home <folder>     the two moves, judged

Point 9, the pipeline's own retention command, asked on paper:

    ... retention --times <file>                retention.csv, retention_rates.csv
    ... retention-copy --local <folder> --copy <new folder> --checkout <folder> --home <folder>
                                                the command itself, deleting on a copy of empty
                                                files: retention_on_a_copy.csv

The bucket's soft delete, before the deletion and after it:

    ... soft-deleted --answers <folder> --out <file>    the versions that v2-soft-deleted printed (a
                                                file a question), by the day they were deleted

Phase 2, after each of its steps: a new listing against what the lists still promise (steps.csv):

    ... step --listings <folder> --loose <file> --name <the step in words> [--written <file>]
             [--gone-key K] [--gone-folder F] [--gone-week <work state>]     each may be repeated
    ... written --listings <folder> --loose <file> --keys <file> --by <step> --out <file>
                                                the new objects of phase 2, each named
    ... second-list --listings <folder> --loose <file> --written <file>    what phase 2 wrote into
                                                folders that go: objects_delete_second.csv,
                                                lists_second.csv

    ... bucket-after --listings <folder> --loose <file> --written <file>   what the bucket holds at
                                                the end, by folder: bucket_after.csv
    ... registry-after --listing <file>         what the registry holds at the end, from the
                                                answer of v2-images-list: registry_after.csv

The checks after the deletion (phase 2); each answer was saved by a read-only command. With
`--look <name>` an earlier look keeps its tables in a folder of its own, results/v2_s7_m0/<name>/;
the last look has none:

    ... live --when before|after --pointer <file> --health <file> [--look L]    a row of
                                                live_service.csv
    ... counts-sql                              the statement that counts the rows of kept tables
    ... counts --when before|after --answer <file> [--look L]    its answer, into table_counts.csv
    ... judge --listings <folder> --loose <file> --written <file> [--look L]    the rows that can
                                                be judged; after.csv: of an earlier look what could
                                                be judged, of the last one once all of them can

What infra/operate.sh calls, before and after a request:

    ... plan-deletion --run <id> --out <folder> [--list F] [--key K | --folder F] [--delete]
    ... record-deletion --out <folder>
    ... plan-fetch --keys <file> --target <folder> --out <folder>
    ... check-fetch --keys <file> --target <folder>
    ... plan-restore --key K --answers <folder> which soft-deleted version is the listed object
    ... object-state --key K --answers <folder> one look at one object, as a CSV line
    ... instances                               the service's instances, from its log lines (stdin)
    ... goes --kind K --name N                  stops unless resources.csv says that it goes, and
                                                the user's word is there
"""

import argparse
import csv
import hashlib
import json
import logging
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

from hmrec.csv_records import append_row, append_rows, read_rows
from hmrec.logging_utils import get_logger, setup_logging
from hmrec.paths import ProjectPaths, get_paths
from hmrec.stage6_close.bucket import FOLDERS_FILE, KEEP_COLUMNS, read_named_files
from hmrec.stage6_close.images import IMAGE_COLUMNS as REGISTRY_COLUMNS
from hmrec.stage6_close.images import parse_images
from hmrec.stage6_close.resources import RESOURCE_COLUMNS as CLOUD_COLUMNS
from hmrec.stage6_close.resources import TABLE, running_images
from hmrec.stage6_close.settings import load_stage6_close
from hmrec.stage7_cleanup import (
    deletion,
    images,
    judge,
    lists,
    mirror,
    resources,
    retention,
    steps,
    versions,
)
from hmrec.stage7_cleanup.after import (
    AFTER_COLUMNS,
    INSTANCE_COLUMNS,
    OBJECT_STATE_COLUMNS,
    WRITTEN_COLUMNS,
)
from hmrec.stage7_cleanup.differences import DIFFERENCE_COLUMNS, difference_row
from hmrec.stage7_cleanup.records import (
    CONTENT_COLUMNS,
    RECORD_COLUMNS,
    content_rows,
    record_rows,
)
from hmrec.stage7_cleanup.settings import (
    RECORDS,
    Stage7Cleanup,
    load_stage7_cleanup,
    require_word,
)

LOGGER = get_logger("scripts.v2_stage7_cleanup")
# The tables of stage 6 that are made again: file -> the columns that name a row.
MADE_AGAIN = {
    "bucket_states.csv": ("folder",),
    "keep_set.csv": ("in_the_set", "purpose", "folder", "parts"),
    "rollback_files.csv": ("release", "part"),
    "registry_images.csv": ("digest",),
    "cloud_resources.csv": ("kind", "name"),
}
LISTS_FILE = "lists.csv"
# What phase 2 itself wrote into a folder that goes: a list of its own, with the user's own word.
SECOND_FILE, SECOND_LISTS_FILE = "objects_delete_second.csv", "lists_second.csv"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="The clean-up of the cloud (v2-s7-m0).")
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name: str, *required: str) -> argparse.ArgumentParser:
        added = commands.add_parser(name)
        for option in required:
            added.add_argument(f"--{option}", type=Path, required=True)
        return added

    command("differences", "made")
    command("objects", "listings", "loose")
    command("images", "registry", "resources")
    command("resources", "resources", "tables")
    command("records", "local")
    command("records-content", "local")
    command("mirror-keys", "out")
    command("mirror-run", "mirror", "checkout", "home")
    command("retention", "times")
    command("retention-copy", "local", "copy", "checkout", "home")
    command("soft-deleted", "answers", "out")
    whens = [judge.BEFORE, judge.AFTER]
    command("counts-sql")
    step = command("step", "listings", "loose")
    step.add_argument("--name", required=True)
    for option in ("--gone-key", "--gone-folder", "--gone-week"):
        step.add_argument(option, action="append", default=[])
    command("written", "listings", "loose", "keys", "out").add_argument("--by", required=True)
    command("second-list", "listings", "loose", "written")
    judged = command("judge", "listings", "loose")
    holds = command("bucket-after", "listings", "loose")
    command("registry-after", "listing")
    for added in (step, judged, holds):
        help_text = "what phase 2 wrote and is still there (may be repeated)"
        added.add_argument("--written", type=Path, action="append", default=[], help=help_text)
    for added in (command("live", "pointer", "health"), command("counts", "answer")):
        added.add_argument("--when", required=True, choices=whens)
        added.add_argument("--look", default="", help="an earlier look's own folder")
    judged.add_argument("--look", default="", help="an earlier look's own folder")
    plan = command("plan-deletion", "out")
    plan.add_argument("--run", required=True)
    plan.add_argument("--list", default=lists.DELETE_FILE, help="a list of results/v2_s7_m0/")
    plan.add_argument("--key", default="")
    plan.add_argument("--folder", default="")
    plan.add_argument("--delete", action="store_true")
    command("record-deletion", "out")
    command("plan-fetch", "keys", "target", "out")
    command("check-fetch", "keys", "target")
    for name in ("plan-restore", "object-state"):
        command(name, "answers").add_argument("--key", required=True)
    command("instances")
    goes = command("goes")
    goes.add_argument("--kind", required=True)
    goes.add_argument("--name", required=True)
    return parser.parse_args()


def utc_now() -> str:
    """The time, in UTC, to the second."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def made_at(path: Path) -> str:
    """When an answer was saved: the time of its file, in UTC."""
    return datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat(timespec="seconds")


def rows_of(path: Path) -> list[dict[str, str]]:
    """The rows of any CSV file with a header."""
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def show(rows: Sequence[dict[str, str]]) -> None:
    """Print rows as a table of text, for the person who runs the command."""
    for row in rows:
        sys.stdout.write("  ".join(row.values()) + "\n")


def run_differences(project: ProjectPaths, records: Path, made: Path) -> None:
    """differences.csv: the committed tables of stage 6 against those made today."""
    rules = load_stage7_cleanup(project.v2_configs_dir).objects
    then = project.v2_records_dir(rules.keep_set_of)
    rows = [
        difference_row(name, rows_of(then / name), rows_of(made / name), key)
        for name, key in MADE_AGAIN.items()
    ]
    lists.write_table(records / "differences.csv", DIFFERENCE_COLUMNS, rows)
    show(rows)


def run_objects(project: ProjectPaths, records: Path, args: argparse.Namespace) -> None:
    """The two lists of objects, the table of the folders, and the lists' sha256."""
    stage6 = load_stage6_close(project.v2_configs_dir)
    rules = load_stage7_cleanup(project.v2_configs_dir).objects
    bucket = lists.read_bucket(args.listings, args.loose)
    named = read_named_files(project.results_root, stage6.rollback)
    before = read_rows(project.v2_records_dir(rules.keep_set_of) / "keep_set.csv", KEEP_COLUMNS)
    lists.check_parts(bucket, stage6, named, before)
    stays, goes = lists.split(bucket, lists.with_additions(stage6, rules), named)
    lists.check_counts(stays, goes, rules)
    deletion.check_deletable(goes, stays)
    listed_at = made_at(args.listings / FOLDERS_FILE)
    rows = []
    for name, objects, columns in (
        (lists.KEEP_FILE, stays, lists.KEEP_COLUMNS),
        (lists.DELETE_FILE, goes, lists.DELETE_COLUMNS),
    ):
        lists.write_table(records / name, columns, lists.object_rows(objects, columns))
        total = lists.total_bytes(objects)
        rows.append(lists.list_row(records / name, len(objects), total, listed_at))
    lists.write_table(records / "folders.csv", lists.FOLDER_COLUMNS, lists.folder_rows(stays, goes))
    lists.write_table(records / LISTS_FILE, lists.LISTS_COLUMNS, rows)
    show(rows)


def run_images(project: ProjectPaths, records: Path, args: argparse.Namespace) -> None:
    """The two lists of images, and the sha256 of the delete list."""
    settings = load_stage7_cleanup(project.v2_configs_dir)
    running = running_images(read_rows(args.resources, CLOUD_COLUMNS))
    registry = read_rows(args.registry, REGISTRY_COLUMNS)
    stays, goes = images.split_images(registry, running, settings.images, settings.goes)
    rows = []
    for name, found in ((images.KEEP_FILE, stays), (images.DELETE_FILE, goes)):
        lists.write_table(records / name, images.IMAGE_COLUMNS, found)
        total = sum(int(one["bytes"]) for one in found)
        listed_at = registry[0]["measured_at_utc"]
        rows.append(lists.list_row(records / name, len(found), total, listed_at))
    lists.write_table(records / "image_lists.csv", lists.LISTS_COLUMNS, rows)
    show(rows)


def run_resources(project: ProjectPaths, records: Path, args: argparse.Namespace) -> None:
    """resources.csv: keep or delete, and why, for everything beside the bucket and the images."""
    rows = resources.resource_rows(
        read_rows(args.resources, CLOUD_COLUMNS),
        resources.read_table_sources(rows_of(args.tables)),
        [one.key for one in lists.read_list(records / lists.KEEP_FILE)],
        [one.key for one in lists.read_list(records / lists.DELETE_FILE)],
        load_stage7_cleanup(project.v2_configs_dir),
    )
    lists.write_table(records / resources.RESOURCES_FILE, resources.RESOURCE_COLUMNS, rows)
    goes = [row for row in rows if row["decision"] == resources.DELETE]
    LOGGER.info("%d resources, %d to delete", len(rows), len(goes))


def losing_objects(records: Path) -> list[lists.Listed]:
    """Every object, kept or deleted, of the folders that lose something."""
    goes = lists.read_list(records / lists.DELETE_FILE)
    losing = {lists.folder_of(one.key) for one in goes}
    stays = lists.read_list(records / lists.KEEP_FILE)
    return [one for one in (*goes, *stays) if lists.folder_of(one.key) in losing]


def run_records(records: Path, local: Path) -> None:
    """small_records.csv: what of the delete list is on this laptop, and what no rule fetches."""
    rows = record_rows(losing_objects(records), local)
    lists.write_table(records / "small_records.csv", RECORD_COLUMNS, rows)
    show(rows[-1:])


def run_records_content(records: Path, local: Path) -> bool:
    """small_records_content.csv: the files on this laptop against the hash of their objects."""
    rows = content_rows(losing_objects(records), local)
    lists.write_table(records / "small_records_content.csv", CONTENT_COLUMNS, rows)
    show(rows)
    return all(row["same_content"] == row["files"] for row in rows)


def mirror_files(
    project: ProjectPaths, records: Path
) -> tuple[Stage7Cleanup, list[lists.Listed], list[lists.Listed]]:
    """(the settings, the keep list, the files of the mirror)."""
    settings = load_stage7_cleanup(project.v2_configs_dir)
    stays = lists.read_list(records / lists.KEEP_FILE)
    named = read_named_files(
        project.results_root, load_stage6_close(project.v2_configs_dir).rollback
    )
    wanted, markers = mirror.mirror_objects(stays, named, settings.mirror)
    LOGGER.info("%d files, %d markers left out", len(wanted), len(markers))
    return settings, stays, wanted


def one_run(command: Sequence[str], folder: Path, environment: dict[str, str]) -> mirror.Run:
    """Run a process of the proof in the sandbox; its exit code and its last line."""
    done = subprocess.run(
        [*mirror.SANDBOX, *command],
        cwd=folder,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    said = [line for line in (done.stdout + done.stderr).splitlines() if line.strip()]
    for line in said:
        LOGGER.info("| %s", line)
    return mirror.Run(done.returncode, said[-1].strip() if said else "")


def run_mirror(project: ProjectPaths, records: Path, args: argparse.Namespace) -> bool:
    """The two moves on the mirror, and their rows; True if every row passed."""
    settings, stays, wanted = mirror_files(project, records)
    rules, folder = settings.mirror, args.mirror
    environment = mirror.run_environment(folder, args.checkout, args.home, rules)
    python = str(project.project_root / ".venv" / "bin" / "python")
    release = [python, "scripts/v2_release.py", "rollback", "--to"]
    wrong = mirror.wrong_files(folder, wanted)
    before, first = mirror.picture(folder), mirror.read_pointer(folder, rules)
    n_moves = mirror.count_moves(folder, rules)
    probe = one_run([python, "-c", mirror.PROBE], args.checkout, environment)
    moves = tuple(
        one_run([*release, target], args.checkout, environment)
        for target in (rules.back_to, rules.forward_to)
    )
    evidence = mirror.Evidence(
        moves=moves,
        probe=probe,
        environment=environment,
        gcloud_found=shutil.which("gcloud", path=environment["PATH"]) is not None,
        before=before,
        after=mirror.picture(folder),
        pointer_before=first,
        pointer_after=mirror.read_pointer(folder, rules),
        moves_added=mirror.count_moves(folder, rules) - n_moves,
        wrong_files=wrong,
    )
    rows = mirror.mirror_rows(evidence, wanted, stays, rules)
    lists.write_table(records / "mirror.csv", mirror.MIRROR_COLUMNS, rows)
    show(rows)
    return all(row["passed"] == "True" for row in rows)


def listed_by_the_command(project: ProjectPaths, milestone: str, state: str) -> dict[str, int]:
    """Key -> bytes of the last table that the retention command wrote in a state (a listing)."""
    folder = project.v2_records_dir(milestone) / "state_records" / state / "results"
    tables = [rows_of(path) for path in folder.glob("retention_*.csv")]
    return {row["key"]: int(row["bytes"]) for row in max(tables, key=len)}


def run_retention(project: ProjectPaths, records: Path, times: Path) -> None:
    """retention.csv and retention_rates.csv: point 9 of the task, from tables alone.

    Raises:
        ValueError: If the rule applied to the new listing does not give the command's own tables.
    """
    rules = load_stage7_cleanup(project.v2_configs_dir).retention
    stays, goes = (lists.read_list(records / name) for name in (lists.KEEP_FILE, lists.DELETE_FILE))
    day = rules.anchor.replace("-", "")
    rows = []
    for milestone, state in (("v2_s6_m2", rules.state), ("v2_s6_m3", "states/s6m3-smoke")):
        name = state.split("/")[-1]
        command = listed_by_the_command(project, milestone, name)
        found = retention.files_of_the_rule([*stays, *goes], f"{state}-{day}-a1")
        if {one.key: one.size for one in found} != command:
            raise ValueError(f"the rule gives other files than the command's own table of {state}")
        what = "what the command listed; its rule on the new listing gives the same keys and sizes"
        basis = f"results/{milestone}/state_records/{name}/results/, the largest retention table"
        rows.append(retention.retention_row(state, what, command, (stays, goes), basis))
    found = retention.files_of_the_rule([*stays, *goes], f"{rules.first_state}-{day}-a1")
    files = {one.key: one.size for one in found}
    what = "what the command would list: its rule on the new listing; it never ran here"
    basis = "objects_delete.csv and the rule, which holds for the two states above"
    rows.append(retention.retention_row(rules.first_state, what, files, (stays, goes), basis))
    lists.write_table(records / "retention.csv", retention.RETENTION_COLUMNS, rows)
    rates = retention.rate_rows(rows_of(times))
    lists.write_table(records / "retention_rates.csv", retention.RATE_COLUMNS, rates)
    show([*rows, *rates])


def run_retention_copy(project: ProjectPaths, records: Path, args: argparse.Namespace) -> bool:
    """retention_on_a_copy.csv: `--retention <anchor> --delete` on this laptop; True if it passed.

    Raises:
        FileExistsError: If the folder of the copy exists.
    """
    settings = load_stage7_cleanup(project.v2_configs_dir)
    rules, day = settings.retention, settings.retention.anchor.replace("-", "")
    objects = list(listed_objects(records).values())
    python = str(project.project_root / ".venv" / "bin" / "python")
    command = [python, "scripts/v2_tick.py", "--retention", rules.anchor, "--delete"]
    args.copy.mkdir()
    rows = []
    for state in (rules.first_state, rules.state):
        folder = args.copy / state.split("/")[-1]
        copied = [one for one in objects if one.key.startswith((f"{state}/", f"{state}-{day}-a1/"))]
        real = retention.build_copy(copied, args.local, folder)
        LOGGER.info("%s: %d objects, %d files with their content", state, len(copied), real)
        environment = mirror.run_environment(
            folder, args.checkout, args.home, replace(settings.mirror, state=state)
        )
        environment["HMREC_V2_JOB_KEY"] = retention.COPY_KEY
        named = {
            one.key: one.size for one in retention.files_of_the_rule(copied, f"{state}-{day}-a1")
        }
        before = retention.sizes_and_times(folder)
        done = one_run(command, args.checkout, environment)
        after = retention.sizes_and_times(folder)
        said = (done.status, done.last_line)
        rows.append(retention.copy_row(state, named, before, after, said))
    lists.write_table(records / "retention_on_a_copy.csv", retention.COPY_COLUMNS, rows)
    show(rows)
    return all(row["passed"] == "True" for row in rows)


def run_plan_deletion(project: ProjectPaths, records: Path, args: argparse.Namespace) -> None:
    """The checks of a deleting run, its dry run, and with --delete its requests."""
    path = records / args.list
    if path.parent != records or not path.name.startswith("objects_delete"):
        raise ValueError(f"{args.list} is no delete list of {records.name}")
    goes, stays = lists.read_list(path), lists.read_list(records / lists.KEEP_FILE)
    deletion.check_deletable(goes, stays)
    what, chosen = deletion.select(goes, args.key, args.folder)
    show(deletion.dry_run_rows(chosen))
    if not args.delete:
        sys.stdout.write(f"a dry run of {what}: nothing was deleted\n")
        return
    about = {
        "run": args.run,
        "list": path.name,
        "list_sha256": require_word(project.v2_configs_dir, path),
        "what": what,
        "started_at_utc": utc_now(),
    }
    deletion.write_plan(args.out, about, [one.key for one in chosen])


def run_soft_deleted(answers: Path, out: Path) -> None:
    """What is soft-deleted, by day, from the saved answers of `v2-soft-deleted`."""
    found = [
        row
        for path in sorted(answers.glob("*.csv"))
        for row in lists.read_table(path, versions.VERSION_COLUMNS)
    ]
    rows = versions.soft_rows(found)
    lists.write_table(out, versions.SOFT_COLUMNS, rows)
    show(rows)


def look_folder(records: Path, args: argparse.Namespace) -> Path:
    """The folder of a look's own tables: `records` itself unless the look has a name.

    Raises:
        ValueError: If the name is no plain word, or it is given for what was read BEFORE.
    """
    if not args.look:
        return records
    if not args.look.replace("_", "").isalnum() or getattr(args, "when", "") == judge.BEFORE:
        raise ValueError(f"{args.look!r} names no look after a deletion")
    return records / args.look


def run_live(records: Path, args: argparse.Namespace) -> None:
    """One row of live_service.csv: the pointer's own bytes (their sha256) and the health answer."""
    content = args.pointer.read_bytes()
    pointer, health = json.loads(content), json.loads(args.health.read_text(encoding="utf-8"))
    row = {
        "when": args.when,
        "recorded_at_utc": utc_now(),
        "pointer_sha256": hashlib.sha256(content).hexdigest(),
        "release": pointer["release"],
        "manifest_sha256": pointer["manifest_sha256"],
        "health": json.dumps(health, sort_keys=True),
    }
    append_row(look_folder(records, args) / judge.LIVE_FILE, judge.LIVE_COLUMNS, row)


def counts_sql(records: Path) -> str:
    """The statement that counts the rows of every BigQuery table that stays."""
    rows = lists.read_table(records / resources.RESOURCES_FILE, resources.RESOURCE_COLUMNS)
    names = [
        row["name"] for row in rows if (row["kind"], row["decision"]) == (TABLE, resources.KEEP)
    ]
    return " UNION ALL ".join(
        f"SELECT '{name}' AS t, COUNT(*) AS n FROM `{name}`" for name in names
    )


def objects_now(args: argparse.Namespace) -> list[lists.Listed]:
    """Every object of the bucket, from a new listing."""
    listed = lists.read_bucket(args.listings, args.loose)
    return [one for objects in listed.values() for one in objects]


def written_so_far(args: argparse.Namespace) -> list[lists.Listed]:
    """The objects of every --written file."""
    return [one for path in args.written for one in judge.written_objects(path)]


def run_step(records: Path, args: argparse.Namespace) -> bool:
    """One row of steps.csv: the bucket after a step of phase 2; True if it holds what it must."""
    both = tuple(lists.read_list(records / name) for name in (lists.KEEP_FILE, lists.DELETE_FILE))
    gone = steps.Gone(tuple(args.gone_key), tuple(args.gone_folder), tuple(args.gone_week))
    listed_at = made_at(args.listings / FOLDERS_FILE)
    changes = (gone, written_so_far(args))
    row = steps.step_row(args.name, objects_now(args), (both[0], both[1]), changes, listed_at)
    append_row(records / steps.STEPS_FILE, steps.STEP_COLUMNS, row)
    show([row])
    return row["passed"] == "True"


def run_written(records: Path, args: argparse.Namespace) -> None:
    """written.csv, or another file of its form: what a step of phase 2 wrote into the bucket."""
    keys = args.keys.read_text(encoding="utf-8").split()
    known = set(listed_objects(records))
    rows = judge.written_rows(keys, objects_now(args), known, args.by)
    lists.write_table(args.out, WRITTEN_COLUMNS, rows)
    show(rows)


def run_second_list(records: Path, args: argparse.Namespace) -> None:
    """objects_delete_second.csv, and its row with the sha256 that the user's word must name."""
    folders = lists.read_table(records / "folders.csv", lists.FOLDER_COLUMNS)
    written = judge.written_objects(args.written)
    goes = lists.second_list(written, objects_now(args), folders)
    deletion.check_deletable(goes, lists.read_list(records / lists.KEEP_FILE))
    path = records / SECOND_FILE
    lists.write_table(path, lists.DELETE_COLUMNS, lists.object_rows(goes, lists.DELETE_COLUMNS))
    listed_at = made_at(args.listings / FOLDERS_FILE)
    rows = [lists.list_row(path, len(goes), lists.total_bytes(goes), listed_at)]
    lists.write_table(records / SECOND_LISTS_FILE, lists.LISTS_COLUMNS, rows)
    show(rows)


def run_bucket_after(project: ProjectPaths, records: Path, args: argparse.Namespace) -> None:
    """bucket_after.csv: what the bucket holds at the end, by folder."""
    price = load_stage6_close(project.v2_configs_dir).usd_per_gib_month
    listed_at = made_at(args.listings / FOLDERS_FILE)
    rows = lists.holds_rows(objects_now(args), written_so_far(args), price, listed_at)
    lists.write_table(records / lists.HOLDS_FILE, lists.HOLDS_COLUMNS, rows)
    show(rows)


def run_registry_after(records: Path, listing: Path) -> None:
    """registry_after.csv: what the registry holds at the end."""
    registry = parse_images(listing.read_text(encoding="utf-8").splitlines())
    rows = images.after_rows(registry, made_at(listing))
    lists.write_table(records / images.AFTER_FILE, images.AFTER_COLUMNS, rows)
    show(rows)


def run_judge(project: ProjectPaths, records: Path, args: argparse.Namespace) -> bool:
    """The rows that can be judged by now, into the look's after.csv; True if they held.

    The last look (no --look) writes it once every row can be judged; an earlier one writes what it
    could judge.
    """
    settings = load_stage7_cleanup(project.v2_configs_dir)
    look = look_folder(records, args)
    incidents = look / judge.INCIDENTS_FILE
    asked = made_at(incidents) if incidents.exists() else ""
    rows = judge.judge_rows(
        records, (objects_now(args), written_so_far(args)), settings, asked, look
    )
    show(rows)
    missing = sorted(set(settings.after.rows) - {row["row"] for row in rows})
    if missing:
        sys.stdout.write(f"not judged yet: {', '.join(missing)}\n")
    if args.look or not missing:
        lists.write_table(look / judge.AFTER_FILE, AFTER_COLUMNS, rows)
    return all(row["passed"] == "True" for row in rows)


def run_goes(project: ProjectPaths, records: Path, args: argparse.Namespace) -> None:
    """Stop unless a resource is to be deleted, by the committed table and by the user's word.

    Raises:
        ValueError: If one of them does not say so.
    """
    require_word(project.v2_configs_dir, records / lists.DELETE_FILE)
    rows = lists.read_table(records / resources.RESOURCES_FILE, resources.RESOURCE_COLUMNS)
    found = [row for row in rows if (row["kind"], row["name"]) == (args.kind, args.name)]
    if len(found) != 1 or found[0]["decision"] != resources.DELETE:
        raise ValueError(f"{resources.RESOURCES_FILE} does not say that {args.name} goes")


def listed_objects(records: Path) -> dict[str, lists.Listed]:
    """Key -> its row of the keep list or of the delete list."""
    names = (lists.KEEP_FILE, lists.DELETE_FILE)
    return {one.key: one for name in names for one in lists.read_list(records / name)}


def wanted_keys(records: Path, keys: Path) -> list[lists.Listed]:
    """The rows of the keys in a file, one a line.

    Raises:
        ValueError: If one is on neither list, or is a marker.
    """
    listed = listed_objects(records)
    wanted = keys.read_text(encoding="utf-8").split()
    wrong = [key for key in wanted if key not in listed or key.endswith("/")]
    if wrong or not wanted:
        raise ValueError(f"{len(wrong)} of {len(wanted)} keys are no files of the lists")
    return [listed[key] for key in wanted]


def run_plan_fetch(records: Path, args: argparse.Namespace) -> None:
    """The requests of a download: an address and a target each; a file that is there is skipped."""
    chosen = [
        one for one in wanted_keys(records, args.keys) if not (args.target / one.key).exists()
    ]
    lines = [
        f'url = "{deletion.OBJECTS}{quote(one.key, safe="")}?alt=media"\n'
        f'output = "{args.target / one.key}"\n'
        for one in chosen
    ]
    if lines:
        (args.out / "requests-000").write_text("".join(lines), encoding="utf-8")
    LOGGER.info("%d files to fetch, %d bytes", len(chosen), lists.total_bytes(chosen))


def read_answers(folder: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """The two answers of operate.sh about one object: what is live, what is soft-deleted."""
    live, deleted = (json.loads((folder / name).read_text()) for name in ("live", "deleted"))
    return live, deleted


def run_plan_restore(records: Path, args: argparse.Namespace) -> None:
    """Which version comes back, and which live one it may replace (three words on stdout).

    Raises:
        ValueError: If the key is on neither list, or nothing fits (versions.restore_plan).
    """
    name = lists.without_number(args.key)
    kept = {one.key for one in lists.read_list(records / lists.KEEP_FILE)}
    listed = listed_objects(records).get(name)
    if listed is None:
        raise ValueError(f"{name} is on neither list")
    answers = read_answers(args.answers)
    plan = versions.restore_plan(args.key, listed, name in kept, *answers)
    sys.stdout.write(" ".join(plan) + "\n")


def run_check_fetch(records: Path, args: argparse.Namespace) -> bool:
    """Every fetched file has the size and the hash of its object; True if so."""
    wanted = wanted_keys(records, args.keys)
    wrong = mirror.wrong_files(args.target, wanted)
    LOGGER.info("%d files, %d missing or different", len(wanted), len(wrong))
    return not wrong


def main() -> int:
    """Run one command; exit code 1 if a check of it did not pass."""
    args = parse_args()
    setup_logging(logging.INFO)
    project = get_paths()
    records = project.v2_records_dir(RECORDS)
    passed = True
    match args.command:
        case "differences":
            run_differences(project, records, args.made)
        case "objects":
            run_objects(project, records, args)
        case "images":
            run_images(project, records, args)
        case "resources":
            run_resources(project, records, args)
        case "records":
            run_records(records, args.local)
        case "records-content":
            passed = run_records_content(records, args.local)
        case "mirror-keys":
            _, _, wanted = mirror_files(project, records)
            args.out.write_text("".join(f"{one.key}\n" for one in wanted), encoding="utf-8")
        case "mirror-run":
            passed = run_mirror(project, records, args)
        case "retention":
            run_retention(project, records, args.times)
        case "retention-copy":
            passed = run_retention_copy(project, records, args)
        case "soft-deleted":
            run_soft_deleted(args.answers, args.out)
        case "live":
            run_live(records, args)
        case "counts-sql":
            sys.stdout.write(counts_sql(records) + "\n")
        case "counts":
            rows = judge.count_rows(args.answer.read_text(encoding="utf-8"), args.when, utc_now())
            table = look_folder(records, args) / judge.COUNTS_FILE
            append_rows(table, judge.COUNT_COLUMNS, rows)
            show(rows)
        case "step":
            passed = run_step(records, args)
        case "written":
            run_written(records, args)
        case "second-list":
            run_second_list(records, args)
        case "bucket-after":
            run_bucket_after(project, records, args)
        case "registry-after":
            run_registry_after(records, args.listing)
        case "judge":
            passed = run_judge(project, records, args)
        case "plan-deletion":
            run_plan_deletion(project, records, args)
        case "record-deletion":
            row = deletion.record_run(args.out, records, utc_now())
            show([row])
            passed = row["failed"] == row["not_answered"] == "0"
        case "plan-fetch":
            run_plan_fetch(records, args)
        case "check-fetch":
            passed = run_check_fetch(records, args)
        case "plan-restore":
            run_plan_restore(records, args)
        case "object-state":
            state = versions.object_state(args.key, *read_answers(args.answers), utc_now())
            sys.stdout.write(lists.table_text(OBJECT_STATE_COLUMNS, [state]))
        case "instances":
            rows = versions.instance_rows(json.loads(sys.stdin.read() or "[]"))
            sys.stdout.write(lists.table_text(INSTANCE_COLUMNS, rows))
        case "goes":
            run_goes(project, records, args)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
