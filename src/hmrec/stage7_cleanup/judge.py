"""The checks after the deletion: which committed table each row is judged from (v2-s7-m0).

hmrec.stage7_cleanup.after says when a rule holds. This module reads what it needs from
results/v2_s7_m0/, where the answers of the read-only commands of infra/operate.sh are saved as
tables, and from one new listing of the bucket with the names of what phase 2 itself wrote into it
(written.csv at the end). A row whose tables are not there yet is left out: so the rows of the
bucket and of the live service are judged before anything else is deleted, and all of them at the
end.

    deletions.csv          every deleting run (hmrec.stage7_cleanup.deletion)
    live_service.csv       the pointer and the health answer, before and after
    service_check.csv      the answers of the live service (scripts/v2_service_check.py)
    service_instances.csv  the instances that answered them (v2-service-instances)
    restore_test.csv       four looks at one object (v2-object-state)
    registry_images.csv    the registry after the deletion (scripts/v2_stage6_close.py images)
    cloud_resources.csv    the services, jobs, policies and tables after it
    table_counts.csv       the rows of every kept BigQuery table, before and after
    incidents.csv          the incidents of the alert policies (v2-incidents)

Nothing here calls the cloud. This module imports neither polars, torch nor lightgbm.
"""

import csv
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from hmrec.stage6_close.images import IMAGE_COLUMNS as REGISTRY_COLUMNS
from hmrec.stage6_close.resources import RESOURCE_COLUMNS as CLOUD_COLUMNS
from hmrec.stage7_cleanup import after, images, lists
from hmrec.stage7_cleanup.deletion import RUN_COLUMNS, RUNS_FILE
from hmrec.stage7_cleanup.lists import Listed
from hmrec.stage7_cleanup.resources import RESOURCE_COLUMNS, RESOURCES_FILE
from hmrec.stage7_cleanup.settings import Stage7Cleanup

RESTORE_FILE = "restore_test.csv"
LIVE_FILE, ANSWERS_FILE = "live_service.csv", "service_check.csv"
INSTANCES_FILE = "service_instances.csv"
REGISTRY_FILE, CLOUD_FILE = "registry_images.csv", "cloud_resources.csv"
COUNTS_FILE, INCIDENTS_FILE = "table_counts.csv", "incidents.csv"
AFTER_FILE = "after.csv"
LIVE_COLUMNS = (
    "when",
    "recorded_at_utc",
    "pointer_sha256",
    "release",
    "manifest_sha256",
    "health",
)
COUNT_COLUMNS = ("when", "counted_at_utc", "table", "rows")
# As infra/operate.sh v2-incidents prints them.
INCIDENT_COLUMNS = ("policy", "opened_at_utc", "closed_at_utc", "state", "resource", "note", "run")
BEFORE, AFTER = "before", "after"


def any_rows(path: Path) -> list[dict[str, str]]:
    """The rows of a table of another package, whatever its columns."""
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def one_of(rows: Sequence[Mapping[str, str]], when: str) -> Mapping[str, str]:
    """The one row of a time ("before" or "after").

    Raises:
        ValueError: If there is none, or more than one.
    """
    found = [row for row in rows if row["when"] == when]
    if len(found) != 1:
        raise ValueError(f"{len(found)} rows of the live service say {when!r}, not one")
    return found[0]


def counts_of(rows: Sequence[Mapping[str, str]], when: str) -> dict[str, int]:
    """Table -> its rows, at one time."""
    return {row["table"]: int(row["rows"]) for row in rows if row["when"] == when}


def count_rows(answer: str, when: str, counted_at: str) -> list[dict[str, str]]:
    """The rows of table_counts.csv from the answer of `v2-bq-query`.

    Args:
        answer: Its lines: the bytes it processed, then a JSON object a row with `t`, the table's
            name, and `n`, its rows.
        when: "before" or "after".
        counted_at: The time, in UTC.
    """
    rows = [json.loads(line) for line in answer.splitlines() if line.startswith("{")]
    return [
        {"when": when, "counted_at_utc": counted_at, "table": str(row["t"]), "rows": str(row["n"])}
        for row in rows
    ]


def written_rows(
    keys: Sequence[str], now: Sequence[Listed], known: set[str], step: str
) -> list[dict[str, str]]:
    """The rows of written.csv: objects that a step of phase 2 wrote, as they are listed now.

    Raises:
        ValueError: If one is not in the bucket, or is on one of the two lists: then it is no new
            object.
    """
    listed = {one.key: one for one in now}
    wrong = [key for key in keys if key not in listed or key in known]
    if wrong:
        raise ValueError(f"{wrong[0]} is not in the bucket, or is no new object")
    return [
        {
            "key": key,
            "bytes": str(listed[key].size),
            "crc32c": listed[key].crc32c,
            "written_by": step,
        }
        for key in keys
    ]


def written_objects(path: Path) -> list[Listed]:
    """The objects of written.csv."""
    rows = lists.read_table(path, after.WRITTEN_COLUMNS)
    return [Listed(row["key"], int(row["bytes"]), "", row["crc32c"]) for row in rows]


def judge_rows(
    records: Path,
    bucket: tuple[Sequence[Listed], Sequence[Listed]],
    settings: Stage7Cleanup,
    incidents_at: str,
) -> list[dict[str, str]]:
    """Every row of the config whose tables are there, judged, in the config's order.

    Args:
        records: results/v2_s7_m0/.
        bucket: (its objects from a new listing, those that phase 2 wrote, named one by one).
        settings: configs/v2/stage7_cleanup.yaml.
        incidents_at: When the incidents were asked for, in UTC: the last check.
    """
    rules = settings.after

    def table(name: str, columns: Sequence[str]) -> list[dict[str, str]]:
        return lists.read_table(records / name, columns)

    def runs() -> list[dict[str, str]]:
        return table(RUNS_FILE, RUN_COLUMNS)

    def restored() -> Listed:
        goes = lists.read_list(records / lists.DELETE_FILE)
        return next(one for one in goes if one.key == settings.restore_test)

    def decided() -> list[dict[str, str]]:
        return table(RESOURCES_FILE, RESOURCE_COLUMNS)

    def cloud() -> list[dict[str, str]]:
        return table(CLOUD_FILE, CLOUD_COLUMNS)

    def digests(name: str, columns: Sequence[str]) -> list[str]:
        return [row["digest"] for row in table(name, columns)]

    judges: dict[str, tuple[tuple[str, ...], Callable[[], after.SEEN]]] = {
        "the_bucket": (
            (lists.KEEP_FILE,),
            lambda: after.bucket_seen(
                bucket[0], lists.read_list(records / lists.KEEP_FILE), bucket[1]
            ),
        ),
        "the_pointer": (
            (LIVE_FILE,),
            lambda: after.pointer_seen(
                *(one_of(table(LIVE_FILE, LIVE_COLUMNS), when) for when in (BEFORE, AFTER))
            ),
        ),
        "the_answers": (
            (ANSWERS_FILE,),
            lambda: after.answers_seen(any_rows(records / ANSWERS_FILE), rules.service_questions),
        ),
        "a_new_instance": (
            (INSTANCES_FILE, RUNS_FILE),
            lambda: after.instance_seen(
                table(INSTANCES_FILE, after.INSTANCE_COLUMNS),
                max(row["ended_at_utc"] for row in runs()),
            ),
        ),
        "the_restore": (
            (RESTORE_FILE,),
            lambda: after.restore_seen(table(RESTORE_FILE, after.OBJECT_STATE_COLUMNS), restored()),
        ),
        "the_registry": (
            (REGISTRY_FILE,),
            lambda: after.registry_seen(
                digests(REGISTRY_FILE, REGISTRY_COLUMNS),
                digests(images.KEEP_FILE, images.IMAGE_COLUMNS),
            ),
        ),
        "services_and_jobs": ((CLOUD_FILE,), lambda: after.services_seen(decided(), cloud())),
        "what_is_gone": ((CLOUD_FILE,), lambda: after.gone_seen(decided(), cloud())),
        "the_tables": (
            (COUNTS_FILE,),
            lambda: after.tables_seen(
                *(counts_of(table(COUNTS_FILE, COUNT_COLUMNS), when) for when in (BEFORE, AFTER))
            ),
        ),
        "the_policies": (
            (CLOUD_FILE,),
            lambda: after.policies_seen(decided(), cloud(), rules.alert_policies),
        ),
        "no_incident": (
            (INCIDENTS_FILE, RUNS_FILE),
            lambda: after.incidents_seen(
                table(INCIDENTS_FILE, INCIDENT_COLUMNS),
                min(row["started_at_utc"] for row in runs()),
                incidents_at,
            ),
        ),
    }
    seen = {
        name: judge()
        for name, (files, judge) in judges.items()
        if all((records / file).exists() for file in files)
    }
    return after.after_rows(rules.rows, seen)
