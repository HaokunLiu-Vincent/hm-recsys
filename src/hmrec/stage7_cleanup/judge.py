"""The checks after the deletion: which committed table each row is judged from (v2-s7-m0).

hmrec.stage7_cleanup.after says when a rule holds. This module reads what it needs from
results/v2_s7_m0/, where the answers of the read-only commands of infra/operate.sh are saved as
tables, and from one new listing of the bucket with the names of what phase 2 itself wrote into it
(written.csv at the end). A row whose tables are not there yet is left out: so the rows of the
bucket and of the live service are judged before anything else is deleted, and all of them at the
end.

There is more than one LOOK after a deletion: one when the bucket's list is gone, and the last one
when the images and the second small list are gone too. An earlier look keeps its own tables in a
folder of its own below results/v2_s7_m0/ (marked * below), so that no look replaces another; what
was read before the first deletion is always the milestone's own table.

    deletions.csv          every deleting run (hmrec.stage7_cleanup.deletion)
    live_service.csv       * the pointer and the health answer, before and after
    service_check.csv      * the answers of the live service (scripts/v2_service_check.py)
    service_instances.csv  * the instances that answered them (v2-service-instances)
    restore_test.csv       four looks at one object (v2-object-state)
    registry_images.csv    * the registry after the deletion (scripts/v2_stage6_close.py images)
    cloud_resources.csv    * the services, jobs, policies and tables after it
    table_counts.csv       * the rows of every kept BigQuery table, before and after
    incidents.csv          * the incidents of the alert policies (v2-incidents)

Nothing here calls the cloud. This module imports neither polars, torch nor lightgbm.
"""

import csv
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from hmrec.stage6_close.images import IMAGE_COLUMNS as REGISTRY_COLUMNS
from hmrec.stage6_close.resources import RESOURCE_COLUMNS as ANSWER_COLUMNS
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
# As scripts/v2_stage6_close.py resources writes the table: what the cloud answered, and when.
CLOUD_COLUMNS = (*ANSWER_COLUMNS, "measured_at_utc")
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
    look: Path,
) -> list[dict[str, str]]:
    """Every row of the config whose tables are there, judged, in the config's order.

    Args:
        records: results/v2_s7_m0/.
        bucket: (its objects from a new listing, those that phase 2 wrote, named one by one).
        settings: configs/v2/stage7_cleanup.yaml.
        incidents_at: When the incidents were asked for, in UTC: the last check.
        look: The folder of this look's own tables; `records` itself for the last look.
    """
    rules, table = settings.after, lists.read_table

    def runs() -> list[dict[str, str]]:
        return table(records / RUNS_FILE, RUN_COLUMNS)

    def restored() -> Listed:
        goes = lists.read_list(records / lists.DELETE_FILE)
        return next(one for one in goes if one.key == settings.restore_test)

    def decided() -> list[dict[str, str]]:
        return table(records / RESOURCES_FILE, RESOURCE_COLUMNS)

    def cloud() -> list[dict[str, str]]:
        return table(look / CLOUD_FILE, CLOUD_COLUMNS)

    def digests(path: Path, columns: Sequence[str]) -> list[str]:
        return [row["digest"] for row in table(path, columns)]

    def live(folder: Path, when: str) -> Mapping[str, str]:
        return one_of(table(folder / LIVE_FILE, LIVE_COLUMNS), when)

    def counts(folder: Path, when: str) -> dict[str, int]:
        return counts_of(table(folder / COUNTS_FILE, COUNT_COLUMNS), when)

    judges: dict[str, tuple[tuple[Path, ...], Callable[[], after.SEEN]]] = {
        "the_bucket": (
            (records / lists.KEEP_FILE,),
            lambda: after.bucket_seen(
                bucket[0], lists.read_list(records / lists.KEEP_FILE), bucket[1]
            ),
        ),
        "the_pointer": (
            (records / LIVE_FILE, look / LIVE_FILE),
            lambda: after.pointer_seen(live(records, BEFORE), live(look, AFTER)),
        ),
        "the_answers": (
            (look / ANSWERS_FILE,),
            lambda: after.answers_seen(any_rows(look / ANSWERS_FILE), rules.service_questions),
        ),
        "a_new_instance": (
            (look / INSTANCES_FILE, records / RUNS_FILE),
            lambda: after.instance_seen(
                table(look / INSTANCES_FILE, after.INSTANCE_COLUMNS),
                max(row["ended_at_utc"] for row in runs()),
            ),
        ),
        "the_restore": (
            (records / RESTORE_FILE,),
            lambda: after.restore_seen(
                table(records / RESTORE_FILE, after.OBJECT_STATE_COLUMNS), restored()
            ),
        ),
        "the_registry": (
            (look / REGISTRY_FILE,),
            lambda: after.registry_seen(
                digests(look / REGISTRY_FILE, REGISTRY_COLUMNS),
                digests(records / images.KEEP_FILE, images.IMAGE_COLUMNS),
            ),
        ),
        "services_and_jobs": (
            (look / CLOUD_FILE,),
            lambda: after.services_seen(decided(), cloud()),
        ),
        "what_is_gone": ((look / CLOUD_FILE,), lambda: after.gone_seen(decided(), cloud())),
        "the_tables": (
            (records / COUNTS_FILE, look / COUNTS_FILE),
            lambda: after.tables_seen(counts(records, BEFORE), counts(look, AFTER)),
        ),
        "the_policies": (
            (look / CLOUD_FILE,),
            lambda: after.policies_seen(decided(), cloud(), rules.alert_policies),
        ),
        "no_incident": (
            (look / INCIDENTS_FILE, records / RUNS_FILE),
            lambda: after.incidents_seen(
                table(look / INCIDENTS_FILE, INCIDENT_COLUMNS),
                min(row["started_at_utc"] for row in runs()),
                incidents_at,
            ),
        ),
    }
    seen = {
        name: judge()
        for name, (files, judge) in judges.items()
        if all(file.exists() for file in files)
    }
    return after.after_rows(rules.rows, seen)
