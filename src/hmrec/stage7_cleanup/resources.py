"""The other resources of the cloud: what stays, what goes, and why (v2-s7-m0).

One row per resource of `infra/operate.sh v2-cloud-resources`. A BigQuery table of v2 holds no data:
it reads parquet files of the v2 bucket. So a table goes if one of the files it reads goes
(`v2-bq-table-sources` says which keys it names, with a wildcard for the parts of a folder).

This module imports neither polars, torch nor lightgbm.
"""

from collections.abc import Mapping, Sequence
from fnmatch import fnmatchcase

from hmrec.stage6_close.resources import TABLE
from hmrec.stage7_cleanup.settings import Stage7Cleanup

RESOURCES_FILE = "resources.csv"
RESOURCE_COLUMNS = (
    "kind",
    "name",
    "state",
    "created_at_utc",
    "detail",
    "reads",
    "files_kept",
    "files_deleted",
    "decision",
    "why",
)
KEEP, DELETE = "keep", "delete"


def files_read(keys: Sequence[str], listed: Sequence[str]) -> int:
    """How many of the listed keys a table reads; a wildcard stands for any text."""
    return sum(any(fnmatchcase(key, pattern) for pattern in keys) for key in listed)


def table_decision(
    keys: Sequence[str], kept: Sequence[str], deleted: Sequence[str]
) -> dict[str, str]:
    """What a table reads, and whether it goes.

    Raises:
        ValueError: If it reads no file of the bucket.
    """
    n_kept, n_deleted = files_read(keys, kept), files_read(keys, deleted)
    if not n_kept + n_deleted:
        raise ValueError(f"a table reads no file of the bucket: {list(keys)}")
    return {
        "reads": " ".join(keys),
        "files_kept": str(n_kept),
        "files_deleted": str(n_deleted),
        "decision": DELETE if n_deleted else KEEP,
        "why": "it reads a deleted file" if n_deleted else "",
    }


def resource_rows(
    resources: Sequence[Mapping[str, str]],
    tables: Mapping[str, Sequence[str]],
    kept: Sequence[str],
    deleted: Sequence[str],
    settings: Stage7Cleanup,
) -> list[dict[str, str]]:
    """resources.csv: one row per resource, with keep or delete and why.

    Args:
        resources: The rows of `v2-cloud-resources`.
        tables: BigQuery table -> the keys it names (with wildcards).
        kept: The keys of the keep list.
        deleted: The keys of the delete list.
        settings: What goes by its name, and why the rest of a kind stays.

    Raises:
        ValueError: If a resource to delete does not exist, or a kind has no reason to stay.
    """
    by_name = {(one.kind, one.name): one.why for one in settings.goes}
    absent = set(by_name) - {(one["kind"], one["name"]) for one in resources}
    if absent:
        raise ValueError(f"to be deleted, but not there: {sorted(absent)}")
    rows = []
    for one in resources:
        kind, why = one["kind"], by_name.get((one["kind"], one["name"]))
        decided = {"decision": KEEP if why is None else DELETE, "why": why or ""}
        if kind == TABLE:
            decided = table_decision(tables[one["name"]], kept, deleted)
        if decided["decision"] == KEEP:
            if kind not in settings.stays:
                raise ValueError(f"no reason is written why a {kind} stays")
            decided["why"] = settings.stays[kind]
        rows.append(
            {column: decided.get(column, one.get(column, "")) for column in RESOURCE_COLUMNS}
        )
    return rows


def read_table_sources(rows: Sequence[Mapping[str, str]]) -> dict[str, list[str]]:
    """BigQuery table -> its keys, from the rows (table, key) of `v2-bq-table-sources`."""
    tables: dict[str, list[str]] = {}
    for one in rows:
        tables.setdefault(one["table"], []).append(one["key"])
    return tables
