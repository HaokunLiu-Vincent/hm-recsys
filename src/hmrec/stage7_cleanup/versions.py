"""One object of the bucket, its soft-deleted versions, and the way back (v2-s7-m0).

An object that is deleted from a bucket with soft delete stays for a few days as a version that can
be listed and restored, but not read. Each version has a generation, a number of its own. The two
answers below are Cloud Storage's own (`objects.list`, once for what is live and once for what is
soft-deleted), asked by a prefix; only the rows whose name is the whole key count.

It also reads the log lines of the live service: which instance loaded its release when. Nothing
here calls the cloud. This module imports neither polars, torch nor lightgbm.
"""

from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import quote

from hmrec.stage7_cleanup.after import NO, YES, when
from hmrec.stage7_cleanup.lists import Listed

# As infra/operate.sh v2-soft-deleted prints a soft-deleted version.
VERSION_COLUMNS = (
    "key",
    "bytes",
    "crc32c",
    "generation",
    "deleted_at_utc",
    "restorable_until_utc",
)
SOFT_COLUMNS = (
    "deleted_on_utc",
    "versions",
    "bytes",
    "shortest_days",
    "longest_days",
    "all_gone_for_good_at_utc",
)
IN_ALL, DAY_SECONDS = "in all", 86400
LOADED, REQUEST = "release_loaded", "request"
NOT_THERE = "0"


def versions_of(answer: Mapping[str, Any], key: str) -> list[Mapping[str, Any]]:
    """The rows of an answer that are this object, oldest generation first."""
    found = [one for one in answer.get("items", []) if one["name"] == key]
    return sorted(found, key=lambda one: int(one["generation"]))


def object_state(
    key: str, live: Mapping[str, Any], deleted: Mapping[str, Any], looked_at: str
) -> dict[str, str]:
    """One look at an object, in the columns OBJECT_STATE_COLUMNS of the checks.

    Args:
        key: The whole key.
        live: The answer for the live objects.
        deleted: The answer for the soft-deleted ones.
        looked_at: When they were asked for, in UTC.
    """
    current, gone = versions_of(live, key), versions_of(deleted, key)
    return {
        "looked_at_utc": looked_at,
        "key": key,
        "live": YES if current else NO,
        "bytes": str(current[0]["size"]) if current else "",
        "crc32c": str(current[0]["crc32c"]) if current else "",
        "soft_deleted_versions": str(len(gone)),
        "restorable_until_utc": str(gone[-1]["hardDeleteTime"]) if gone else "",
    }


def restore_plan(
    key: str, listed: Listed, is_kept: bool, live: Mapping[str, Any], deleted: Mapping[str, Any]
) -> tuple[str, str, str]:
    """(the key as an address has it, the version to restore, the live version it may replace).

    The version is the newest soft-deleted one with the bytes and the crc32c of the lists. The
    third number is 0 if nothing is live: the restore then only happens if that is still so.

    Raises:
        ValueError: If no such version is left, if the listed object is live already, or if another
            object is live and the key is not on the keep list.
    """
    wanted = (str(listed.size), listed.crc32c)
    current = versions_of(live, key)
    if current and (str(current[0]["size"]), current[0]["crc32c"]) == wanted:
        raise ValueError(f"{key} is there, as the lists name it: nothing to restore")
    if current and not is_kept:
        raise ValueError(f"another object is live as {key}, which is not on the keep list")
    fitting = [
        one for one in versions_of(deleted, key) if (str(one["size"]), one["crc32c"]) == wanted
    ]
    if not fitting:
        raise ValueError(f"no soft-deleted version of {key} has the bytes and the hash of the list")
    replaced = str(current[0]["generation"]) if current else NOT_THERE
    return quote(key, safe=""), str(fitting[-1]["generation"]), replaced


def soft_rows(versions: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
    """What is soft-deleted in the bucket, by the day of the deletion, and in all.

    The bucket's own setting is the owner's to read. What it was when an object was deleted can be
    seen of the object: the time from its deletion to the day it goes for good.

    Args:
        versions: The versions that `v2-soft-deleted` printed (VERSION_COLUMNS). A version that two
            questions both named counts once.
    """
    known = {(one["key"], one["generation"]): one for one in versions}
    days: dict[str, list[Mapping[str, str]]] = {}
    for one in known.values():
        days.setdefault(one["deleted_at_utc"][:10], []).append(one)
    rows = []
    for name, found in (*sorted(days.items()), (IN_ALL, list(known.values()))):
        lasting = [
            (when(one["restorable_until_utc"]) - when(one["deleted_at_utc"])).total_seconds()
            for one in found
        ]
        rows.append(
            {
                "deleted_on_utc": name,
                "versions": str(len(found)),
                "bytes": str(sum(int(one["bytes"]) for one in found)),
                "shortest_days": f"{min(lasting, default=0) / DAY_SECONDS:.3f}",
                "longest_days": f"{max(lasting, default=0) / DAY_SECONDS:.3f}",
                "all_gone_for_good_at_utc": max(
                    (one["restorable_until_utc"] for one in found), default=""
                ),
            }
        )
    return rows


def instance_rows(entries: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    """The instances behind some log lines of the service, in the order they were first seen.

    Args:
        entries: Lines "release loaded" and "request" of the service, in any order: timestamp,
            labels.instanceId, jsonPayload. An instance is named by a number, not by its id.
    """
    instances: dict[str, list[Mapping[str, Any]]] = {}
    for entry in sorted(entries, key=lambda one: str(one["timestamp"])):
        instances.setdefault(str(entry["labels"]["instanceId"]), []).append(entry)
    rows = []
    for number, lines in enumerate(instances.values(), start=1):
        loads = [one for one in lines if one["jsonPayload"]["hmrec_log"] == LOADED]
        answers = [one for one in lines if one["jsonPayload"]["hmrec_log"] == REQUEST]
        rows.append(
            {
                "instance": str(number),
                "loaded_at_utc": str(loads[0]["timestamp"]) if loads else "",
                "release": str(loads[-1]["jsonPayload"]["release"]) if loads else "",
                "answers": str(len(answers)),
                "first_answer_at_utc": str(answers[0]["timestamp"]) if answers else "",
            }
        )
    return rows
