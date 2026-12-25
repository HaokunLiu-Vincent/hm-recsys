"""The rows of the checks after the deletion, judged from what was read (v2-s7-m0).

The rules are `after.rows` of configs/v2/stage7_cleanup.yaml, committed before phase 2. Each
function below takes what a read-only command answered before and after, and returns whether the
rule holds and what was seen. A row that fails stops the milestone; no rule is changed after it.

Nothing here calls the cloud. This module imports neither polars, torch nor lightgbm.
"""

from collections.abc import Mapping, Sequence
from datetime import datetime

from hmrec.stage6_close.resources import JOB, POLICY, SCHEDULER, SERVICE
from hmrec.stage7_cleanup.lists import Listed
from hmrec.stage7_cleanup.resources import DELETE, KEEP

AFTER_COLUMNS = ("row", "rule", "seen", "passed")
# What phase 2 itself wrote into the bucket: each object, and which step wrote it.
WRITTEN_COLUMNS = ("key", "bytes", "crc32c", "written_by")
# One look at one object: live or not, and its soft-deleted versions (`v2-object-state`).
OBJECT_STATE_COLUMNS = (
    "looked_at_utc",
    "key",
    "live",
    "bytes",
    "crc32c",
    "soft_deleted_versions",
    "restorable_until_utc",
)
# One instance of the live service in its log (`v2-service-instances`).
INSTANCE_COLUMNS = ("instance", "loaded_at_utc", "release", "answers", "first_answer_at_utc")
YES, NO = "yes", "no"
SEEN = tuple[bool, str]


def when(text: str) -> datetime:
    """A UTC time of a listing or a table."""
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def bucket_seen(
    now: Sequence[Listed], stays: Sequence[Listed], written: Sequence[Listed], what: str = "kept"
) -> SEEN:
    """The bucket holds the keep list, unchanged, and beside it only what phase 2 wrote.

    Args:
        now: Every object of the bucket (hmrec.stage7_cleanup.lists.read_bucket).
        stays: The committed keep list.
        written: The objects that phase 2 wrote into kept folders, named one by one. A kept object
            that phase 2 wrote anew is not allowed: it would count as changed.
        what: The word for the objects that must be there. During phase 2 these are the listed
            ones that no step has deleted yet (hmrec.stage7_cleanup.steps).
    """
    found = {one.key: (one.size, one.crc32c) for one in now}
    kept = {one.key: (one.size, one.crc32c) for one in stays}
    named = {one.key: (one.size, one.crc32c) for one in written}
    missing = sorted(set(kept) - set(found))
    changed = sorted(key for key in set(kept) & set(found) if kept[key] != found[key])
    others = sorted(key for key in set(found) - set(kept) if named.get(key) != found[key])
    ghosts = sorted(set(named) - set(found))
    first = next(iter([*missing, *changed, *others, *ghosts]), "")
    text = (
        f"{len(found)} objects: {len(kept) - len(missing) - len(changed)} of {len(kept)} {what} "
        f"ones unchanged, {len(missing)} missing, {len(changed)} changed; {len(named)} written by "
        f"phase 2; {len(others)} others" + (f"; the first: {first}" if first else "")
    )
    return not (missing or changed or others or ghosts), text


def pointer_seen(before: Mapping[str, str], after: Mapping[str, str]) -> SEEN:
    """The pointer, the release and the health answer are as before (rows of live_service.csv)."""
    names = ("pointer_sha256", "release", "manifest_sha256", "health")
    other = [name for name in names if before[name] != after[name]]
    text = f"release {after['release']}, pointer {after['pointer_sha256']}"
    return not other, text + (f"; other than before: {', '.join(other)}" if other else "")


def answers_seen(rows: Sequence[Mapping[str, str]], questions: int) -> SEEN:
    """The live service answered every question as the serving form says (service_check.csv)."""
    passed = sum(row["passed"] == "True" for row in rows)
    return passed == len(rows) == questions, f"{passed} of {len(rows)} answers as expected"


def instance_seen(instances: Sequence[Mapping[str, str]], last_deleted_at: str) -> SEEN:
    """Every instance that answered the check loaded its release after the last deletion.

    An instance writes one line "release loaded" when it has read the pointer, the manifest and the
    serving form; an instance that lived through the deletion would have written it before.

    Args:
        instances: The instances that answered during the check (INSTANCE_COLUMNS).
        last_deleted_at: When the last deleting run of the bucket ended.
    """
    answered = [one for one in instances if int(one["answers"])]
    late = [one for one in answered if when(one["loaded_at_utc"]) > when(last_deleted_at)]
    loads = ", ".join(one["loaded_at_utc"] for one in answered)
    return bool(answered) and late == answered, (
        f"{len(answered)} instances answered; they loaded the release at {loads}; the last object "
        f"was deleted by {last_deleted_at}"
    )


def restore_seen(looks: Sequence[Mapping[str, str]], listed: Listed) -> SEEN:
    """The four looks at the one object: before, deleted, restored, deleted again.

    Args:
        looks: Its states in that order (OBJECT_STATE_COLUMNS).
        listed: Its row of the delete list.
    """
    live = [look["live"] for look in looks]
    hashes = [
        (look["bytes"], look["crc32c"]) == (str(listed.size), listed.crc32c)
        for look in looks
        if look["live"] == YES
    ]
    versions = [int(look["soft_deleted_versions"]) for look in looks]
    grew = len(versions) == 4 and versions[1] > versions[0] and versions[3] > versions[2]
    same_key = all(look["key"] == listed.key for look in looks)
    text = (
        f"live: {', '.join(live)}; soft-deleted versions: {', '.join(map(str, versions))}; "
        f"{sum(hashes)} of {len(hashes)} looks at the live object show the bytes and the crc32c of "
        "the list"
    )
    return live == [YES, NO, YES, NO] and grew and same_key and hashes == [True, True], text


def registry_seen(now: Sequence[str], stays: Sequence[str]) -> SEEN:
    """The registry holds exactly the digests of the keep list."""
    missing, others = set(stays) - set(now), set(now) - set(stays)
    text = (
        f"{len(set(now))} digests; {len(missing)} of the {len(set(stays))} kept ones missing, "
        f"{len(others)} others"
    )
    return not missing and not others and len(now) == len(set(now)), text


def names_and_state(
    rows: Sequence[Mapping[str, str]], kinds: Sequence[str]
) -> dict[tuple[str, str], tuple[str, str, str]]:
    """(kind, name) -> what a resource says of itself: its state, when it was made, its detail."""
    return {
        (one["kind"], one["name"]): (one["state"], one["created_at_utc"], one["detail"])
        for one in rows
        if one["kind"] in kinds
    }


def same_seen(
    decided: Sequence[Mapping[str, str]], now: Sequence[Mapping[str, str]], kinds: Sequence[str]
) -> SEEN:
    """Every resource of these kinds that stays describes as before, and no other exists.

    Args:
        decided: resources.csv, made before the first deletion.
        now: The rows of `v2-cloud-resources` after it.
        kinds: The kinds to compare.
    """
    before = names_and_state([one for one in decided if one["decision"] == KEEP], kinds)
    after = names_and_state(now, kinds)
    other = sorted(name for name in {*before, *after} if before.get(name) != after.get(name))
    same = sum(after.get(name) == value for name, value in before.items())
    text = f"{same} of {len(before)} as before"
    return not other, text + (
        f"; other: {', '.join(' '.join(name) for name in other)}" if other else ""
    )


def services_seen(decided: Sequence[Mapping[str, str]], now: Sequence[Mapping[str, str]]) -> SEEN:
    """The services, the job and the scheduler job that stay describe as before."""
    return same_seen(decided, now, (SERVICE, JOB, SCHEDULER))


def policies_seen(
    decided: Sequence[Mapping[str, str]], now: Sequence[Mapping[str, str]], count: int
) -> SEEN:
    """The alert policies exist and are enabled as before."""
    same, text = same_seen(decided, now, (POLICY,))
    enabled = sum(one["kind"] == POLICY and one["state"] == "enabled" for one in now)
    return same and enabled == count, f"{enabled} policies are enabled; {text}"


def gone_seen(decided: Sequence[Mapping[str, str]], now: Sequence[Mapping[str, str]]) -> SEEN:
    """Every resource that was to go is gone."""
    wanted = {(one["kind"], one["name"]) for one in decided if one["decision"] == DELETE}
    left = sorted(wanted & {(one["kind"], one["name"]) for one in now})
    text = f"{len(wanted) - len(left)} of {len(wanted)} are gone"
    return not left, text + (
        f"; left: {', '.join(' '.join(name) for name in left)}" if left else ""
    )


def tables_seen(before: Mapping[str, int], after: Mapping[str, int]) -> SEEN:
    """Every kept table answers a count of its rows, the same number as before."""
    same = [name for name in before if before[name] == after.get(name)]
    numbers = ", ".join(f"{name} {count}" for name, count in sorted(after.items()))
    return bool(before) and len(same) == len(before) == len(after), (
        f"{len(same)} of {len(before)} tables answer with the rows of before: {numbers}"
    )


def incidents_seen(
    incidents: Sequence[Mapping[str, str]], first_deletion: str, last_check: str
) -> SEEN:
    """No incident opened between the first deletion and the last check."""
    opened = [
        one
        for one in incidents
        if when(first_deletion) <= when(one["opened_at_utc"]) <= when(last_check)
    ]
    text = f"{len(opened)} opened between {first_deletion} and {last_check}"
    return not opened, text + (f": {', '.join(one['policy'] for one in opened)}" if opened else "")


def after_rows(rules: Mapping[str, str], seen: Mapping[str, SEEN]) -> list[dict[str, str]]:
    """The rows that were judged, in the config's order; a rule without an answer is left out.

    Raises:
        ValueError: If something was judged that is no rule.
    """
    unknown = sorted(set(seen) - set(rules))
    if unknown:
        raise ValueError(f"no rule is named {unknown}")
    return [
        {"row": name, "rule": rule, "seen": seen[name][1], "passed": str(seen[name][0])}
        for name, rule in rules.items()
        if name in seen
    ]
