"""What the bucket must hold after each step of phase 2 (v2-s7-m0, docs/proposal.md §5.24).

Phase 2 starts from a bucket that equals the two committed lists, object for object, and every step
takes away exactly what it names: one key (the restore test), one folder, or the shards of a closed
week (the pipeline's own retention command). A new listing after a step is compared with what the
lists still promise then. One object that is missing without a step that names it, or that is still
there although a step named it, stops the milestone.

Nothing here calls the cloud. This module imports neither polars, torch nor lightgbm.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from hmrec.stage7_cleanup import after, lists, retention
from hmrec.stage7_cleanup.lists import Listed

STEPS_FILE = "steps.csv"
STEP_COLUMNS = (
    "step",
    "listed_at_utc",
    "objects",
    "bytes",
    "gone_by_now",
    "bytes_gone_by_now",
    "seen",
    "passed",
)


@dataclass(frozen=True)
class Gone:
    """What the steps so far have deleted, as they were named.

    Attributes:
        keys: Whole keys.
        folders: Folders of the bucket, such as `scratch/s6m1-probe`, whole.
        weeks: Work states whose shards the retention command deleted, "states/<name>".
    """

    keys: tuple[str, ...] = ()
    folders: tuple[str, ...] = ()
    weeks: tuple[str, ...] = ()


def named_objects(goes: Sequence[Listed], gone: Gone) -> list[Listed]:
    """The objects of the delete list that the steps so far have named, each once.

    Raises:
        ValueError: If a name fits no object of the delete list.
    """
    parts = [(key, [one for one in goes if one.key == key]) for key in gone.keys]
    parts += [
        (name, [one for one in goes if lists.folder_of(one.key) == name]) for name in gone.folders
    ]
    parts += [(work, retention.files_of_the_rule(goes, work)) for work in gone.weeks]
    empty = [name for name, objects in parts if not objects]
    if empty:
        raise ValueError(f"{empty[0]} names nothing of the delete list")
    return list({one.key: one for _, objects in parts for one in objects}.values())


def step_row(
    step: str,
    now: Sequence[Listed],
    both: tuple[Sequence[Listed], Sequence[Listed]],
    changes: tuple[Gone, Sequence[Listed]],
    listed_at: str,
) -> dict[str, str]:
    """The row of steps.csv: a new listing against what the lists promise after a step.

    Args:
        step: The step, in words.
        now: Every object of the bucket, from the new listing.
        both: (the keep list, the delete list).
        changes: (what the steps so far deleted, what they wrote, each object named).
        listed_at: When the listing began, in UTC.
    """
    stays, goes = both
    gone = named_objects(goes, changes[0])
    names = {one.key for one in gone}
    promised = [one for one in (*stays, *goes) if one.key not in names]
    passed, seen = after.bucket_seen(now, promised, changes[1], "listed")
    return {
        "step": step,
        "listed_at_utc": listed_at,
        "objects": str(len(now)),
        "bytes": str(lists.total_bytes(now)),
        "gone_by_now": str(len(gone)),
        "bytes_gone_by_now": str(lists.total_bytes(gone)),
        "seen": seen,
        "passed": str(passed),
    }
