"""The two lists of images: what stays in the registry and what goes (v2-s7-m0).

The rows are those of stage 6's registry_images.csv, made from the new listing
(hmrec.stage6_close.images): the role, the digest, the tags, when it was made, its size, and how
many records name it. The config says what stays; every other image goes, also one that a record
names: it can be built again from its commit (docs/mlops_v2.md §13.4). Artifact Registry has no soft
delete: an image is gone at once.

This module imports neither polars, torch nor lightgbm.
"""

from collections.abc import Mapping, Sequence

from hmrec.stage7_cleanup.settings import Goes, KeptImages

KEEP_FILE, DELETE_FILE = "images_keep.csv", "images_delete.csv"
# The registry after the deletion, as listed. Stage 6's own table (registry_images.csv) cannot be
# made any more: its config asks for the images of commits that the user has given up.
AFTER_FILE = "registry_after.csv"
AFTER_COLUMNS = ("image", "digest", "tags", "created_utc", "bytes", "listed_at_utc")
IMAGE_COLUMNS = (
    "image",
    "digest",
    "tags",
    "created_utc",
    "bytes",
    "records_naming_it",
    "first_record",
    "runs_now",
    "why",
)


def after_rows(registry: Sequence[Mapping[str, str]], listed_at: str) -> list[dict[str, str]]:
    """registry_after.csv: one row per image that is still in the registry, oldest first.

    Args:
        registry: The images of a new listing (hmrec.stage6_close.images.parse_images).
        listed_at: When it was made (UTC).
    """
    oldest_first = sorted(registry, key=lambda one: (one["created_utc"], one["digest"]))
    return [{**one, "listed_at_utc": listed_at} for one in oldest_first]


def reason(image: Mapping[str, str], rules: Sequence[KeptImages]) -> str:
    """Why an image stays, or "" if no rule holds it.

    Raises:
        ValueError: If more than one rule holds it.
    """
    found = [rule.why for rule in rules if rule.holds(image)]
    if len(found) > 1:
        raise ValueError(f"{len(found)} rules keep {image['digest']}")
    return found[0] if found else ""


def split_images(
    images: Sequence[Mapping[str, str]],
    running: Mapping[str, str],
    rules: Sequence[KeptImages],
    goes: Sequence[Goes],
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """(what stays, what goes): every image of the registry is in exactly one of them.

    Args:
        images: The registry (rows of registry_images.csv).
        running: Digest -> the service or job that runs it now.
        rules: The images that stay.
        goes: The other resources that are deleted, before the images.

    Raises:
        ValueError: If a rule holds another number of images than it says, or if something that
            stays runs an image that would go.
    """
    for rule in rules:
        held = sum(rule.holds(image) for image in images)
        if held != rule.count:
            raise ValueError(f"{held} images, not {rule.count}, stay because: {rule.why}")
    deleted_names = {one.name for one in goes}
    stays: list[dict[str, str]] = []
    leaves: list[dict[str, str]] = []
    for image in images:
        why, runs = reason(image, rules), running.get(image["digest"], "")
        if runs and not why:
            if runs not in deleted_names:
                raise ValueError(f"{runs} runs {image['digest']}, which no rule keeps")
            why = f"{runs} runs it until it is deleted itself, before the images"
            leaves.append(row(image, runs, why))
        elif why:
            stays.append(row(image, runs, why))
        else:
            leaves.append(row(image, runs, "it can be built again from its commit, the tag"))
    return stays, leaves


def row(image: Mapping[str, str], runs: str, why: str) -> dict[str, str]:
    """A row of one of the two lists."""
    rest = {"runs_now": runs, "why": why}
    return {column: rest.get(column) or image.get(column, "") for column in IMAGE_COLUMNS}
