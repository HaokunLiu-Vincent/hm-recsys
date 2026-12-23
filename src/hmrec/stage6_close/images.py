"""The images of the registry, which a committed record names, and what runs now (v2-s6-m4).

The measure is `infra/operate.sh v2-images-list`: a line per image (repository, digest, tags, upload
time, size). An image is named by a record if its digest stands in a tracked file of results/,
configs/ or docs/, the lists of the registry themselves left out. The proposal is the rule of
docs/mlops_v2.md §13.4; nothing is deleted.

This module imports neither polars, torch nor lightgbm.
"""

import csv
import re
from collections.abc import Mapping, Sequence

from hmrec.stage6_close.settings import NeededImages

IMAGE_COLUMNS = ("image", "digest", "tags", "created_utc", "bytes", "records_naming_it",
                 "first_record", "needed_for", "proposal", "measured_at_utc")  # fmt: skip
DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
# The repository's last name -> the image's role; v1's service has a repository of its own.
ROLES = (("-serving-v2", "v2's service"), ("-gpu", "GPU"), ("-serving", "v1's service"))
PIPELINE = "pipeline"
KEEP, USER_DECIDES = "keep", "no record names it"
# Tables that list the registry itself: they name every image, so they prove nothing.
REGISTRY_TABLES = "registry_images.csv"


def role_of(repository: str) -> str:
    """The role of an image by its repository's name."""
    for ending, role in ROLES:
        if repository.endswith(ending):
            return role
    return PIPELINE


def parse_images(lines: Sequence[str]) -> list[dict[str, str]]:
    """The images of the listing; gcloud's own messages are skipped.

    Raises:
        ValueError: If a digest is listed twice, if no image is listed, or if an upload time is not
            marked as UTC (gcloud prints the machine's local time unless it is told).
    """
    images = []
    for row in csv.reader(lines):
        if len(row) != 5 or not DIGEST.fullmatch(row[1]):
            continue
        images.append({"image": role_of(row[0]), "digest": row[1], "tags": row[2],
                       "created_utc": row[3], "bytes": row[4]})  # fmt: skip
    digests = [image["digest"] for image in images]
    if not images or len(set(digests)) != len(digests):
        raise ValueError(f"{len(images)} images listed, {len(set(digests))} digests")
    local = [image["created_utc"] for image in images if not image["created_utc"].endswith("Z")]
    if local:
        raise ValueError(f"{len(local)} upload times are not marked as UTC, the first: {local[0]}")
    return images


def named_digests(texts: Mapping[str, str]) -> dict[str, list[str]]:
    """Digest -> the files (sorted) whose text names it, the registry's own lists left out."""
    named: dict[str, list[str]] = {}
    for file in sorted(texts):
        if file.endswith(REGISTRY_TABLES):
            continue
        for digest in set(DIGEST.findall(texts[file])):
            named.setdefault(digest, []).append(file)
    return named


def needed_for(image: Mapping[str, str], running: Mapping[str, str],
               needed: Sequence[NeededImages]) -> str:  # fmt: skip
    """Why an image is needed beside the records: what runs it, and the reason of its commit."""
    reasons = [f"{running[image['digest']]} runs it"] if image["digest"] in running else []
    reasons.extend(entry.why for entry in needed if entry.commit in image["tags"])
    return "; ".join(reasons)


def image_rows(images: Sequence[Mapping[str, str]], named: Mapping[str, Sequence[str]],
               running: Mapping[str, str], needed: Sequence[NeededImages],
               measured_at: str) -> list[dict[str, str]]:  # fmt: skip
    """registry_images.csv: one row per image, oldest first.

    Args:
        images: The images of the listing.
        named: Digest -> the files that name it.
        running: Digest -> what runs it now ("v2's service").
        needed: The commits whose images are needed, with the reason.
        measured_at: When the registry was listed.

    Raises:
        ValueError: If the images of a needed commit are not in the registry.
    """
    for entry in needed:
        if not any(entry.commit in image["tags"] for image in images):
            raise ValueError(f"no image of the commit {entry.commit} is in the registry")
    rows = []
    for image in sorted(images, key=lambda one: (one["created_utc"], one["digest"])):
        files, reason = named.get(image["digest"], []), needed_for(image, running, needed)
        rows.append({
            **image, "records_naming_it": str(len(files)),
            "first_record": files[0] if files else "", "needed_for": reason,
            "proposal": KEEP if files or reason else USER_DECIDES,
            "measured_at_utc": measured_at,
        })  # fmt: skip
    return rows
