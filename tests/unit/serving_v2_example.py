"""A tiny pipeline state of stage 6 with releases (tests of hmrec.serving_release and v2's service).

Every file is written by the real writers: the serving form by hmrec.serving_set.write_serving_set,
the manifest, the pointer and the withdrawal mark as JSON files with the keys hmrec.serving_release
reads (the manifest's keys as o8-publish writes them, hmrec.tick_v2.publish.manifest_of, with the
serving form of a full-customer release; the pointer's as move_pointer writes them). No file is
made by hand.

The serving sets are the ones of serving_example.py (top_k = 2, articles 0000000100 ... 104):

    2020-09-16-a1   ALICE (0, 1)   BOB (2, 3)   CAROL (4, 0)
    2020-09-23-a1   ALICE (3, 4)   BOB (2, 3)                  (CAROL is not in it)

with the fallback list (0000000103, 0000000101) in both.
"""

import hashlib
import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
from serving_example import ALICE, ARTICLES, BOB, FALLBACK_IDS, TOP

from hmrec.serving_release import POINTER_DIR, POINTER_FILE, RELEASES_DIR, WITHDRAWN_FILE
from hmrec.serving_set import (
    SERVING_RECORD_FILE,
    Fallback,
    ServingDescription,
    write_serving_set,
)

OLD_ANCHOR, NEW_ANCHOR = "2020-09-16", "2020-09-23"
OLD_RELEASE, NEW_RELEASE = f"{OLD_ANCHOR}-a1", f"{NEW_ANCHOR}-a1"
NEW_TOP = {ALICE: (3, 4), BOB: (2, 3)}
TOPS = {OLD_ANCHOR: TOP, NEW_ANCHOR: NEW_TOP}
COMMIT = "c" * 40


def release_anchor(release_id: str) -> str:
    """The anchor of a release id: "2020-09-23-a1" -> "2020-09-23"."""
    return release_id.rsplit("-a", 1)[0]


def json_text(content: Any) -> str:
    """A record as the tick writes it (hmrec.tick_v2.records.write_new_json)."""
    return json.dumps(content, indent=2, sort_keys=True) + "\n"


def write_release_serving(
    state_root: Path, release_id: str, anchor: str | None = None
) -> tuple[str, str]:
    """Write a release's serving form with write_serving_set.

    Args:
        state_root: The pipeline state.
        release_id: The release whose folder holds the form (releases/<id>/serving/).
        anchor: The week of the form; by default the release's own.

    Returns:
        (the form's folder relative to the state, the sha256 of its record).
    """
    week_anchor = release_anchor(release_id) if anchor is None else anchor
    rows = TOPS.get(week_anchor, TOP)
    customers = sorted(rows)
    customer_ids = np.array(customers, dtype=np.bytes_)
    top_articles = np.array([rows[customer] for customer in customers], dtype=np.int32)
    article_ids = np.array(ARTICLES, dtype=np.bytes_)
    fallback = Fallback(
        "AGE_UNKNOWN", FALLBACK_IDS, f"states/work/{week_anchor}/r1_popularity.parquet", "f" * 64
    )
    description = ServingDescription(
        anchor=week_anchor,
        week="K" if week_anchor == NEW_ANCHOR else "T4",
        mode="full",
        prediction_sha256="d" * 64,
        ranker_sha256=hashlib.sha256(release_id.encode()).hexdigest(),
        fallback=fallback,
        built_by=release_id,
        git_commit=COMMIT,
    )
    relative = f"{RELEASES_DIR}/{release_id}/serving"
    folder = state_root / relative
    write_serving_set(folder, description, customer_ids, top_articles, article_ids)
    record_sha256 = hashlib.sha256((folder / SERVING_RECORD_FILE).read_bytes()).hexdigest()
    return relative, record_sha256


def manifest_content(
    release_id: str, state: str, ranker: str, serving_folder: str, record_sha256: str
) -> dict[str, Any]:
    """A release's manifest with the fields hmrec.serving_release reads (and a few around them)."""
    anchor = release_anchor(release_id)
    return {
        "release": {
            "id": release_id,
            "anchor": anchor,
            "week": "K" if anchor == NEW_ANCHOR else "T4",
            "attempt": int(release_id.rsplit("-a", 1)[1]),
            "mode": "full",
        },
        "state": state,
        "ranker_served": ranker,
        "code": {"git_commit": COMMIT, "run": "run-1", "pipeline_digest": "sha256:" + "1" * 64},
        "serving": {"folder": serving_folder, "record_sha256": record_sha256},
        "closed_week": (date.fromisoformat(anchor) - timedelta(days=7)).isoformat(),
        "written_at_utc": "2026-12-19T00:00:00Z",
    }


def write_manifest(state_root: Path, release_id: str, content: Any) -> str:
    """Write a release's manifest once (as o8-publish does); returns its sha256."""
    manifest = state_root / RELEASES_DIR / release_id / "manifest.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("x", encoding="utf-8") as handle:
        handle.write(content if isinstance(content, str) else json_text(content))
    return hashlib.sha256(manifest.read_bytes()).hexdigest()


def write_release(
    state_root: Path, release_id: str, state: str = "published", ranker: str = "blend"
) -> str:
    """Write a whole release: its serving form, then its manifest (written once, last).

    Args:
        state_root: The pipeline state.
        release_id: "<anchor>-a<n>".
        state: The manifest's state.
        ranker: The manifest's served order.

    Returns:
        The sha256 of the manifest.
    """
    folder, record_sha256 = write_release_serving(state_root, release_id)
    content = manifest_content(release_id, state, ranker, folder, record_sha256)
    return write_manifest(state_root, release_id, content)


def pointer_content(state_root: Path, release_id: str, state: str = "published") -> dict[str, str]:
    """The pointer o8-publish (or a rollback) writes for a release: its six keys."""
    manifest = state_root / RELEASES_DIR / release_id / "manifest.json"
    return {
        "release": release_id,
        "state": state,
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "moved_at_utc": "2026-12-19T00:00:00Z",
        "by": "o8-publish",
        "run": "run-1",
    }


def write_pointer_content(state_root: Path, content: Any) -> None:
    """Replace pointer/current.json with some content (a staging file, then a rename)."""
    pointer = state_root / POINTER_DIR / POINTER_FILE
    pointer.parent.mkdir(parents=True, exist_ok=True)
    staging = pointer.with_name(POINTER_FILE + ".partial")
    text = content if isinstance(content, str) else json_text(content)
    staging.write_text(text, encoding="utf-8")
    staging.replace(pointer)


def write_pointer(state_root: Path, release_id: str, state: str = "published") -> None:
    """Point pointer/current.json at a release."""
    write_pointer_content(state_root, pointer_content(state_root, release_id, state))


def withdraw(state_root: Path, release_id: str) -> None:
    """Write the release's withdrawal mark (docs/mlops_v2.md §9.3), once."""
    mark = state_root / RELEASES_DIR / release_id / WITHDRAWN_FILE
    with mark.open("x", encoding="utf-8") as handle:
        handle.write(json_text({"reason": "a test", "withdrawn_at_utc": "2026-12-19T00:00:00Z"}))


def two_release_state(state_root: Path) -> Path:
    """The state with both releases published; the pointer names the newer one."""
    write_release(state_root, OLD_RELEASE)
    write_release(state_root, NEW_RELEASE)
    write_pointer(state_root, NEW_RELEASE)
    return state_root
