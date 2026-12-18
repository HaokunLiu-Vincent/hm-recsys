"""m1's real stage-6 records in a temporary project (tests of hmrec.tracking.v2_*).

Used by the tests of hmrec.tracking.v2_ticks and hmrec.tracking.v2_releases. Nothing here is
hand-written but one withdrawal record. The folder results/v2_s6_m1/state_records/ of the
repository (the small records of v2-s6-m1's states, downloaded at the end of the milestone) is
COPIED as it is: the pipeline state s6m1-rehearsal and
the two work states beside it, which the view must not take for pipeline states. What the
rehearsal state holds (docs/final_report.md §10.2):

    T4's tick (2020-09-16)   attempt 1 superseded before any task finished; attempt 2 superseded
                             (its rows are in the old results/tasks.csv); attempt 3 published the
                             rehearsal release 2020-09-16-a3, with one injected failure of
                             o5-shard-t4 and a resumed run whose tries of finished units skipped
    K's close-only tick      attempt 1 superseded after four tasks failed; attempt 2 done
    (2020-09-23)

The withdrawal record is written with the keys `scripts/v2_release.py withdraw` writes
(docs/mlops_v2.md §9.3): release, reason, withdrawn_at_utc, git_commit.
"""

import json
import shutil
from pathlib import Path

from hmrec.config import load_base_config
from hmrec.paths import ProjectPaths, build_paths

REPO = Path(__file__).resolve().parents[2]
MILESTONE_RECORDS = "v2_s6_m1"
STATE = "s6m1-rehearsal"
STATE_KEY = f"states/{STATE}"
RELEASE = "2020-09-16-a3"
WITHDRAWN_AT = "2026-12-20T09:00:00+00:00"
WITHDRAWN_BY = "d" * 40


def empty_project(root: Path) -> ProjectPaths:
    """A temporary project with the repository's configs and no stage-6 records."""
    shutil.copytree(REPO / "configs", root / "configs")
    return build_paths(load_base_config(root / "configs" / "base.yaml"), root)


def project_with_records(root: Path) -> ProjectPaths:
    """A temporary project with a copy of results/v2_s6_m1/state_records/ (see the docstring)."""
    paths = empty_project(root)
    records = REPO / "results" / MILESTONE_RECORDS / "state_records"
    shutil.copytree(records, paths.v2_records_dir(MILESTONE_RECORDS) / "state_records")
    return paths


def state_copy(paths: ProjectPaths) -> Path:
    """The copy of the rehearsal state's records in the temporary project."""
    return paths.v2_records_dir(MILESTONE_RECORDS) / "state_records" / STATE


def write_withdrawal(paths: ProjectPaths, release: str, folder_release: str = RELEASE) -> Path:
    """Write releases/<folder_release>/withdrawn.json naming `release`; its path."""
    record = {
        "release": release,
        "reason": "built from a wrong input (a test)",
        "withdrawn_at_utc": WITHDRAWN_AT,
        "git_commit": WITHDRAWN_BY,
    }
    path = state_copy(paths) / "releases" / folder_release / "withdrawn.json"
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
