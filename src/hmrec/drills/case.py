"""What a drill is judged from, and the checks several drills share (docs/mlops_v2.md §15).

A drill is judged from records, never from a console: the state's own records, downloaded after its
runs; two listings of each state (every object with its size and md5), taken just before the runs
and after them; and the tables made from the cloud's APIs (hmrec.drills.evidence: `runs.csv` and
`alerts_<state>.csv`; the jobs' own `jobs.csv`). The control is an undisturbed run, by its committed
records: m3's smoke for m4's drills and for m5's smoke, m5's smoke for drill 10.

Each judge returns one Outcome for each row of the drill in its milestone's config
(hmrec.drills.settings), whose rules were committed before the drill ran. A measured text says what
was found, also when the row passes.
"""

import csv
import json
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import cached_property
from pathlib import Path
from typing import Any

from hmrec.bucket_listing import ListedObject, read_listing_record
from hmrec.drills.evidence import FAILED_RUN, OPENED, THE_RUN
from hmrec.drills.settings import STATES, Drill, DrillsSettings
from hmrec.tick_v2.compare import AcceptanceSettings
from hmrec.tick_v2.monitoring import NOTHING
from hmrec.tick_v2.settings import TickSettings, file_sha256

T4_WORK = "-20200916-a1"  # the suffix of the work state of T4's first attempt
K_WORK = "-20200923-a1"  # and of K's
POINTER = "pointer/current.json"
YES, NO, REPORTED = "yes", "no", "reported"
ROW_COLUMNS = ("drill", "state", "row", "rule", "measured", "passed")
# The K tick on a copy of the smoke raises this flag without a drill, too (psi:icf_pair_score, 0.205
# above 0.1; docs/final_report.md §10.4), so a drill's lines hold it as well.
SMOKES_OWN_FLAG = "score_source_flag"


@dataclass(frozen=True)
class Outcome:
    """What was measured for one row; `passed` is None for a row that is only reported."""

    measured: str
    passed: bool | None

    @property
    def word(self) -> str:
        """The `passed` column's word."""
        return REPORTED if self.passed is None else (YES if self.passed else NO)


def listing_name(state: str, when: str) -> str:
    """The listing record of a state at one point of a drill (infra/operate.sh v2-state-objects)."""
    return f"listing_{state}.{when}.csv"


def read_table(path: Path) -> list[dict[str, str]]:
    """The rows of a CSV table."""
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def read_record(path: Path) -> dict[str, Any]:
    """One JSON record."""
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Case:
    """One drill on one of its three state names, with everything its judge reads.

    Attributes:
        drill: Its entry of the config.
        name: The pipeline state's name, e.g. "s6m4-drill-3".
        settings: The whole config, as the drill sees it (DrillsSettings.for_drill).
        tick: configs/v2/tick.yaml.
        acceptance: Its acceptance section (what drill 8 compares).
        downloaded: The folder of the downloaded records: <folder>/<state name>/<key>.
        results_root: The repository's results/.
        tables: The folder of the milestone's tables (results/v2_s6_m4, results/v2_s6_m5).
    """

    drill: Drill
    name: str
    settings: DrillsSettings
    tick: TickSettings
    acceptance: AcceptanceSettings
    downloaded: Path
    results_root: Path
    tables: Path

    # ---- the drill's own records

    def path(self, key: str, suffix: str = "") -> Path:
        """A downloaded record of the drill's state (or of its state with this suffix)."""
        return self.downloaded / f"{self.name}{suffix}" / key

    def table(self, name: str, suffix: str = "") -> list[dict[str, str]]:
        """A table of the state's results/."""
        return read_table(self.path(f"results/{name}", suffix))

    def files(self, folder: str, suffix: str) -> dict[str, str]:
        """The files of a committed folder of a work state, by its record: name -> sha256."""
        return dict(read_record(self.path(f"{folder}.json", suffix))["files"])

    def control(self, key: str, state: str) -> Path:
        """A committed record of the control."""
        return self.results_root / self.settings.control.records / state / key

    def control_files(self, folder: str, state: str) -> dict[str, str]:
        """The files of a committed folder of the control: name -> sha256."""
        return dict(read_record(self.control(f"{folder}.json", state))["files"])

    # ---- the listings: what was there before the runs, and what is there after them

    def listing(self, when: str, suffix: str = "") -> dict[str, ListedObject]:
        """The state's objects "before" or "after" its runs, or after one of them."""
        return read_listing_record(self.tables / listing_name(f"{self.name}{suffix}", when))

    # ---- the milestone's tables

    def alerts(self) -> list[dict[str, str]]:
        """The alert lines of the drill, oldest first, with their incidents."""
        return read_table(self.tables / f"alerts_{self.name}.csv")

    def run(self, run_name: str) -> dict[str, dict[str, str]]:
        """Task name (THE_RUN for the run itself) -> its row, for one pipeline run.

        A loop's task has one row per shard: the last one stands here, and tasks_of gives all.
        """
        return {row["task"]: row for row in self.tasks_of(run_name)}

    def tasks_of(self, run_name: str) -> list[dict[str, str]]:
        """Every row of one pipeline run."""
        return [row for row in read_table(self.tables / "runs.csv")
                if (row["state"], row["run_name"]) == (self.name, run_name)]  # fmt: skip

    def unit_rows(self) -> list[dict[str, str]]:
        """Every try's row of the state (results/tasks/), oldest first."""
        rows = [row for path in sorted(self.path("results/tasks").glob("*.csv"))
                for row in read_table(path)]  # fmt: skip
        return sorted(rows, key=lambda row: row["recorded_at_utc"])

    @cached_property
    def anchor(self) -> str:
        """K's anchor."""
        return self.settings.control.release[:10]

    @property
    def attempt_folder(self) -> str:
        """The key of K's first attempt."""
        return f"weeks/{self.anchor}/a1"


# ---------------------------------------------------------------- checks several drills share


def lines_row(
    case: Case, expected: Sequence[str], also: Collection[str] = (), until: str = ""
) -> Outcome:
    """The state's alert lines are of these kinds, in this order, and each carries the note.

    Args:
        case: The drill.
        expected: The kinds, oldest first.
        also: Kinds the control writes, too: they are reported and may be there.
        until: Only the lines before this time ("" for all): a drill's first run.
    """
    note = case.tick.drill_note(case.name)
    rows = [row for row in case.alerts()
            if row["kind"] != FAILED_RUN and (not until or row["line_at_utc"] < until)]  # fmt: skip
    kinds = [row["kind"] for row in rows if row["kind"] not in also]
    noted = [row for row in rows if row["note"] == note]
    said = "; ".join(f"{row['kind']} at {row['line_at_utc'][:19]}" for row in rows) or "no line"
    return Outcome(f"{said}; with the note: {len(noted)} of {len(rows)}",
                   kinds == list(expected) and len(noted) == len(rows))  # fmt: skip


def incidents_row(case: Case, kinds: Sequence[str]) -> Outcome:
    """Each kind's policy opened an incident after a line of the drill."""
    said, passed = [], True
    for kind in kinds:
        opened = [row for row in case.alerts()
                  if row["kind"] == kind and row["incident"] == OPENED]  # fmt: skip
        passed = passed and bool(opened)
        after = f"{opened[0]['seconds_between']} s after its entry" if opened else "no incident"
        said.append(f"{kind}: {after}")
    return Outcome("; ".join(said), passed)


def changed_objects(
    before: Mapping[str, ListedObject], after: Mapping[str, ListedObject]
) -> list[str]:
    """The keys that are gone or no longer the same object (size, md5, crc32c), sorted."""
    return [key for key in sorted(before) if after.get(key) != before[key]]


def untouched_row(case: Case, grown: Collection[str] = ()) -> Outcome:
    """Every object of the copies is still there and the same, except tables that grow.

    Args:
        case: The drill.
        grown: Tables a run appends to; they may differ and are named in the measured text.
    """
    changed, kept, added = [], 0, 0
    for copy in case.drill.copies:
        before, after = case.listing("before", copy.suffix), case.listing("after", copy.suffix)
        different = changed_objects(before, after)
        changed.extend(f"{case.name}{copy.suffix}/{key}" for key in different if key not in grown)
        kept += len(before) - len(different)
        added += len(set(after) - set(before))
    said = f"{kept} objects unchanged, {added} new; changed: {changed}"
    return Outcome(f"{said}; appended to: {sorted(grown)}" if grown else said, not changed)


def release_checks(case: Case, release: str) -> dict[str, dict[str, str]]:
    """Check -> its row of release_checks.csv, for one release."""
    return {row["check"]: row for row in case.table("release_checks.csv")
            if row["release"] == release}  # fmt: skip


def failed_checks(checks: Mapping[str, Mapping[str, str]]) -> list[str]:
    """The names of the checks that did not pass."""
    return [name for name, row in checks.items() if row["passed"] != "True"]


def pointer_names(case: Case, release: str) -> bool:
    """True if the pointer names the release and the manifest that is there."""
    pointer = read_record(case.path(POINTER))
    manifest = case.path(f"releases/{release}/manifest.json")
    return (pointer["release"], pointer["manifest_sha256"]) == (release, file_sha256(manifest))


def raised_rows(case: Case, mode: str) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """K's monitoring rows of one mode, and those of them that raised something."""
    rows = [row for row in case.table("monitoring.csv")
            if (row["anchor"], row["mode"]) == (case.anchor, mode)]  # fmt: skip
    return rows, [row for row in rows if row["raised"] != NOTHING]


def keys_like(keys: Collection[str], pattern: str) -> list[str]:
    """The keys that match a pattern, sorted."""
    return sorted(key for key in keys if fnmatchcase(key, pattern))


def run_failed(case: Case, run_name: str) -> tuple[str, list[str]]:
    """How a run ended, and its tasks that failed."""
    rows = case.tasks_of(run_name)
    (status,) = [row["status"] for row in rows if row["task"] == THE_RUN]
    return status, [row["task"] for row in rows if row["task"] != THE_RUN
                    and row["status"] == "FAILED"]  # fmt: skip


def state_key(name: str) -> str:
    """states/<name>."""
    return f"{STATES}/{name}"
