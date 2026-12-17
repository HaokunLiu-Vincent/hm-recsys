"""The storage of the v2 bucket, state by state (v2-s5-m4; docs/proposal.md §5.14).

Each state was measured one at a time with `infra/operate.sh v2-state-size`, which lists its objects
and sums their bytes. The listing file holds one line per state:

    <UTC time> <states|scratch>/<name> ... <objects> objects, <bytes> bytes ...

The sum of the states below states/ must equal the folder's total of `infra/operate.sh
v2-bucket-size` (`gcloud storage du --summarize`): that is what shows no state was missed.

A state's monthly cost is its bytes / 1024**3 x the list price per GiB-month. What still reads it is
read from the configs: every v2 config that names the state (`states/<name>` in its text), and
among them the files of configs/v2/stage5_close.yaml (storage.still_read_by: the three locks and
K's path). The state stage 6 starts from is marked as such. A state that only the configs of
finished milestones name is "nothing reads it any more". Nothing is deleted.

This module imports neither polars, torch nor lightgbm.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from hmrec.stage5_close.settings import StorageSettings

STATE_COLUMNS = ("state", "objects", "bytes", "gib", "usd_per_month", "measured_at_utc",
                 "named_by", "still_read_by", "status")  # fmt: skip
LISTING_LINE = re.compile(
    r"^(?P<at>\S+) (?P<state>(?:states|scratch)/[a-z0-9][a-z0-9-]*)\W+"
    r"(?P<objects>\d+) objects, (?P<bytes>\d+) bytes"
)
STATE_NAME = re.compile(r"(?:states|scratch)/[a-z0-9][a-z0-9-]*")
BYTES_PER_GIB = 1024**3
STAGE6 = "stage 6 starts from it"
STILL_READ = "still read"
NOT_READ = "nothing reads it any more"


@dataclass(frozen=True)
class StateSize:
    """One state as the listing measured it."""

    state: str
    objects: int
    bytes: int
    measured_at: str


def parse_listing(lines: Sequence[str]) -> list[StateSize]:
    """The states of the listing file, in its order; other lines are skipped.

    Raises:
        ValueError: If a state is listed twice.
    """
    sizes: list[StateSize] = []
    for line in lines:
        match = LISTING_LINE.match(line.strip())
        if match is None:
            continue
        sizes.append(StateSize(match["state"], int(match["objects"]), int(match["bytes"]),
                               match["at"]))  # fmt: skip
    names = [size.state for size in sizes]
    if len(set(names)) != len(names):
        raise ValueError(f"a state is listed twice: {names}")
    return sizes


def check_folder_totals(sizes: Sequence[StateSize], totals: Mapping[str, int]) -> None:
    """The listed states of each folder add up to the folder's measured total.

    Args:
        sizes: The listed states.
        totals: Folder ("states", "scratch") -> its bytes by `v2-bucket-size`.

    Raises:
        ValueError: If a folder's states do not add up (a state is missing or measured wrong).
    """
    for folder, total in totals.items():
        listed = sum(size.bytes for size in sizes if size.state.startswith(f"{folder}/"))
        if listed != total:
            raise ValueError(f"the listed states of {folder}/ hold {listed} bytes; "
                             f"the folder holds {total}")  # fmt: skip


def names_in_configs(config_texts: Mapping[str, str]) -> dict[str, set[str]]:
    """State -> the configs whose text names it (a whole name: s5m3-depth is not s5m3-depth-x)."""
    named: dict[str, set[str]] = {}
    for config, content in config_texts.items():
        for state in set(STATE_NAME.findall(content)):
            named.setdefault(state, set()).add(config)
    return named


def status_of(state: str, still: Sequence[str], settings: StorageSettings) -> str:
    """Stage 6's state, a state still read, or a state nothing reads any more."""
    if state == settings.stage6_starts_from:
        return STAGE6
    return STILL_READ if still else NOT_READ


def state_rows(sizes: Sequence[StateSize], config_texts: Mapping[str, str],
               settings: StorageSettings) -> list[dict[str, str]]:  # fmt: skip
    """bucket_states.csv: one row per listed state, then the total of the listed states."""
    named = names_in_configs(config_texts)
    rows = []
    for size in sizes:
        configs = sorted(named.get(size.state, set()))
        still = [config for config in configs if config in settings.still_read_by]
        gib = size.bytes / BYTES_PER_GIB
        rows.append({
            "state": size.state, "objects": str(size.objects), "bytes": str(size.bytes),
            "gib": repr(round(gib, 3)),
            "usd_per_month": repr(round(gib * settings.usd_per_gib_month, 4)),
            "measured_at_utc": size.measured_at, "named_by": " ".join(configs),
            "still_read_by": " ".join(still),
            "status": status_of(size.state, still, settings),
        })  # fmt: skip
    total_bytes = sum(size.bytes for size in sizes)
    total_gib = total_bytes / BYTES_PER_GIB
    rows.append({
        "state": "all listed states", "objects": str(sum(size.objects for size in sizes)),
        "bytes": str(total_bytes), "gib": repr(round(total_gib, 3)),
        "usd_per_month": repr(round(total_gib * settings.usd_per_gib_month, 4)),
        "measured_at_utc": "", "named_by": "", "still_read_by": "", "status": "",
    })  # fmt: skip
    return rows
