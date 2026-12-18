"""The probe for m2's loop (v2-s6-m1, phase 2 step 1; configs/v2/quota_probe.yaml).

Each of the probe's four tasks holds its C4 machine for hold_seconds and writes one record,
probe/<item>.json of the probe's scratch state (written once), with the times of its own
process. Whether the fourth custom job waited for the quota or failed is read from the custom
jobs (infra/operate.sh v2-pipeline-jobs); the records show when each task's process ran. It
computes nothing of the system and reads no input. This module imports only the standard
library and the tick's plain modules.
"""

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from hmrec.tick_v2.records import utc_now, write_new_json

PROBE_DIR = "probe"


def hold(
    state_root: Path,
    item: str,
    seconds: float,
    fields: Mapping[str, Any],
    sleep: Callable[[float], None],
) -> Path:
    """Hold the machine, then write the item's record once; the record's path.

    Raises:
        FileExistsError: If the item's record exists (each item runs once).
    """
    record = state_root / PROBE_DIR / f"{item}.json"
    if record.exists():
        raise FileExistsError(f"{PROBE_DIR}/{item}.json exists: each item of the probe runs once")
    started = utc_now()
    sleep(seconds)
    write_new_json(record, {**fields, "item": item, "hold_seconds": seconds,
                            "started_at_utc": started, "ended_at_utc": utc_now()})  # fmt: skip
    return record
