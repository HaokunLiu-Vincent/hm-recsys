"""A v2 job's work runs once, also when its container is started again (v2-s1-m2).

The first smoke test of v2-s1-m2 (2026-12-02) found that Vertex AI starts a job's
container again after it exits with an error, although the job allows no retry and its
state is already FAILED: the smoke test ran five times and wrote its rows five times.

`infra/operate.sh v2-submit` gives every v2 job a key of its own (HMREC_V2_JOB_KEY). A
v2 batch entry point runs its work through run_once:

- the first container writes {state}/jobs/{key}.started.json, runs the work, and writes
  {key}.ended.json with the exit code (also when the work raised an error);
- a container that finds {key}.started.json is the same job started again: it runs
  nothing, writes nothing, and exits at once, with 0 if the work ended with 0 and 1
  otherwise (an end record with another code, or none: the first container was killed).

Without the key (the laptop, a test) the work runs as before. The steps an entry point
starts in processes of their own get an environment without the key (without_job_key),
so only the entry point itself runs through the guard.

Bottom layer: imports only the standard library and hmrec.logging_utils.
"""

import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from hmrec.logging_utils import get_logger

LOGGER = get_logger("job_once")

JOB_KEY_VARIABLE = "HMREC_V2_JOB_KEY"
JOB_KEY_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]{0,127}$")
STARTED_SUFFIX = ".started.json"
ENDED_SUFFIX = ".ended.json"


@dataclass(frozen=True)
class EarlierStart:
    """What an earlier container of the same job left.

    Attributes:
        key: The job's key.
        started_at_utc: When its work started (ISO 8601).
        exit_code: The exit code its work ended with, or None if it never ended (the
            container was killed, or the machine stopped).
    """

    key: str
    started_at_utc: str
    exit_code: int | None


def utc_now() -> datetime:
    """The current time in UTC."""
    return datetime.now(UTC)


def job_key(environment: Mapping[str, str]) -> str | None:
    """The job's key from the environment, or None outside a v2 job.

    Raises:
        ValueError: If the key is set but is not lowercase letters, digits and "-".
    """
    key = environment.get(JOB_KEY_VARIABLE)
    if key is None:
        return None
    if not JOB_KEY_PATTERN.match(key):
        raise ValueError(f"{JOB_KEY_VARIABLE} must match {JOB_KEY_PATTERN.pattern}, got {key!r}")
    return key


def without_job_key(environment: Mapping[str, str]) -> dict[str, str]:
    """A copy of the environment without the job's key, for a step's own process."""
    return {name: value for name, value in environment.items() if name != JOB_KEY_VARIABLE}


def earlier_start(folder: Path, key: str) -> EarlierStart | None:
    """What an earlier container of this job left in folder, or None if it is the first."""
    started = folder / f"{key}{STARTED_SUFFIX}"
    if not started.exists():
        return None
    started_at = json.loads(started.read_text(encoding="utf-8"))["started_at_utc"]
    ended = folder / f"{key}{ENDED_SUFFIX}"
    exit_code = None
    if ended.exists():
        exit_code = int(json.loads(ended.read_text(encoding="utf-8"))["exit_code"])
    return EarlierStart(key, started_at, exit_code)


def exit_code_of(stop: SystemExit) -> int:
    """The exit code a SystemExit gives the process (None is 0, a message is 1)."""
    if stop.code is None:
        return 0
    if isinstance(stop.code, int):
        return stop.code
    return 1


def write_record(path: Path, record: dict[str, str | int]) -> None:
    """Write one small JSON record (a new file; never replaced by this module)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def run_once(
    folder: Path,
    environment: Mapping[str, str],
    script: str,
    work: Callable[[], int],
    now: Callable[[], datetime] = utc_now,
) -> int:
    """Run work once per job; return its exit code (see the module docstring).

    Args:
        folder: The job records of the state ({state}/jobs/).
        environment: The process environment (HMREC_V2_JOB_KEY).
        script: The entry point's file name, for the record.
        work: The entry point's work; returns its exit code.
        now: The clock (a test passes its own).

    Returns:
        The work's exit code; for a container started again, 0 if the earlier work
        ended with 0 and 1 otherwise, without running anything.
    """
    key = job_key(environment)
    if key is None:
        return work()
    earlier = earlier_start(folder, key)
    if earlier is not None:
        code = 0 if earlier.exit_code == 0 else 1
        LOGGER.warning(
            "job %s: this container was started again; the work started at %s and ended "
            "with %s. Nothing runs and nothing is written; exit %d.",
            key,
            earlier.started_at_utc,
            "no end record" if earlier.exit_code is None else earlier.exit_code,
            code,
        )
        return code
    started_at = now().isoformat(timespec="seconds")
    write_record(
        folder / f"{key}{STARTED_SUFFIX}",
        {"key": key, "script": script, "started_at_utc": started_at},
    )
    code = 1  # what the record says if the work raises
    try:
        code = work()
    except SystemExit as stop:
        code = exit_code_of(stop)
        raise
    finally:
        ended_at = now().isoformat(timespec="seconds")
        write_record(
            folder / f"{key}{ENDED_SUFFIX}",
            {"key": key, "script": script, "exit_code": code, "ended_at_utc": ended_at},
        )
    return code
