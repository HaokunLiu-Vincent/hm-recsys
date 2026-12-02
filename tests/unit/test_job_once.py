"""A v2 job's work runs once, also when its container is started again (hmrec.job_once).

The case these tests rebuild is the first smoke test of v2-s1-m2: the work fails, the
container exits with an error, and Vertex AI starts it again within the same job.
"""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from hmrec.job_once import (
    JOB_KEY_VARIABLE,
    EarlierStart,
    earlier_start,
    exit_code_of,
    job_key,
    run_once,
    without_job_key,
)

KEY = "s1m2-gpu-smoke-20261203t101500z-0a1b2c3d"
ENVIRONMENT = {JOB_KEY_VARIABLE: KEY, "HMREC_V2_THREADS": "all"}


def _clock() -> datetime:
    return datetime(2026, 12, 3, 10, 15, 0, tzinfo=UTC)


class Counter:
    """A piece of work that counts its runs and returns a fixed exit code."""

    def __init__(self, code: int) -> None:
        """Remember the exit code; no run yet."""
        self.code = code
        self.runs = 0

    def __call__(self) -> int:
        self.runs += 1
        return self.code


def test_the_first_container_runs_the_work_and_records_its_start_and_end(tmp_path: Path) -> None:
    work = Counter(0)
    assert run_once(tmp_path, ENVIRONMENT, "v2_gpu_smoke.py", work, now=_clock) == 0
    assert work.runs == 1
    started = json.loads((tmp_path / f"{KEY}.started.json").read_text(encoding="utf-8"))
    ended = json.loads((tmp_path / f"{KEY}.ended.json").read_text(encoding="utf-8"))
    assert started == {
        "key": KEY,
        "script": "v2_gpu_smoke.py",
        "started_at_utc": "2026-12-03T10:15:00+00:00",
    }
    assert ended["exit_code"] == 0 and ended["script"] == "v2_gpu_smoke.py"


def test_a_restarted_container_runs_nothing_and_writes_nothing(tmp_path: Path) -> None:
    failing = Counter(1)
    assert run_once(tmp_path, ENVIRONMENT, "v2_gpu_smoke.py", failing, now=_clock) == 1
    records = sorted(path.name for path in tmp_path.iterdir())
    # Vertex AI starts the container again: the work does not run a second time.
    for _restart in range(4):
        again = Counter(0)
        assert run_once(tmp_path, ENVIRONMENT, "v2_gpu_smoke.py", again, now=_clock) == 1
        assert again.runs == 0
    assert sorted(path.name for path in tmp_path.iterdir()) == records
    # After a work that ended with 0, a restart exits with 0, also without running.
    other = {JOB_KEY_VARIABLE: "s1m2-bench-cpu-20261203t101500z-00000000"}
    assert run_once(tmp_path, other, "v2_gpu_bench.py", Counter(0), now=_clock) == 0
    again = Counter(1)
    assert run_once(tmp_path, other, "v2_gpu_bench.py", again, now=_clock) == 0
    assert again.runs == 0


def test_a_start_without_an_end_counts_as_failed(tmp_path: Path) -> None:
    (tmp_path / f"{KEY}.started.json").write_text(
        json.dumps({"key": KEY, "script": "x.py", "started_at_utc": "2026-12-03T10:00:00+00:00"}),
        encoding="utf-8",
    )
    assert earlier_start(tmp_path, KEY) == EarlierStart(KEY, "2026-12-03T10:00:00+00:00", None)
    work = Counter(0)
    assert run_once(tmp_path, ENVIRONMENT, "x.py", work, now=_clock) == 1
    assert work.runs == 0


def test_a_work_that_exits_or_raises_still_gets_its_end_record(tmp_path: Path) -> None:
    def exits() -> int:
        raise SystemExit(3)

    with pytest.raises(SystemExit):
        run_once(tmp_path, ENVIRONMENT, "x.py", exits, now=_clock)
    assert earlier_start(tmp_path, KEY) == EarlierStart(KEY, "2026-12-03T10:15:00+00:00", 3)

    other = {JOB_KEY_VARIABLE: "s1m2-other-20261203t101500z-00000000"}

    def raises() -> int:
        raise RuntimeError("a step failed")

    with pytest.raises(RuntimeError, match="a step failed"):
        run_once(tmp_path, other, "x.py", raises, now=_clock)
    recorded = earlier_start(tmp_path, other[JOB_KEY_VARIABLE])
    assert recorded is not None and recorded.exit_code == 1


def test_without_a_key_the_work_runs_every_time_and_nothing_is_written(tmp_path: Path) -> None:
    work = Counter(0)
    for _run in range(2):
        assert run_once(tmp_path, {}, "x.py", work, now=_clock) == 0
    assert work.runs == 2 and list(tmp_path.iterdir()) == []


def test_the_key_is_checked_and_a_steps_process_does_not_get_it() -> None:
    assert job_key(ENVIRONMENT) == KEY and job_key({}) is None
    for bad in ("", "Upper-case", "a/../b", "-starts-with-a-dash", "x" * 129):
        with pytest.raises(ValueError, match=JOB_KEY_VARIABLE):
            job_key({JOB_KEY_VARIABLE: bad})
    assert without_job_key(ENVIRONMENT) == {"HMREC_V2_THREADS": "all"}
    assert JOB_KEY_VARIABLE in ENVIRONMENT  # the original environment is not changed


def test_the_exit_code_of_a_system_exit() -> None:
    assert exit_code_of(SystemExit()) == 0
    assert exit_code_of(SystemExit(2)) == 2
    assert exit_code_of(SystemExit("a message")) == 1
