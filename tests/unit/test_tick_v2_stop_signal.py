"""A task that the platform stops writes down that it was stopped (v2-s6-m3; stop_signal).

The first test is the real case: a process of its own whose main thread is inside ONE long native
call (zlib on random bytes) when SIGTERM arrives. The others stop this process, with a `leave` that
only notes the exit code.
"""

import json
import signal
import subprocess
import sys
import threading
from datetime import date
from pathlib import Path

import pytest

from hmrec.tick_v2.layout import PipelineState
from hmrec.tick_v2.records import KILLED, read_json, task_rows
from hmrec.tick_v2.stop_signal import STOPPED_EXIT_CODE, StopWatch

T4 = date(2020, 9, 16)
# One unit of a made-up T4 tick. zlib.compress(…, 9) of random bytes runs for seconds in one call.
UNIT = """
import os, sys, time, zlib
from datetime import date
from pathlib import Path
from hmrec.tick_v2.guard import RunIdentity, TickPlan
from hmrec.tick_v2.layout import PipelineState
from hmrec.tick_v2.task import UnitContext, run_unit

def work():
    data = os.urandom(200_000_000)
    print("working", flush=True)
    zlib.compress(data, 9)
    print("the work ended", flush=True)
    return [], {}

plan = TickPlan(date(2020, 9, 16), "T4", 1, "open", "states/smoke-20200916-a1", True, ("T4",))
identity = RunIdentity("run-1", "a" * 40, "sha256:1", "sha256:2")
state = PipelineState(Path(sys.argv[1]))
run_unit(UnitContext(state, plan, identity, "c3-samples", "c3-samples-7", {}, ""), work,
         time.perf_counter)
"""


def test_a_stopped_task_writes_its_line_first_then_its_record_and_leaves(tmp_path: Path) -> None:
    process = subprocess.Popen([sys.executable, "-c", UNIT, str(tmp_path)], text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)  # fmt: skip
    assert process.stdout is not None
    assert process.stdout.readline() == "working\n"
    process.send_signal(signal.SIGTERM)
    out, _ = process.communicate(timeout=60)
    # It left while the native call was still running, with the exit code of a stopped process.
    assert process.returncode == STOPPED_EXIT_CODE == 143
    assert "the work ended" not in out
    line = json.loads(out.splitlines()[0])
    assert (line["hmrec_alert"], line["unit"], line["severity"]) == (
        "step_failed", "c3-samples", "ERROR")  # fmt: skip
    assert line["message"].startswith("c3-samples killed: the platform stopped it (SIGTERM)")
    state = PipelineState(tmp_path)
    record = read_json(state.failed_file(T4, 1, "c3-samples", "c3-samples-7"))
    assert (record["status"], record["error_type"], record["injected"]) == (
        KILLED, "SIGTERM", False)  # fmt: skip
    assert record["seconds"] > 0
    rows = [(row["status"], row["detail"], float(row["seconds"]) >= 0)
            for row in task_rows(state.results)]  # fmt: skip
    assert rows == [(KILLED, "SIGTERM", True)]
    assert not state.task_file(T4, 1, "c3-samples").exists()


def test_a_stop_after_the_work_ended_is_ignored() -> None:
    written: list[str | int] = []
    with StopWatch(lambda: written.append("stopped"), written.append) as watch:
        watch.disarm()
        # The pipe keeps the order: the thread reads this signal before the end of the watch.
        signal.raise_signal(signal.SIGTERM)
    assert written == []


def test_a_stop_is_written_once_and_another_signal_is_not_a_stop() -> None:
    written: list[str] = []
    codes: list[int] = []
    left = threading.Event()

    def leave(code: int) -> None:
        codes.append(code)
        left.set()

    earlier = signal.signal(signal.SIGUSR1, lambda number, frame: None)
    try:
        with StopWatch(lambda: written.append("stopped"), leave):
            signal.raise_signal(signal.SIGUSR1)
            signal.raise_signal(signal.SIGTERM)
            assert left.wait(timeout=30)
            signal.raise_signal(signal.SIGTERM)
    finally:
        signal.signal(signal.SIGUSR1, earlier)
    assert (written, codes) == (["stopped"], [STOPPED_EXIT_CODE])


def test_the_process_leaves_also_when_the_stop_cannot_be_written(
    capsys: pytest.CaptureFixture[str],
) -> None:
    codes: list[int] = []
    left = threading.Event()

    def write() -> None:
        raise OSError("the mount is gone")

    def leave(code: int) -> None:
        codes.append(code)
        left.set()

    with StopWatch(write, leave):
        signal.raise_signal(signal.SIGTERM)
        assert left.wait(timeout=30)
    assert codes == [STOPPED_EXIT_CODE]
    assert "the mount is gone" in capsys.readouterr().err


def open_files() -> int:
    """How many files, pipes and sockets this process holds open."""
    return len(list(Path("/dev/fd").iterdir()))


def test_the_watch_leaves_the_handler_and_the_pipe_as_it_found_them() -> None:
    def wakeup() -> int:
        """The pipe Python writes signals to (-1: none), left as it is."""
        found = signal.set_wakeup_fd(-1)
        signal.set_wakeup_fd(found)
        return found

    before = (signal.getsignal(signal.SIGTERM), wakeup())
    files = open_files()
    with pytest.raises(RuntimeError, match="the work failed"), StopWatch(lambda: None):
        assert signal.getsignal(signal.SIGTERM) is not before[0]
        raise RuntimeError("the work failed")
    assert (signal.getsignal(signal.SIGTERM), wakeup()) == before
    assert open_files() == files


def test_outside_the_main_thread_nothing_is_watched() -> None:
    handlers: list[object] = []

    def unit() -> None:
        with StopWatch(lambda: None) as watch:
            handlers.append(signal.getsignal(signal.SIGTERM))
            watch.disarm()

    thread = threading.Thread(target=unit)
    thread.start()
    thread.join()
    assert handlers == [signal.getsignal(signal.SIGTERM)]
