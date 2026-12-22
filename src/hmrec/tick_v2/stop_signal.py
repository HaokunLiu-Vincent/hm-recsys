"""A task that the platform stops writes down that it was stopped (v2-s6-m3; mlops_v2.md §6.3).

Vertex AI ends a custom job at its time limit, or when its run is cancelled. A container is usually
asked to stop first (the signal SIGTERM) and killed some seconds later (SIGKILL, which no program
can answer). Vertex AI does not document whether or when it asks: in m2 the K tick's c3-samples
ended 31 s after its limit. So this is a best effort. A try that wrote nothing is still recorded by
the next run's guard (hmrec.tick_v2.tries), and the run's own ERROR entry needs no help of the task.

Two facts decide how the watch is built:

    a container's first process    Linux does not deliver SIGTERM to it unless the process has a
                                   handler for that signal. Without this module the task simply went
                                   on until it was killed
    Python's signal handlers       run in the main thread, between two instructions of Python. A
                                   task spends minutes inside ONE call of polars, torch or LightGBM,
                                   and a handler would wait until that call returns

So the handler set here does nothing. Python also writes the signal's number into a pipe at the
moment the signal arrives (signal.set_wakeup_fd), and a thread of its own waits at the other end of
that pipe. The thread can run while the main thread is inside such a call, because the call releases
Python's lock.

This module imports only the standard library.
"""

import os
import signal
import threading
import traceback
from collections.abc import Callable
from types import FrameType, TracebackType

# The exit code of a process that SIGTERM ended: 128 + 15, as a shell reports it.
STOPPED_EXIT_CODE = 128 + signal.SIGTERM
# The byte that ends the watch. No signal has the number 0.
END_OF_WATCH = b"\0"
NO_WAKEUP = -1


def do_nothing(signal_number: int, frame: FrameType | None) -> None:
    """The handler of SIGTERM: the watching thread does the work (see the module docstring)."""


class StopWatch:
    """Watches for SIGTERM while a unit's work runs (see the module docstring).

        with StopWatch(on_stop) as watch:
            work()
            watch.disarm()
        ...write that the work is done...

    Either on_stop runs and the process leaves, or the code after disarm() runs: never both. So a
    try is recorded as stopped or as done, not as the two.
    """

    def __init__(
        self, on_stop: Callable[[], object], leave: Callable[[int], object] = os._exit
    ) -> None:
        """Prepare the watch.

        Args:
            on_stop: Writes down that the process is being stopped. It runs in the watching thread.
            leave: Ends the process with an exit code at once (a test passes its own). os._exit, not
                sys.exit: the main thread is inside a call that may take minutes to return.
        """
        self.on_stop = on_stop
        self.leave = leave
        self.lock = threading.Lock()
        self.armed = True
        self.thread: threading.Thread | None = None
        self.pipe = (NO_WAKEUP, NO_WAKEUP)
        self.earlier_wakeup = NO_WAKEUP
        self.earlier_handler: signal.Handlers | Callable[[int, FrameType | None], object] | int = (
            signal.SIG_DFL
        )

    def __enter__(self) -> "StopWatch":
        """Start watching. Python sets handlers in its main thread only: elsewhere, no watch."""
        if threading.current_thread() is not threading.main_thread():
            return self
        self.pipe = os.pipe()
        os.set_blocking(self.pipe[1], False)  # set_wakeup_fd takes only a non-blocking end
        self.thread = threading.Thread(target=self.watch, name="stop-watch", daemon=True)
        self.thread.start()
        # The pipe before the handler: a signal that finds the handler also finds the pipe.
        self.earlier_wakeup = signal.set_wakeup_fd(self.pipe[1], warn_on_full_buffer=False)
        earlier = signal.signal(signal.SIGTERM, do_nothing)
        self.earlier_handler = signal.SIG_DFL if earlier is None else earlier
        return self

    def __exit__(
        self,
        error_type: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        """Stop watching: the earlier handler and pipe again, the thread ended."""
        self.disarm()
        if self.thread is None:
            return
        signal.signal(signal.SIGTERM, self.earlier_handler)
        signal.set_wakeup_fd(self.earlier_wakeup)
        read_end, write_end = self.pipe
        os.write(write_end, END_OF_WATCH)
        self.thread.join()
        os.close(read_end)
        os.close(write_end)

    def disarm(self) -> None:
        """From here on a stop is ignored. If one is being written down, this waits for its end."""
        with self.lock:
            self.armed = False

    def watch(self) -> None:
        """The thread: wait for SIGTERM's number in the pipe, then write it down and leave."""
        while True:
            byte = os.read(self.pipe[0], 1)
            if byte == END_OF_WATCH:
                return
            if byte[0] != signal.SIGTERM:
                continue  # another signal that Python handles, for example Ctrl-C
            with self.lock:
                if self.armed:
                    self.armed = False
                    self.stop()

    def stop(self) -> None:
        """Write the stop down, then end the process, also when writing it down failed."""
        try:
            self.on_stop()
        except Exception:
            traceback.print_exc()
        finally:
            self.leave(STOPPED_EXIT_CODE)
