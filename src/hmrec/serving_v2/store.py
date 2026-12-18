"""The release the service of v2 holds, and how it follows the pointer (docs/mlops_v2.md §11).

    ReleaseStore     reads {state}/pointer/current.json, loads the release it names with
                     hmrec.serving_release, and keeps it in memory.
    PointerWatcher   a thread that asks the store to look at the pointer again every
                     `poll_seconds` seconds.

Switching without a restart: when the pointer's text changes, the release it names is loaded and
checked COMPLETELY (hmrec.serving_release.load_pointed: the manifest's sha256, the release's
state, the serving form with every check of hmrec.serving_set) next to the old one, and only then
put in its place. A request sees the old release or the new one, never a half-loaded one.

The pointer's text is read ONCE per look, and the release is loaded from that text: the text the
store remembers is always the text of the release it serves.

A release that fails to load (a withdrawn or rehearsal release, a wrong sha256, a missing file)
leaves the old one in place. The failure is written as an alert line (kind
"prediction_set_load_failed", the kind the alert policies match), once for each pointer text, and
the load is tried again at every poll: a file that was only late appears then. At start-up there
is no old release: the service then answers 503 until a release loads.

The state is only read. This module imports the standard library, numpy (through
hmrec.serving_set), hmrec.serving_release and hmrec.structured_logs, and nothing else.
"""

import threading
from dataclasses import dataclass
from pathlib import Path

from hmrec.serving_release import (
    LoadedRelease,
    ReleaseError,
    load_pointed,
    parse_pointer,
    read_pointer_text,
)
from hmrec.structured_logs import (
    PREDICTION_SET_LOAD_FAILED,
    SEVERITY_INFO,
    emit_alert,
    json_line,
    write_line,
)

LOG_KIND_FIELD = "hmrec_log"
LOG_KIND_SWITCH = "release_loaded"
# The key of the "once per pointer text" rule when the pointer itself cannot be read.
UNREADABLE_POINTER = "<the pointer cannot be read>"
UNCHANGED = "unchanged"
LOADED = "loaded"
FAILED = "failed"


@dataclass(frozen=True)
class ServedRelease:
    """A release in memory.

    Attributes:
        release: The loaded release (its info and its checked serving form).
        pointer_text: The exact text of pointer/current.json the release was loaded for.
    """

    release: LoadedRelease
    pointer_text: str


def named_release(pointer_text: str) -> str:
    """The release a pointer's text names, or "" if the text is not a pointer (for the alert)."""
    try:
        return parse_pointer(pointer_text)["release"]
    except ReleaseError:
        return ""


class ReleaseStore:
    """The release the service answers from; replaced when the pointer changes."""

    def __init__(self, state_root: Path) -> None:
        """Remember where the state is; nothing is read yet.

        Args:
            state_root: The pipeline's state (a read-only mount).
        """
        self._state_root = state_root
        self._current: ServedRelease | None = None
        # The pointer text whose load failed last: its alert line is written once.
        self._failed_pointer_text: str | None = None
        # One refresh at a time: the start-up load and the watcher never overlap.
        self._lock = threading.Lock()

    @property
    def current(self) -> ServedRelease | None:
        """The release that is served now; None until the first release has loaded."""
        return self._current

    def refresh(self) -> str:
        """Look at the pointer and load the release it names if its text changed.

        Returns:
            "unchanged" if the pointer's text is the one of the release in memory, "loaded" if a
            new release was loaded and put in place, "failed" if the pointer or the release could
            not be loaded (the old release stays).
        """
        with self._lock:
            try:
                pointer_text = read_pointer_text(self._state_root)
            except ReleaseError as error:
                self._failed(UNREADABLE_POINTER, str(error), "")
                return FAILED
            if self._current is not None and pointer_text == self._current.pointer_text:
                return UNCHANGED
            try:
                loaded = load_pointed(self._state_root, parse_pointer(pointer_text))
            except ReleaseError as error:
                self._failed(pointer_text, str(error), named_release(pointer_text))
                return FAILED
            previous = self._current
            # One assignment: a request reads the old release or the new one.
            self._current = ServedRelease(loaded, pointer_text)
            self._failed_pointer_text = None
            self._log_switch(loaded, previous)
            return LOADED

    def _log_switch(self, loaded: LoadedRelease, previous: ServedRelease | None) -> None:
        """Write the line that says which release is served now (no customer id in it)."""
        fields = {
            LOG_KIND_FIELD: LOG_KIND_SWITCH,
            "release": loaded.info.release_id,
            "state": loaded.info.state,
            "ranker": loaded.info.ranker,
            "previous_release": "" if previous is None else previous.release.info.release_id,
            "n_customers": loaded.serving.record.n_customers,
        }
        write_line(json_line(SEVERITY_INFO, "release loaded", fields))

    def _failed(self, pointer_text: str, reason: str, release: str) -> None:
        """Write the alert line of a failed load, once for each pointer text."""
        if pointer_text == self._failed_pointer_text:
            return
        self._failed_pointer_text = pointer_text
        kept = "" if self._current is None else self._current.release.info.release_id
        fields = {"release": release, "reason": reason, "still_serving": kept}
        emit_alert(PREDICTION_SET_LOAD_FAILED, "a release could not be loaded", fields)


class PointerWatcher(threading.Thread):
    """Calls ReleaseStore.refresh every `poll_seconds` seconds, in its own thread."""

    def __init__(self, store: ReleaseStore, poll_seconds: float) -> None:
        """Prepare the thread (start() runs it).

        Args:
            store: The store to refresh.
            poll_seconds: Seconds between two looks at the pointer; > 0.

        Raises:
            ValueError: If poll_seconds is not positive.
        """
        if poll_seconds <= 0:
            raise ValueError(f"poll_seconds must be > 0, got {poll_seconds}")
        # daemon: the thread never keeps the process alive when the server stops.
        super().__init__(name="pointer-watcher-v2", daemon=True)
        self._store = store
        self._poll_seconds = poll_seconds
        self._stopped = threading.Event()

    def run(self) -> None:
        """Wait, refresh, and again, until stop() is called."""
        # wait() returns True as soon as stop() sets the event, False after the timeout.
        while not self._stopped.wait(self._poll_seconds):
            self._store.refresh()

    def stop(self) -> None:
        """End the thread after its current wait or refresh."""
        self._stopped.set()
