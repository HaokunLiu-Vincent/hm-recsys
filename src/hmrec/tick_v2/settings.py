"""configs/v2/tick.yaml read into typed settings (docs/mlops_v2.md §4-§10, §14).

The file says how a tick runs: its states, its bootstrap, its weeks, its tasks, the machines and
time limits, the release and the acceptance. Nothing of the system is in it: every value of the
system comes from the three locks and the functions of stages 2-5.

load_tick_settings checks the file's shape and, with check_frozen_files, the sha256 of every lock
and frozen config it names, so a tick runs only with the files the config was committed against.
This module imports neither polars, torch nor lightgbm.
"""

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from hmrec.tick_v2.layout import StateNames, plain_state_name

FULL_CUSTOMER, BUYERS = "full-customer", "buyers"
MODES = (FULL_CUSTOMER, BUYERS)
TASKS = (
    "guard",
    "c1-ingest",
    "c2-evaluate",
    "c3-samples",
    "c4-chain-r6",
    "c4-chain-r12",
    "o1-base",
    "o2-prerank",
    "o3-lgb",
    "o4-dcn",
    "o5-shard",
    "o6-dcn",
    "o7-decide",
    "o8-publish",
)
CLOSE_TASKS = ("c2-evaluate", "c3-samples", "c4-chain-r6", "c4-chain-r12")
SHARD_TASKS = ("o5-shard", "o6-dcn")
CPU, GPU = "cpu", "gpu"


@dataclass(frozen=True)
class StateSettings:
    """One pipeline state of the config.

    Attributes:
        key: "rehearsal" or "pipeline".
        name: Its state name ("s6m1-rehearsal").
        mode: "buyers" or "full-customer".
        milestone: The milestone whose jobs may tick it.
    """

    key: str
    name: str
    mode: str
    milestone: str


@dataclass(frozen=True)
class FrozenEntry:
    """A committed folder or file of a frozen state that the bootstrap copies.

    Attributes:
        state: The frozen state ("states/s5m0-test").
        path: The folder or the file, relative to that state.
        is_file: True for one file (its record is <stem>.json beside it), False for a folder
            (its record is <folder>.json beside it).
    """

    state: str
    path: str
    is_file: bool


@dataclass(frozen=True)
class TaskSettings:
    """One task of the tick.

    Attributes:
        name: The task's name.
        machine: "cpu" or "gpu".
        timeout_minutes: Its custom job's time limit.
        after: The tasks it waits for.
        opens: True for a task of the open half (a close-only tick does not run it).
        loop: True for a task that runs once per shard.
        ignore_upstream_failure: True for o7-decide.
    """

    name: str
    machine: str
    timeout_minutes: int
    after: tuple[str, ...]
    opens: bool
    loop: bool
    ignore_upstream_failure: bool


@dataclass(frozen=True)
class WeekSettings:
    """A week the tick knows by its anchor.

    Attributes:
        name: "T4" or "K".
        anchor: Its first day.
        label_end: Its last day, for a week the fold manifest does not hold (K); else None.
    """

    name: str
    anchor: date
    label_end: date | None


@dataclass(frozen=True)
class TickSettings:
    """configs/v2/tick.yaml.

    Attributes:
        raw: The whole document (for the parts read where they are used).
        state_folder: "states".
        states: The pipeline states by key.
        bootstrap: The bootstrap's folders, then its rehearsal inputs.
        rehearsal_inputs: The frozen inputs of a buyers-mode rehearsal.
        window: T4's training window.
        weeks: The weeks by name.
        replay_anchors: The anchors of the full-customer replay (m2).
        rehearsal_anchors: The anchors of m1's rehearsal ticks.
        close_only: The anchors of close-only ticks (m1).
        tasks: The tasks by name, in TASKS order.
        parallelism: The shard loop's parallelism.
        frozen: (path, sha256) of every lock and frozen config.
        injection_states: The states where a failure may be injected on purpose.
    """

    raw: Mapping[str, Any]
    state_folder: str
    states: Mapping[str, StateSettings]
    bootstrap: tuple[FrozenEntry, ...]
    rehearsal_inputs: tuple[FrozenEntry, ...]
    window: tuple[str, ...]
    weeks: Mapping[str, WeekSettings]
    replay_anchors: tuple[date, ...]
    rehearsal_anchors: tuple[date, ...]
    close_only: tuple[date, ...]
    tasks: Mapping[str, TaskSettings]
    parallelism: int
    frozen: tuple[tuple[str, str], ...]
    injection_states: tuple[str, ...]

    def state(self, name: str) -> StateSettings:
        """The pipeline state of that name.

        Raises:
            ValueError: If the config names no such state.
        """
        for entry in self.states.values():
            if entry.name == name:
                return entry
        raise ValueError(f"configs/v2/tick.yaml names no pipeline state {name!r}")

    def names(self, name: str) -> StateNames:
        """The names of a pipeline state and of the states next to it."""
        return StateNames(self.state_folder, self.state(name).name)

    def week_at(self, anchor: date) -> WeekSettings:
        """The week whose anchor this is.

        Raises:
            ValueError: If the config knows no week at that anchor.
        """
        for week in self.weeks.values():
            if week.anchor == anchor:
                return week
        raise ValueError(f"configs/v2/tick.yaml knows no week at {anchor.isoformat()}")

    def anchors_of(self, name: str) -> tuple[date, ...]:
        """Every anchor a state ticks, in order: its opening ticks, then its close-only ones."""
        mode = self.state(name).mode
        if mode == BUYERS:
            return tuple(sorted((*self.rehearsal_anchors, *self.close_only)))
        return self.replay_anchors

    def is_close_only(self, name: str, anchor: date) -> bool:
        """True for a close-only tick of a buyers-mode state."""
        return self.state(name).mode == BUYERS and anchor in self.close_only


def as_date(value: object) -> date:
    """A YAML date (or ISO text) as a date."""
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value))


def file_sha256(path: Path) -> str:
    """The sha256 of a file, read in blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_states(document: Mapping[str, Any]) -> dict[str, StateSettings]:
    """The pipeline states.

    Raises:
        ValueError: For an unknown mode or a name that is not a v2 state name.
    """
    states = {}
    for key, entry in document["states"].items():
        mode = str(entry["mode"])
        if mode not in MODES:
            raise ValueError(f"state {key}: mode {mode!r} is not one of {MODES}")
        name = plain_state_name(str(entry["name"]))
        states[str(key)] = StateSettings(str(key), name, mode, str(entry["milestone"]))
    return states


def frozen_entry(entry: Mapping[str, Any]) -> FrozenEntry:
    """One bootstrap entry: a folder or a file of a frozen state.

    Raises:
        ValueError: If it names both or neither, or leaves its state.
    """
    if ("folder" in entry) == ("file" in entry):
        raise ValueError(f"a bootstrap entry names a folder or a file: {dict(entry)}")
    path = str(entry.get("folder", entry.get("file")))
    if path.startswith("/") or ".." in Path(path).parts:
        raise ValueError(f"a bootstrap entry stays inside its state: {path!r}")
    return FrozenEntry(str(entry["state"]), path, "file" in entry)


def read_tasks(document: Mapping[str, Any]) -> dict[str, TaskSettings]:
    """The tasks, in TASKS order.

    Raises:
        ValueError: If the tasks are not exactly TASKS, or a task waits for an unknown one.
    """
    raw = document["tasks"]
    if tuple(raw) != TASKS:
        raise ValueError(f"the tasks are {list(raw)}, expected {list(TASKS)} in that order")
    tasks = {}
    for name in TASKS:
        entry = raw[name]
        machine = str(entry["machine"])
        if machine not in (CPU, GPU):
            raise ValueError(f"{name}: machine {machine!r} is not cpu or gpu")
        after = tuple(str(task) for task in entry.get("after", []))
        unknown = [task for task in after if task not in TASKS]
        if unknown:
            raise ValueError(f"{name} waits for unknown tasks {unknown}")
        tasks[name] = TaskSettings(
            name=name,
            machine=machine,
            timeout_minutes=int(entry["timeout_minutes"]),
            after=after,
            opens=bool(entry.get("opens", False)),
            loop=entry.get("loop") == "shards",
            ignore_upstream_failure=bool(entry.get("ignore_upstream_failure", False)),
        )
    return tasks


def read_weeks(document: Mapping[str, Any]) -> dict[str, WeekSettings]:
    """The weeks the tick knows by their anchors."""
    weeks = {}
    for name, entry in document["weeks"].items():
        label_end = entry.get("label_end")
        weeks[str(name)] = WeekSettings(
            str(name), as_date(entry["anchor"]), None if label_end is None else as_date(label_end)
        )
    return weeks


def frozen_files(document: Mapping[str, Any]) -> tuple[tuple[str, str], ...]:
    """(path, sha256) of every lock and frozen config the config names."""
    entries = [*document["locks"], *document["frozen_configs"]]
    return tuple((str(entry["path"]), str(entry["sha256"])) for entry in entries)


def parse_tick_settings(document: Mapping[str, Any]) -> TickSettings:
    """The settings of a loaded configs/v2/tick.yaml.

    Raises:
        ValueError: If the file is not in its final form or a part is malformed.
    """
    if document.get("status") != "final":
        raise ValueError("configs/v2/tick.yaml is not in its final form (status: final)")
    bootstrap = document["bootstrap"]
    rehearsal = document["rehearsal"]
    parallelism = int(document["loop"]["parallelism"])
    if parallelism < 1:
        raise ValueError(f"the loop's parallelism is at least 1, got {parallelism}")
    return TickSettings(
        raw=document,
        state_folder=str(document["state_folder"]),
        states=read_states(document),
        bootstrap=tuple(frozen_entry(entry) for entry in bootstrap["folders"]),
        rehearsal_inputs=tuple(frozen_entry(entry) for entry in bootstrap["rehearsal_inputs"]),
        window=tuple(str(week) for week in bootstrap["window"]),
        weeks=read_weeks(document),
        replay_anchors=tuple(as_date(value) for value in document["replay"]["anchors"]),
        rehearsal_anchors=tuple(as_date(value) for value in rehearsal["anchors"]),
        close_only=tuple(as_date(value) for value in rehearsal["close_only"]),
        tasks=read_tasks(document),
        parallelism=parallelism,
        frozen=frozen_files(document),
        injection_states=tuple(
            str(name) for name in document["failure_injection"]["allowed_states"]
        ),
    )


def load_tick_settings(config_file: Path) -> TickSettings:
    """Read configs/v2/tick.yaml (see parse_tick_settings)."""
    return parse_tick_settings(yaml.safe_load(config_file.read_text(encoding="utf-8")))


def changed_frozen_files(project_root: Path, frozen: Sequence[tuple[str, str]]) -> list[str]:
    """The locks and frozen configs whose sha256 differs from the config's (or that are missing)."""
    changed = []
    for path, expected in frozen:
        file = project_root / path
        if not file.exists() or file_sha256(file) != expected:
            changed.append(path)
    return changed


def check_frozen_files(project_root: Path, settings: TickSettings) -> None:
    """Every lock and frozen config is the file the config was committed against.

    Raises:
        ValueError: Naming every file that changed.
    """
    changed = changed_frozen_files(project_root, settings.frozen)
    if changed:
        raise ValueError(f"a lock or a frozen config differs from configs/v2/tick.yaml: {changed}")
