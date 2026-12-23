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

from hmrec.tick_v2.layout import SHARD_PHASE, StateNames, plain_state_name

FULL_CUSTOMER, BUYERS = "full-customer", "buyers"
MODES = (FULL_CUSTOMER, BUYERS)
SERVED, REHEARSAL_RELEASES = "served", "rehearsal"
RELEASE_KINDS = (SERVED, REHEARSAL_RELEASES)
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
    "o4-ready",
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
        key: Its key in the config ("rehearsal", "pipeline"); "drill-<drill>" for a drill state.
        name: Its state name ("s6m1-rehearsal").
        mode: "buyers" or "full-customer".
        milestone: The milestone whose jobs may tick it.
        customers: A full-customer state's customer list (a key of
            modes.full-customer.customer_lists); "" in buyers mode.
        releases: "served" (its releases are published or degraded, and the service may answer
            from them) or "rehearsal" (never served: a buyers-mode state, and the smoke).
    """

    key: str
    name: str
    mode: str
    milestone: str
    customers: str = ""
    releases: str = REHEARSAL_RELEASES


@dataclass(frozen=True)
class DrillSettings:
    """One milestone's drills (configs/v2/tick.yaml, drills and more_drills; docs/mlops_v2.md §15).

    Attributes:
        prefix: What the name of every drill state begins with.
        note: The note of every alert line a task writes on a drill state.
        names: The drill states' names, each of them also one of TickSettings.states.
    """

    prefix: str
    note: str
    names: tuple[str, ...]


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
        ignore_upstream_failure: True for o4-ready and o7-decide.
    """

    name: str
    machine: str
    timeout_minutes: int
    after: tuple[str, ...]
    opens: bool
    loop: bool
    ignore_upstream_failure: bool


@dataclass(frozen=True)
class CustomerList:
    """A full-customer state's customers and their shards (docs/mlops_v2.md §5).

    Attributes:
        name: Its key ("all", "smoke").
        map_file: The customer map, relative to the inputs (every customer), or "".
        frozen: (state, file) of a frozen query list whose customers are the list, or None.
        customers: How many customers the list holds.
        shard_count: How many shards the cut gives.
        shard_size: Customers per shard (the last shard holds the rest).
    """

    name: str
    map_file: str
    frozen: tuple[str, str] | None
    customers: int
    shard_count: int
    shard_size: int

    def shard_bounds(self) -> list[tuple[int, int]]:
        """[start, end) positions of each shard in the sorted list.

        Raises:
            ValueError: If the cut does not give shard_count non-empty shards.
        """
        bounds = [
            (start, min(start + self.shard_size, self.customers))
            for start in range(0, self.customers, self.shard_size)
        ]
        if len(bounds) != self.shard_count:
            raise ValueError(
                f"{self.customers} customers in shards of {self.shard_size} give {len(bounds)} "
                f"shards, not the config's {self.shard_count}"
            )
        return bounds


@dataclass(frozen=True)
class FullCustomerSettings:
    """modes.full-customer of the config.

    Attributes:
        lists: The customer lists by name.
        shard_name: The shards' name pattern ("S{shard:02d}", the shard numbered from 1).
        shard_phase: The phase a shard has in its view of the fold manifest.
        query_id_base: The query_id of customer_idx 0 in each week's shards.
    """

    lists: Mapping[str, CustomerList]
    shard_name: str
    shard_phase: str
    query_id_base: Mapping[str, int]

    def shard_names(self, list_name: str) -> tuple[str, ...]:
        """The shards of a customer list, in order: S01, S02, ..."""
        count = len(self.lists[list_name].shard_bounds())
        return tuple(self.shard_name.format(shard=number) for number in range(1, count + 1))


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
        states: The pipeline states by key, the drill states among them.
        drills: Each milestone's drills: their prefix, note and state names (v2-s6-m4's first).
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
        injection_states: The states where a failure may be injected on purpose: those the config
            names, and every drill state.
        full: modes.full-customer (the customer lists, the shards, the query ids).
        buyers_view_readers: How many shard files c3-samples reads at once (v2-s6-m3).
        r12_deterministic: True if R12's weekly update runs under torch's deterministic
            algorithms (v2-s6-m3; off until the user's decision 4 of 2026-12-22 turns it on).
    """

    raw: Mapping[str, Any]
    state_folder: str
    states: Mapping[str, StateSettings]
    drills: tuple[DrillSettings, ...]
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
    full: FullCustomerSettings
    buyers_view_readers: int
    r12_deterministic: bool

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

    def shards_of(self, name: str, week: str) -> tuple[str, ...]:
        """Every shard of a tick of this state: the week itself in buyers mode, else S01 ..."""
        state = self.state(name)
        if state.mode == BUYERS:
            return (week,)
        return self.full.shard_names(state.customers)

    def customer_list(self, name: str) -> CustomerList:
        """A full-customer state's customer list.

        Raises:
            ValueError: For a buyers-mode state.
        """
        state = self.state(name)
        if state.mode == BUYERS:
            raise ValueError(f"{name} is a buyers-mode state: its buyers are a frozen query list")
        return self.full.lists[state.customers]

    def serves(self, name: str) -> bool:
        """True if the state's releases may be served (published or degraded)."""
        return self.state(name).releases == SERVED

    @property
    def drill_names(self) -> tuple[str, ...]:
        """Every drill state's name, of every milestone."""
        return tuple(name for drills in self.drills for name in drills.names)

    def is_drill(self, name: str) -> bool:
        """True for a drill state."""
        return name in self.drill_names

    def drill_note(self, name: str) -> str:
        """The note of the alert lines a job writes on a state with a drills' prefix.

        The state may lie next to a drill's (its bootstrap, its work state): the prefix decides.

        Raises:
            ValueError: If no drills have that prefix.
        """
        for drills in self.drills:
            if name.startswith(drills.prefix):
                return drills.note
        raise ValueError(f"{name!r} has no drills' prefix")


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


def drill_sections(document: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Each milestone's drills in the config: v2-s6-m4's, then those of the milestones after it."""
    return [document["drills"], *document["more_drills"]]


def drill_entries(drills: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """The drill states of one milestone's section, as entries of the config's `states`.

    A drill has `tries` states: {prefix}<drill>, then {prefix}<drill>-r2, -r3, because a state is
    never cleaned for a second try.
    """
    entries = {}
    for drill, entry in drills["states"].items():
        for number in range(1, int(drills["tries"]) + 1):
            drill_try = str(drill) if number == 1 else f"{drill}-r{number}"
            entries[f"drill-{drill_try}"] = {
                **entry,
                "name": f"{drills['prefix']}{drill_try}",
                "milestone": str(drills["milestone"]),
            }
    return entries


def state_settings(key: str, entry: Mapping[str, Any], lists: Mapping[str, Any]) -> StateSettings:
    """One state of the config.

    Args:
        key: Its key.
        entry: Its name, mode, milestone, customers and releases.
        lists: The customer lists of modes.full-customer.

    Raises:
        ValueError: For an unknown mode or kind of releases, a name that is not a v2 state name, a
            full-customer state without one customer list, or a buyers-mode state that is served.
    """
    mode = str(entry["mode"])
    if mode not in MODES:
        raise ValueError(f"state {key}: mode {mode!r} is not one of {MODES}")
    name = plain_state_name(str(entry["name"]))
    customers = str(entry.get("customers", ""))
    releases = str(entry.get("releases", REHEARSAL_RELEASES))
    if releases not in RELEASE_KINDS:
        raise ValueError(f"state {key}: releases {releases!r} is not one of {RELEASE_KINDS}")
    if (mode == FULL_CUSTOMER) != bool(customers) or (customers and customers not in lists):
        raise ValueError(f"state {key}: a full-customer state names one customer list")
    if mode == BUYERS and releases != REHEARSAL_RELEASES:
        raise ValueError(f"state {key}: a buyers-mode release is never served")
    return StateSettings(key, name, mode, str(entry["milestone"]), customers, releases)


def read_states(document: Mapping[str, Any]) -> dict[str, StateSettings]:
    """The pipeline states, then the drill states.

    Raises:
        ValueError: If a state is malformed (state_settings), or two have the same key or name.
    """
    lists = document["modes"][FULL_CUSTOMER]["customer_lists"]
    entries = dict(document["states"])
    for section in drill_sections(document):
        added = drill_entries(section)
        if set(added) & set(entries):
            raise ValueError(
                f"two drills have the same number: {sorted(set(added) & set(entries))}"
            )
        entries.update(added)
    states = {str(key): state_settings(str(key), entry, lists) for key, entry in entries.items()}
    names = [state.name for state in states.values()]
    if len(set(names)) != len(names):
        raise ValueError("two states of configs/v2/tick.yaml have the same name")
    return states


def read_drills(section: Mapping[str, Any], states: Mapping[str, StateSettings]) -> DrillSettings:
    """One milestone's drills: their prefix, note and state names.

    Raises:
        ValueError: If a state that is none of these drills has their prefix, or the note is empty.
    """
    prefix, note = str(section["prefix"]), str(section["note"])
    names = tuple(states[key].name for key in drill_entries(section))
    others = [state.name for state in states.values() if state.name not in names]
    wrong = [name for name in others if name.startswith(prefix)]
    if wrong or not note.strip():
        raise ValueError(f"the prefix {prefix!r} is the drills' alone ({wrong}), and needs a note")
    return DrillSettings(prefix, note, names)


def read_full_customer(document: Mapping[str, Any]) -> FullCustomerSettings:
    """modes.full-customer: the customer lists, the shards' names and phase, the query ids.

    Raises:
        ValueError: If a list names both a map and a frozen file or neither, or its cut does not
            give its shard count.
    """
    raw = document["modes"][FULL_CUSTOMER]
    lists = {}
    for name, entry in raw["customer_lists"].items():
        frozen = entry.get("frozen")
        if ("map" in entry) == (frozen is not None):
            raise ValueError(f"customer list {name}: names a map or a frozen file, not both")
        shards = entry["shards"]
        listed = CustomerList(
            str(name),
            str(entry.get("map", "")),
            None if frozen is None else (str(frozen["state"]), str(frozen["file"])),
            int(entry["customers"]),
            int(shards["count"]),
            int(shards["size"]),
        )
        listed.shard_bounds()
        lists[str(name)] = listed
    bases = {str(week): int(base) for week, base in raw["query_id_base"].items()}
    phase = str(raw["shard_phase"])
    if phase != SHARD_PHASE:
        raise ValueError(f"shard_phase is {phase!r}; hmrec.tick_v2.view knows {SHARD_PHASE!r}")
    return FullCustomerSettings(lists, str(raw["shard_name"]), phase, bases)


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


def read_injection_states(
    document: Mapping[str, Any], drills: Sequence[DrillSettings]
) -> tuple[str, ...]:
    """The states where a failure may be injected: the config's, and the drills' if it says so."""
    injection = document["failure_injection"]
    named = tuple(str(name) for name in injection["allowed_states"])
    if injection["drills"] is not True:
        return named
    return (*named, *(name for section in drills for name in section.names))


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
    readers = int(document["buyers_view"]["readers"])
    if readers < 1:
        raise ValueError(f"buyers_view.readers is at least 1, got {readers}")
    deterministic = document["r12_update"]["deterministic"]
    if not isinstance(deterministic, bool):
        raise ValueError(f"r12_update.deterministic is true or false, got {deterministic!r}")
    states = read_states(document)
    drills = tuple(read_drills(section, states) for section in drill_sections(document))
    return TickSettings(
        raw=document,
        state_folder=str(document["state_folder"]),
        states=states,
        drills=drills,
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
        injection_states=read_injection_states(document, drills),
        full=read_full_customer(document),
        buyers_view_readers=readers,
        r12_deterministic=deterministic,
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
