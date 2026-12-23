"""The drills' configs, typed (v2-s6-m4, v2-s6-m5; docs/mlops_v2.md §15).

Each milestone with drills has a config of its own (CONFIGS): m4's is configs/v2/drills.yaml, m5's
configs/v2/drills_m5.yaml. A drill's number stands in one of them only. The states of a drill, their
mode and the note of their alert lines are configs/v2/tick.yaml's (drills, more_drills); a config
here says what each drill copies, writes, runs and must show. The rule a copy is made by leaves out
what its named rule leaves out AND every key the drill writes itself, so nothing a drill writes can
already be there.

m5's config also has the entry "smoke": m5's own smoke is no drill, but it is judged like one, from
its records and against a control, by rows that were committed before it ran.

This module imports only the standard library, yaml, hmrec.paths and hmrec.drills.copies.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from hmrec.drills.copies import CopyRule
from hmrec.paths import ProjectPaths

STATES = "states"
# Milestone -> its config below configs/v2/, and what the name of every state its drills may write
# begins with (the same as configs/v2/tick.yaml's; a test compares them). The newest comes last.
CONFIGS = {"v2-s6-m4": "drills.yaml", "v2-s6-m5": "drills_m5.yaml"}
PREFIXES = {"v2-s6-m4": "s6m4-drill-", "v2-s6-m5": "s6m5-drill-"}
# What a later config takes from m4's as it stands (its key shared_from), and does not repeat.
SHARED = ("copy_rules", "scan", "watch", "policies")
# The sources of m4's copies that are neither its control's states nor its bootstrap.
OTHER_SOURCES = {"v2-s6-m4": ("s6m2-pipeline", "s6m4-drill-8-boot")}
SHA256 = re.compile(r"^[0-9a-f]{64}$")
DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")
MAX_TRIES = 3


@dataclass(frozen=True)
class StateCopy:
    """One state of a drill that is a copy.

    Attributes:
        suffix: What follows the drill's name ("" for its pipeline state, "-boot", "-20200923-a1").
        source: The source state's name, without "states/".
        rule_name: The rule's name in copy_rules.
        rule: The rule the copy is made by: the named rule, and every key below left out too.
        written: The keys the drill's tooling writes into it, once.
        object_key: A key that is copied from an object of another state ("" for none).
        corrected: Try number -> (the rule's name, the rule), for a try whose copy is made by a
            corrected rule. The rule of the tries before it stays as it was.
    """

    suffix: str
    source: str
    rule_name: str
    rule: CopyRule
    written: tuple[str, ...]
    object_key: str
    corrected: Mapping[int, tuple[str, CopyRule]]

    def on_try(self, number: int) -> "StateCopy":
        """The copy as the drill's n-th try makes it."""
        rule_name, rule = self.corrected.get(number, (self.rule_name, self.rule))
        return replace(self, rule_name=rule_name, rule=rule)


@dataclass(frozen=True)
class DrillRun:
    """One paid step of a drill: a pipeline run or a job of its own."""

    name: str
    what: str
    kind: str


@dataclass(frozen=True)
class Control:
    """The undisturbed run a drill is compared with. m4's: m3's smoke, of the same images.

    Attributes:
        pipeline: Its pipeline state's name.
        t4_work: The work state of its T4 attempt.
        k_work: The work state of its K attempt.
        release: Its K release.
        previous: Its T4 release.
        milestone: The milestone it ran in.
        records: The folder of its committed records, below results/.
        after_t4: The listing of its pipeline state right after its T4 tick, below results/.
    """

    pipeline: str
    t4_work: str
    k_work: str
    release: str
    previous: str
    milestone: str = "v2-s6-m3"
    records: str = "v2_s6_m3/state_records"
    after_t4: str = "v2_s6_m3/state_copy_s6m3-smoke2.csv"


@dataclass(frozen=True)
class Drill:
    """One drill (docs/mlops_v2.md §15), or m5's smoke.

    Attributes:
        key: Its number: "1" ... "10"; "2b" for drill 2's second form, "cost" for the check of
            tick_cost, "smoke" for m5's smoke.
        prefix: What its states' names begin with (its milestone's).
        name_of: The drill whose state names it takes ("2" for "2b", "3" for "cost").
        own_state: The one state of an entry that is no drill (m5's smoke), else "".
        against: The control of an entry that has another than its config's, else None.
        title: What it shows.
        differs: The one thing that differs from an undisturbed run.
        control: The undisturbed run it is compared with.
        copies: Its copied states.
        runs: Its paid steps, in order.
        rows: Acceptance row -> its rule, in order. Committed before the drill runs.
        raw: The drill's entry of the config, for what only one drill has.
    """

    key: str
    prefix: str
    name_of: str
    own_state: str
    against: Control | None
    title: str
    differs: str
    control: str
    copies: tuple[StateCopy, ...]
    runs: tuple[DrillRun, ...]
    rows: Mapping[str, str]
    raw: Mapping[str, Any]

    def state(self, number: int) -> str:
        """The name of the drill's pipeline state on its n-th try: "s6m4-drill-3-r2"."""
        if self.own_state:
            if number != 1:
                raise ValueError(f"{self.own_state} is one state; it has no try {number}")
            return self.own_state
        if not 1 <= number <= MAX_TRIES:
            raise ValueError(f"a drill has {MAX_TRIES} names, not a try {number}")
        name = f"{self.prefix}{self.name_of}"
        return name if number == 1 else f"{name}-r{number}"

    def on_try(self, number: int) -> "Drill":
        """The drill with the copies of its n-th try."""
        return replace(self, copies=tuple(copy.on_try(number) for copy in self.copies))

    def copy_of(self, suffix: str) -> StateCopy:
        """The copy with this suffix.

        Raises:
            ValueError: If the drill has none.
        """
        for copy in self.copies:
            if copy.suffix == suffix:
                return copy
        raise ValueError(f"drill {self.key} has no copied state with the suffix {suffix!r}")


@dataclass(frozen=True)
class Images:
    """The images the drills run from: the commit they were built from and their digests.

    m4's are m3's final images, m5's are its own.
    """

    commit: str
    pipeline: str
    gpu: str
    serving: str


@dataclass(frozen=True)
class ScanCheckpoint:
    """One kept R12 checkpoint of the scan (drill 9b).

    Attributes:
        predicts: The week it predicts.
        after: The last week it was updated on, or "the base".
        file: R12's checkpoint file in the bucket.
        sha256: Its sha256.
        vectors: Source ("r12", "r6") -> the folder of the vectors this week's checkpoint made.
    """

    predicts: str
    after: str
    file: str
    sha256: str
    vectors: Mapping[str, str]


@dataclass(frozen=True)
class ScanSettings:
    """The checkpoint scan of drill 9b.

    Attributes:
        state: The state its table is written to.
        anchor: K's anchor: the probe articles are chosen as the K tick chooses them.
        before: Source -> the T4 release's vectors.
        control: Source -> the vectors of the smoke's own update of T4.
        source: The source whose signals choose the drill's checkpoint.
        deviations: How many standard deviations beyond its limit a signal must lie.
        checkpoints: The kept checkpoints, the least stale first.
    """

    state: str
    anchor: date
    before: Mapping[str, str]
    control: Mapping[str, str]
    source: str
    deviations: float
    checkpoints: tuple[ScanCheckpoint, ...]


@dataclass(frozen=True)
class WatchSettings:
    """The two series of questions of drill 5.

    Attributes:
        customers: How many customers the main series asks for, in turn.
        seed: The seed they are chosen with.
        poll_seconds: The service's poll period.
        planned_load_seconds: One load of a serving form, as it was measured.
        follow_seconds: The limit from a move to the first answer of the new release.
        after_switch_seconds: How long the main series goes on after the second switch.
        longest_minutes: The longest main series.
        opening_minutes: The longest series on the service that started without a pointer.
    """

    customers: int
    seed: int
    poll_seconds: float
    planned_load_seconds: float
    follow_seconds: float
    after_switch_seconds: float
    longest_minutes: float
    opening_minutes: float


@dataclass(frozen=True)
class DrillsSettings:
    """One milestone's drills (configs/v2/drills.yaml, configs/v2/drills_m5.yaml).

    Attributes:
        milestone: The milestone of every drill job.
        records: The folder of the milestone's records in the repository.
        built: The images the drills run from; None while they are not built (see images).
        control: The undisturbed run.
        drills: Every drill by its number.
        scan: The checkpoint scan.
        watch: Drill 5's two series.
        policies: Alert kind (and "failed_run") -> the display name of its policy.
    """

    milestone: str
    records: str
    built: Images | None
    control: Control
    drills: Mapping[str, Drill]
    scan: ScanSettings
    watch: WatchSettings
    policies: Mapping[str, str]

    @property
    def images(self) -> Images:
        """The images the drills run from.

        Raises:
            ValueError: If the config does not name them yet: they are built after the review of the
                milestone's plan, and named in a commit of their own before the first job.
        """
        if self.built is None:
            raise ValueError(f"the images of {self.milestone} are not built; its config names none")
        return self.built

    def for_drill(self, key: str) -> "DrillsSettings":
        """The settings as this drill sees them: with its own control, if its entry names one."""
        own = self.drill(key).against
        return self if own is None else replace(self, control=own)

    def drill(self, key: str) -> Drill:
        """The drill of that number.

        Raises:
            ValueError: If there is none.
        """
        if key not in self.drills:
            raise ValueError(f"no drill {key!r}; the drills are {list(self.drills)}")
        return self.drills[key]


def copy_rule(entry: Mapping[str, Any]) -> CopyRule:
    """One rule of copy_rules.

    Raises:
        ValueError: If it names both keep and leave_out, neither, or anything else.
    """
    if set(entry) not in ({"keep"}, {"leave_out"}):
        raise ValueError(f"a copy rule names keep or leave_out, not {sorted(entry)}")
    keep = tuple(str(glob) for glob in entry.get("keep", ()))
    return CopyRule(keep, tuple(str(glob) for glob in entry.get("leave_out", ())))


def state_copy(entry: Mapping[str, Any], rules: Mapping[str, CopyRule]) -> StateCopy:
    """One copied state, with its written keys and its object left out of the copy.

    Raises:
        ValueError: If a key repeats or leaves the state, a rule is unknown, or a corrected rule
            is for the first try or for one a drill does not have.
    """
    written = tuple(str(key) for key in entry.get("written", ()))
    object_key = str(entry.get("object", ""))
    own = [key for key in (*written, object_key) if key]
    for key in own:
        if key.startswith("/") or ".." in Path(key).parts or "*" in key:
            raise ValueError(f"a written key is a plain key inside its state: {key!r}")
    if len(set(own)) != len(own):
        raise ValueError(f"a key is written twice: {own}")
    named = {1: str(entry["rule"])}
    later = {int(number): str(name) for number, name in entry.get("rule_on_try", {}).items()}
    if not all(1 < number <= MAX_TRIES for number in later):
        raise ValueError(f"a corrected rule is for try 2 to {MAX_TRIES}, not {sorted(later)}")
    named.update(later)
    unknown = sorted(set(named.values()) - set(rules))
    if unknown:
        raise ValueError(f"no copy rule {unknown}")
    made_by = {number: (name, rules[name].with_left_out(own)) for number, name in named.items()}
    name, rule = made_by.pop(1)
    return StateCopy(str(entry["suffix"]), str(entry["source"]), name, rule, written, object_key,
                     made_by)  # fmt: skip


def read_control(entry: Mapping[str, Any]) -> Control:
    """A control: its states and releases, and where its records are."""
    return Control(**{name: str(value) for name, value in entry.items()})


def read_drill(
    key: str, entry: Mapping[str, Any], rules: Mapping[str, CopyRule], prefix: str
) -> Drill:
    """One entry of the config's drills (prefix: what the milestone's drill states begin with).

    Raises:
        ValueError: If a run's kind is neither "pipeline" nor "job", or it has no rows.
    """
    copies = tuple(state_copy(copy, rules) for copy in entry["copies"])
    runs = tuple(DrillRun(str(run["name"]), str(run["what"]), str(run["kind"]))
                 for run in entry["runs"])  # fmt: skip
    if any(run.kind not in ("pipeline", "job") for run in runs) or not entry["rows"]:
        raise ValueError(f"drill {key}: a run is a pipeline run or a job, and a drill has rows")
    rows = {str(name): str(rule) for name, rule in entry["rows"].items()}
    against = read_control(entry["against"]) if "against" in entry else None
    return Drill(key, prefix, str(entry.get("name_of", key)), str(entry.get("state", "")), against,
                 str(entry["title"]), str(entry["differs"]), str(entry["control"]), copies, runs,
                 rows, entry)  # fmt: skip


def read_scan(entry: Mapping[str, Any]) -> ScanSettings:
    """The scan's section.

    Raises:
        ValueError: If a checkpoint's sha256 is malformed or its vectors are not of every source.
    """
    before = {str(source): str(key) for source, key in entry["before"].items()}
    checkpoints = []
    for one in entry["checkpoints"]:
        vectors = {source: str(one[source]) for source in before}
        if not SHA256.match(str(one["sha256"])):
            raise ValueError(f"the checkpoint that predicts {one['predicts']} has no sha256")
        checkpoints.append(ScanCheckpoint(str(one["predicts"]), str(one["after"]), str(one["file"]),
                                          str(one["sha256"]), vectors))  # fmt: skip
    rule = entry["rule"]
    anchor = entry["anchor"]
    return ScanSettings(
        state=str(entry["state"]),
        anchor=anchor if isinstance(anchor, date) else date.fromisoformat(str(anchor)),
        before=before,
        control={source: str(entry["control"][source]) for source in before},
        source=str(rule["source"]),
        deviations=float(rule["beyond_limit_deviations"]),
        checkpoints=tuple(checkpoints),
    )


def check_settings(settings: DrillsSettings) -> None:
    """What the config must hold beyond its form.

    Raises:
        ValueError: If a digest or the commit is malformed, or a drill copies a state that is
            neither one of the control's nor one of OTHER_SOURCES.
    """
    images = settings.built
    if images is not None:
        digests = (images.pipeline, images.gpu, images.serving)
        if not all(DIGEST.match(digest) for digest in digests) or len(images.commit) != 40:
            raise ValueError("the images are named by their digests and their full commit")
    control = settings.control
    allowed = {control.pipeline, control.t4_work, control.k_work, f"{control.pipeline}-boot",
               *OTHER_SOURCES.get(settings.milestone, ())}  # fmt: skip
    for drill in settings.drills.values():
        for copy in drill.copies:
            if copy.source not in allowed:
                raise ValueError(f"drill {drill.key} copies {copy.source}, not one of {allowed}")


def parse_drills(document: Mapping[str, Any]) -> DrillsSettings:
    """The settings of a loaded config of drills (with its shared parts, see load_drills).

    Raises:
        ValueError: If a part is malformed (see the functions above).
    """
    milestone, images = str(document["milestone"]), document["images"]
    if milestone not in PREFIXES:
        raise ValueError(f"no drills of {milestone}; the milestones with drills: {list(PREFIXES)}")
    rules = {str(name): copy_rule(entry) for name, entry in document["copy_rules"].items()}
    drills = {str(key): read_drill(str(key), entry, rules, PREFIXES[milestone])
              for key, entry in document["drills"].items()}  # fmt: skip
    named = None if images is None else {name: str(value) for name, value in images.items()}
    settings = DrillsSettings(
        milestone=milestone,
        records=str(document["records"]),
        built=None if named is None else Images(**named),
        control=read_control(document["control"]),
        drills=drills,
        scan=read_scan(document["scan"]),
        watch=WatchSettings(**document["watch"]),
        policies={str(kind): str(name) for kind, name in document["policies"].items()},
    )
    check_settings(settings)
    return settings


def drills_config_file(paths: ProjectPaths, milestone: str = "v2-s6-m4") -> Path:
    """The drills' config of a milestone (m4's: configs/v2/drills.yaml).

    Its name is here and not a property of hmrec.paths, because hmrec.paths is code of the tick,
    and neither m4 nor m5 changes it.
    """
    return paths.v2_configs_dir / CONFIGS[milestone]


def load_document(config_file: Path) -> dict[str, Any]:
    """A config of drills as it is parsed: with the parts it takes from another one.

    m5's names m4's file (shared_from), and SHARED is read from there: one copy of each rule.

    Raises:
        ValueError: If a config has a part of its own that it also takes from the other.
    """
    document = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    if "shared_from" not in document:
        return document
    twice = [name for name in SHARED if name in document]
    if twice:
        raise ValueError(f"{config_file.name} takes {twice} from {document['shared_from']}")
    other = yaml.safe_load((config_file.parent / document["shared_from"]).read_text("utf-8"))
    return {**{name: other[name] for name in SHARED}, **document}


def load_drills(config_file: Path) -> DrillsSettings:
    """Read one config of drills (see parse_drills)."""
    return parse_drills(load_document(config_file))


def every_config(paths: ProjectPaths) -> list[DrillsSettings]:
    """The drills of every milestone, the newest first."""
    return [load_drills(drills_config_file(paths, milestone)) for milestone in reversed(CONFIGS)]


def config_of_drill(paths: ProjectPaths, key: str) -> DrillsSettings:
    """The config that has this drill, as the drill sees it (its own control).

    Raises:
        ValueError: If no milestone has the drill.
    """
    configs = every_config(paths)
    for settings in configs:
        if key in settings.drills:
            return settings.for_drill(key)
    known = [name for settings in configs for name in settings.drills]
    raise ValueError(f"no drill {key!r}; the drills are {known}")


def config_of_state(paths: ProjectPaths, state: str) -> DrillsSettings:
    """The config of the milestone whose records a state belongs to, by its name.

    A drill's state has its milestone's prefix. Any other state (m5's smoke, a state that is only
    listed) belongs to the newest milestone.
    """
    configs, name = every_config(paths), state.removeprefix(f"{STATES}/")
    for settings in configs:
        if name.startswith(PREFIXES[settings.milestone]):
            return settings
    return configs[0]


def is_drill_state(key: str) -> bool:
    """True for "states/s6m<n>-drill-..." with a plain state name: what drill tooling may write."""
    prefixes = "|".join(re.escape(prefix) for prefix in PREFIXES.values())
    return re.match(rf"^{STATES}/(?:{prefixes})[a-z0-9-]{{1,30}}$", key) is not None


def expected_written(copies: Sequence[StateCopy]) -> dict[str, tuple[str, ...]]:
    """Suffix -> the keys the tooling writes into that copied state."""
    return {copy.suffix: copy.written for copy in copies if copy.written}
