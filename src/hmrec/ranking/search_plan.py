"""The walk of v2-s4-m1's search: the runs, the incumbents and the runnable parts.

docs/proposal.md §5.11; configs/v2/ranking_search.yaml. resolve() walks the stages in order with
the results in m1's state (hmrec.ranking.search_records.Book) and stops at the first stage that
waits for a run: it names the parts that can run now. A job runs only a part named here at that
moment.

    S0     the reference with three LightGBM seeds (one part per target: S0-V1 ... S0-V4); the
           relative seed spread; seed 42 is the first incumbent
    S1     the learning rate; the edge step if the winner is the grid's lowest or highest rate
    S2     the feature groups
    S2b    the reader: within-query z-scores added (added at the review, before any result)
    S3     the capacity cross; the edge step of the winning arm of the cross
    S4     the negatives
    S5     the combined run (rule D4), if any parameter has a value
    final  the final job: the reference's and the final incumbent's scores, importance, tables

A run's value is its curve at k* (hmrec.ranking.search_rule.choose_trees). A run the rule would
make the incumbent whose k* is its last reading point is read from its extension ("<run>-x",
rule B) instead; if k* is still the last point, the walk stops and asks.

This module imports neither polars, torch nor lightgbm.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from hmrec.config import SelectionRule
from hmrec.preranking.search_rule import Check, Value
from hmrec.ranking.search_records import Book
from hmrec.ranking.search_rule import (
    TreesChoice,
    choose_trees,
    compare,
    relative_spread,
    stage_choice,
    weeks_above,
)
from hmrec.ranking.search_settings import (
    GROUP_ORDER,
    STAGES,
    Candidate,
    RunConfig,
    SearchSettings,
    StageSettings,
)

S0, S5, FINAL = "S0", "S5", "final"
EXTENSION = "-x"
LEARNING_RATE, READER, LEAVES, MIN_DATA, NEGATIVES = (
    "learning_rate", "reader", "num_leaves", "min_data_in_leaf", "negatives",
)  # fmt: skip
# The parameters of rule D4, in the order the combined run lists them.
PARAMETERS = (LEARNING_RATE, *(f"group {group}" for group in GROUP_ORDER[1:]), READER, LEAVES,
              MIN_DATA, NEGATIVES)  # fmt: skip
DECISION_COLUMNS = (
    "stage", "candidate", "reference", "candidate_pooled", "reference_pooled", "difference",
    "relative_difference", "margin", "weeks_better", "passed", "outcome", "why",
    "cost_per_week_usd",
)  # fmt: skip


@dataclass(frozen=True)
class RunSpec:
    """One run: its name, its stage, its configuration, and the run it extends (rule B)."""

    name: str
    stage: str
    config: RunConfig
    extends: str | None = None


@dataclass(frozen=True)
class JobPart:
    """One job: its part, its runs (three seeds in S0, else one) and its targets."""

    name: str
    runs: tuple[RunSpec, ...]
    targets: tuple[str, ...]


@dataclass(frozen=True)
class Reading:
    """A run's value at its k*.

    Attributes:
        spec: The run read: the extension if the run was extended.
        first: The run as first trained.
        trees: k* and the value there.
    """

    spec: RunSpec
    first: RunSpec
    trees: TreesChoice

    @property
    def value(self) -> Value:
        """The run's value at k*."""
        return self.trees.value

    @property
    def label(self) -> str:
        """The run and its k*, e.g. "S1-lr0p1@300"."""
        return f"{self.spec.name}@{self.trees.trees}"


@dataclass(frozen=True)
class Tried:
    """A candidate of rule D4: its parameter, its reading and the incumbent it was compared with.

    Attributes:
        parameter: One of PARAMETERS, or "" for a run that is a value of no single parameter.
        changes: What the value changes in a configuration.
        reading: The candidate's reading.
        reference: The incumbent it was compared with.
    """

    parameter: str
    changes: Mapping[str, Any]
    reading: Reading
    reference: Reading


@dataclass
class StageReport:
    """What a stage decided (or what it waits for), with its rows of the decision table."""

    stage: str
    outcome: str = "waiting"
    rows: list[dict[str, str]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@dataclass
class SearchStatus:
    """Where the search stands.

    Attributes:
        reports: One per stage reached.
        runnable: The parts that can run now.
        stop: Why the search stops and asks (rule B), or None.
        spread: S0's relative seed spread, once S0 is read.
        reference: S0 seed 42's reading (the extension's if extended).
        final: The final incumbent, once S5 is decided.
        finished: True once the final job's part is finished.
    """

    reports: list[StageReport] = field(default_factory=list)
    runnable: list[JobPart] = field(default_factory=list)
    stop: str | None = None
    spread: float | None = None
    reference: Reading | None = None
    final: Reading | None = None
    finished: bool = False

    def runnable_part(self, name: str) -> JobPart:
        """The runnable part of that name.

        Raises:
            ValueError: If the search stopped or the part is not runnable now.
        """
        if self.stop is not None:
            raise ValueError(f"the search stopped: {self.stop}")
        for part in self.runnable:
            if part.name == name:
                return part
        names = [part.name for part in self.runnable]
        raise ValueError(f"{name} is not runnable now; runnable: {names}")

    def decision_rows(self) -> list[dict[str, str]]:
        """Every stage's rows of the decision table, in order."""
        return [row for report in self.reports for row in report.rows]


class Walk:
    """One walk of the stages over a book (see the module docstring)."""

    def __init__(self, settings: SearchSettings, rule: SelectionRule, book: Book) -> None:
        """Hold the settings, the rule and the results."""
        self.settings = settings
        self.rule = rule
        self.book = book
        self.targets = tuple(settings.targets)
        self.status = SearchStatus()
        self.tried: list[Tried] = []
        self.adopted: set[str] = set()

    # ------------------------------------------------------------------ readings
    def part_of(self, spec: RunSpec) -> JobPart:
        """The part of a run that trains its four targets."""
        return JobPart(spec.name, (spec,), self.targets)

    def reading(self, spec: RunSpec) -> Reading | None:
        """The run's reading, or None if it has not run.

        Raises:
            ValueError: If its reading points are not its configuration's.
        """
        if not self.book.has_run(spec.name, self.targets):
            return None
        curve = self.book.curve(spec.name, self.targets)
        if sorted(curve) != spec.config.points():
            raise ValueError(f"{spec.name}: the recorded points {sorted(curve)} are not its own")
        return Reading(spec, spec, choose_trees(curve, self.settings.measure.trees_tolerance))

    def extended(self, reading: Reading) -> Reading | None:
        """The reading of a run that would become the incumbent (rule B).

        Returns:
            The reading itself if k* is not its last point; else the extension's, or None if
            the extension has not run (it is made runnable) or its k* is still the last point
            (the search stops).
        """
        if not reading.trees.last or reading.spec is not reading.first:
            return reading
        first = reading.first
        spec = RunSpec(first.name + EXTENSION, first.stage,
                       self.settings.extension(first.config), extends=first.name)  # fmt: skip
        found = self.reading(spec)
        if found is None:
            self.status.runnable.append(self.part_of(spec))
            return None
        if found.trees.last:
            self.status.stop = (
                f"{spec.name}: k* is still the last reading point ({found.trees.trees}) after "
                "the extension; m1 stops and asks"
            )
            return None
        return Reading(spec, first, found.trees)

    # ------------------------------------------------------------------ reports
    def row(
        self, stage: str, pair: tuple[Reading, Reading], item: Check, outcome: tuple[str, str]
    ) -> dict[str, str]:
        """One row of the decision table (pair: the candidate, the reference)."""
        candidate, reference = pair
        cost = self.book.cost_per_week(candidate.spec.name, self.targets, candidate.trees.trees)
        relative = item.difference / reference.value.pooled
        return {
            "stage": stage, "candidate": candidate.label, "reference": reference.label,
            "candidate_pooled": repr(candidate.value.pooled),
            "reference_pooled": repr(reference.value.pooled), "difference": repr(item.difference),
            "relative_difference": repr(relative), "margin": repr(item.margin),
            "weeks_better": str(item.weeks_better), "passed": str(item.beats),
            "outcome": outcome[0], "why": outcome[1], "cost_per_week_usd": repr(cost),
        }  # fmt: skip

    def spread(self) -> float:
        """S0's relative seed spread (known once S0 is read)."""
        if self.status.spread is None:
            raise ValueError("S0's seed spread is not known yet")
        return self.status.spread

    # ------------------------------------------------------------------ S0
    def stage_s0(self) -> Reading | None:
        """The reference with three seeds; the spread; the first incumbent."""
        report = StageReport(S0)
        self.status.reports.append(report)
        reference = self.settings.lightgbm.reference
        seeds = tuple(RunSpec(f"{S0}-seed{seed}", S0, replace(reference, seed=seed))
                      for seed in self.settings.seeds)  # fmt: skip
        readings = [self.reading(spec) for spec in seeds]
        found = [reading for reading in readings if reading is not None]
        if len(found) < len(seeds):
            for target in self.targets:
                if f"{S0}-{target}" not in self.book.parts:
                    self.status.runnable.append(JobPart(f"{S0}-{target}", seeds, (target,)))
            return None
        spread = relative_spread([reading.value for reading in found], found[0].value)
        self.status.spread = spread
        for reading in found[1:]:
            item = compare(reading.value, found[0].value, self.rule, 0.0)
            outcome = ("seed", "a seed of the reference: the spread")
            report.rows.append(self.row(S0, (reading, found[0]), item, outcome))
        for reading in found:
            report.notes.append(f"{reading.label}: pooled {reading.value.pooled:.6f}, weeks "
                                f"{[round(week, 6) for week in reading.value.weeks]}")  # fmt: skip
        report.notes.append(f"relative seed spread {spread:.6f}; margin "
                            f"{max(self.rule.min_relative_improvement, spread):.6f}")  # fmt: skip
        first = self.extended(found[0])
        if first is None:
            return None
        self.status.reference = first
        self.adopted.add(first.first.name)
        report.outcome = f"the first incumbent is {first.label}"
        return first

    # ------------------------------------------------------------------ S1-S4
    def stage(self, stage: StageSettings, incumbent: Reading) -> Reading | None:
        """One stage after S0: its candidates, the decision, the edge step."""
        report = StageReport(stage.name)
        self.status.reports.append(report)
        specs = [RunSpec(item.name, stage.name, item.applied(incumbent.spec.config))
                 for item in stage.candidates]  # fmt: skip
        readings = {spec.name: self.reading(spec) for spec in specs}
        missing = [spec for spec in specs if readings[spec.name] is None]
        if missing:
            self.status.runnable.extend(self.part_of(spec) for spec in missing)
            return None
        known = {name: reading for name, reading in readings.items() if reading is not None}
        winner = self.decide(report, incumbent, specs, known)
        if winner is None:
            return None
        for spec, item in zip(specs, stage.candidates, strict=True):
            self.tried.append(Tried(parameter_of(stage.name, item.changes, incumbent),
                                    item.changes, known[spec.name], incumbent))  # fmt: skip
        return self.edge_step(stage, (incumbent, winner), report)

    def decide(
        self, report: StageReport, incumbent: Reading, specs: Sequence[RunSpec],
        readings: dict[str, Reading],
    ) -> Reading | None:  # fmt: skip
        """The stage's winner (rules D1 and D2), extending a would-be incumbent first (rule B)."""
        margins = (self.spread(), self.settings.measure.about_equal)
        while True:
            values = [readings[spec.name].value for spec in specs]
            winner, checks = stage_choice(incumbent.value, values, self.rule, margins)
            chosen = next((readings[spec.name] for spec in specs
                           if readings[spec.name].value.name == winner.name), None)  # fmt: skip
            if chosen is not None and chosen.spec is chosen.first and chosen.trees.last:
                extended = self.extended(chosen)
                if extended is None:
                    return None
                readings[chosen.first.name] = extended
                continue
            break
        for spec, item in zip(specs, checks, strict=True):
            reading = readings[spec.name]
            if chosen is not None and reading is chosen:
                outcome = ("adopted", "passes; the first of the about-equal best")
            elif item.beats:
                outcome = ("not adopted", "passes, but another passing candidate wins")
            else:
                outcome = ("not adopted", why_not(item, self.rule))
            report.rows.append(self.row(report.stage, (reading, incumbent), item, outcome))
        if chosen is None:
            report.outcome = f"no candidate passes: the incumbent {incumbent.label} stays"
            return incumbent
        self.adopted.add(chosen.first.name)
        report.outcome = f"{chosen.label} becomes the incumbent"
        return chosen

    def edge_step(
        self, stage: StageSettings, pair: tuple[Reading, Reading], report: StageReport
    ) -> Reading | None:
        """Rule D3: one step outward if the winner is at an edge of the stage's grid."""
        incumbent, winner = pair
        edge = edge_of(stage, incumbent, winner)
        if edge is None:
            return winner
        spec = RunSpec(edge.name, stage.name, edge.applied(winner.spec.config))
        reading = self.reading(spec)
        if reading is None:
            self.status.runnable.append(self.part_of(spec))
            return None
        item = compare(reading.value, winner.value, self.rule, self.spread())
        self.tried.append(Tried(parameter_of(stage.name, edge.changes, winner), edge.changes,
                                reading, winner))  # fmt: skip
        if item.beats:
            extended = self.extended(reading)
            if extended is None:
                return None
            item = compare(extended.value, winner.value, self.rule, self.spread())
            reading = extended
        if item.beats:
            outcome = ("adopted", "the edge step passes")
        else:
            outcome = ("not adopted", why_not(item, self.rule))
        report.rows.append(self.row(f"{stage.name} edge", (reading, winner), item, outcome))
        if not item.beats:
            report.outcome += f"; the edge step {reading.label} does not pass"
            return winner
        self.adopted.add(reading.first.name)
        report.outcome += f"; the edge step {reading.label} becomes the incumbent"
        return reading

    # ------------------------------------------------------------------ S5
    def combination(self, final: Reading) -> dict[str, Tried]:
        """Rule D4: for each parameter, the best value above its incumbent in >= 3 weeks."""
        picks: dict[str, Tried] = {}
        for parameter in PARAMETERS:
            options = [
                tried for tried in self.tried
                if tried.parameter == parameter and tried.reading.first.name not in self.adopted
                and weeks_above(tried.reading.value, tried.reference.value)
                >= self.rule.min_folds_better
                and not holds(final.spec.config, parameter, tried.changes)
            ]  # fmt: skip
            if options:
                # max() keeps the first of equal values: the first listed wins a tie.
                picks[parameter] = max(options, key=lambda tried: tried.reading.value.pooled)
        return picks

    def stage_s5(self, final: Reading) -> Reading | None:
        """The combined run, if any parameter has a value; compared with the final incumbent."""
        report = StageReport(S5)
        self.status.reports.append(report)
        picks = self.combination(final)
        if not picks:
            report.outcome = "no parameter has a value: S5 is not run"
            return final
        config = final.spec.config
        for parameter, tried in picks.items():
            config = combined(config, parameter, tried)
            report.notes.append(f"{parameter}: {tried.reading.label} ({tried.changes})")
        spec = RunSpec(self.settings.combined, S5, config)
        reading = self.reading(spec)
        if reading is None:
            self.status.runnable.append(self.part_of(spec))
            return None
        item = compare(reading.value, final.value, self.rule, self.spread())
        if item.beats:
            extended = self.extended(reading)
            if extended is None:
                return None
            reading = extended
            item = compare(reading.value, final.value, self.rule, self.spread())
        if item.beats:
            outcome = ("adopted", "the combined run passes")
        else:
            outcome = ("not adopted", why_not(item, self.rule))
        report.rows.append(self.row(S5, (reading, final), item, outcome))
        if not item.beats:
            report.outcome = f"the combined run does not pass: {final.label} stays"
            return final
        report.outcome = f"{reading.label} becomes the final incumbent"
        return reading

    # ------------------------------------------------------------------ the walk
    def walk(self) -> SearchStatus:
        """Every stage in order, then the final job."""
        incumbent = self.stage_s0()
        for name in STAGES:
            if incumbent is None:
                return self.status
            incumbent = self.stage(self.settings.stages[name], incumbent)
        if incumbent is None:
            return self.status
        final = self.stage_s5(incumbent)
        if final is None:
            return self.status
        self.status.final = final
        if FINAL in self.book.parts:
            self.status.finished = True
        else:
            self.status.runnable.append(JobPart(FINAL, (), self.targets))
        return self.status


def resolve(settings: SearchSettings, rule: SelectionRule, book: Book) -> SearchStatus:
    """Where the search stands (see the module docstring)."""
    return Walk(settings, rule, book).walk()


def why_not(item: Check, rule: SelectionRule) -> str:
    """Why a candidate does not pass."""
    reasons = []
    if item.difference < item.margin:
        reasons.append(f"below the margin ({item.difference:+.6f} < {item.margin:.6f})")
    if item.weeks_better < rule.min_folds_better:
        reasons.append(f"better in {item.weeks_better} weeks (< {rule.min_folds_better})")
    return "; ".join(reasons)


def parameter_of(stage: str, changes: Mapping[str, Any], incumbent: Reading) -> str:
    """The parameter of rule D4 a candidate is a value of ("" for none)."""
    if stage == "S1":
        return LEARNING_RATE
    if stage == "S2":
        added = [group for group in changes["groups"] if group not in incumbent.spec.config.groups]
        return f"group {added[0]}" if len(added) == 1 else ""
    if stage == "S2b":
        return READER
    if stage == "S3":
        return LEAVES if LEAVES in changes else MIN_DATA
    if stage == "S4":
        return NEGATIVES
    raise ValueError(f"{stage} has no candidates of rule D4")


def edge_of(stage: StageSettings, incumbent: Reading, winner: Reading) -> Candidate | None:
    """The edge step the stage's winner calls for (rule D3), or None.

    S1: the lowest rate of the grid (the incumbent's and the candidates') calls for the "low"
    step, the highest for the "high" step. S3: the winning arm of the cross names its step; the
    centre (the incumbent kept) calls for none. Other stages have no edge step.
    """
    if stage.name == "S1":
        rates = [incumbent.spec.config.learning_rate,
                 *(float(item.changes[LEARNING_RATE]) for item in stage.candidates)]  # fmt: skip
        rate = winner.first.config.learning_rate
        if rate == min(rates):
            return stage.edges.get("low")
        if rate == max(rates):
            return stage.edges.get("high")
        return None
    if stage.name == "S3":
        return stage.edges.get(winner.first.name)
    return None


def holds(config: RunConfig, parameter: str, changes: Mapping[str, Any]) -> bool:
    """True if the configuration already has the value (it adds nothing to the combined run)."""
    if parameter.startswith("group "):
        return parameter.removeprefix("group ") in config.groups
    if parameter == READER:
        return config.zscore
    if parameter == LEARNING_RATE:
        return config.learning_rate == changes[LEARNING_RATE]
    return all(getattr(config, key) == value for key, value in changes.items())


def combined(config: RunConfig, parameter: str, tried: Tried) -> RunConfig:
    """The configuration with one value of rule D4 added."""
    if parameter.startswith("group "):
        group = parameter.removeprefix("group ")
        groups = tuple(item for item in GROUP_ORDER if item in (*config.groups, group))
        return replace(config, groups=groups)
    if parameter == LEARNING_RATE:
        first = tried.reading.first.config
        return replace(config, learning_rate=first.learning_rate, max_trees=first.max_trees,
                       read_every=first.read_every)  # fmt: skip
    return replace(config, **dict(tried.changes))
