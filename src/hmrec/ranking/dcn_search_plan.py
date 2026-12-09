"""The walk of phase B of DCNv2 and its decisions (v2-s4-m2; docs/proposal.md §5.12).

configs/v2/ranking_dcnv2_search.yaml. The parts run in groups, each after the decision of the
group before it, made from the records alone (the finished parts' sums, through the book):

    b1        the b1 parts (B1-e1, B1-e3), at the start; then B1's decision: the incumbent B1
              leaves and its epochs
    middle    the b2-a1-a2 parts (B2, A1, A2 on the incumbent B1 leaves); then their decision by
              the rule (v1's rule for several candidates in the order B2, A1, A2)
    a3-unit   A3's unit time (its V1 seed 42); the plan is recomputed on the laptop after it
    a3        the other a3 parts; then A3's decision (against the incumbent; A3 against A2 is
              reported)
    c         the c parts, only if rule D4 gives a value and the combined configuration is not
              one already trained; then C's decision
    blends    the blends of section E, once the last decision is made

A candidate's configuration: B1's is the reference's with its change; B2's, A1's and A2's the
incumbent B1 leaves with the change; A3's is A2's configuration (the incumbent B1 leaves with the
ID) with the attention; C's is the incumbent A3's decision leaves with rule D4's values. A
candidate's value is the mean of its seeds after its last epoch (its configuration's epochs).

A job runs only a part the walk names as runnable (hmrec.ranking.dcn_search_job,
dcn_search_blends).

This module imports neither polars, torch nor lightgbm.
"""

import json
from dataclasses import dataclass, field

from hmrec.config import SelectionRule
from hmrec.ranking.dcn_search_records import INCUMBENT, SearchBook, training_run
from hmrec.ranking.dcn_search_rule import (
    EpochsCandidate,
    Tried,
    Value,
    beats_by_rule,
    check,
    d4_choice,
    epochs_choice,
    weeks_better,
)
from hmrec.ranking.dcn_search_settings import DcnConfig, DcnSearchSettings, SearchPart

A3_UNIT = "a3-unit"
GROUPS = ("b1", "middle", "a3-unit", "a3", "c", "blends")
MIDDLE_STAGES = ("B2", "A1", "A2")
PARAMETER_OF_STAGE = {"B1": "epochs", "B2": "learning_rate", "A1": "cross_layers",
                      "A2": "item_id", "A3": "attention"}  # fmt: skip


@dataclass(frozen=True)
class Incumbent:
    """The incumbent at some point of the walk: its name, its seeds' runs, its configuration."""

    name: str
    runs: tuple[str, ...]
    config: DcnConfig


@dataclass
class Decisions:
    """What the finished parts decide (each None until its parts are finished).

    Attributes:
        after_b1: The incumbent B1 leaves.
        after_middle: The incumbent the decision of B2, A1 and A2 leaves.
        after_a3: The incumbent A3's decision leaves.
        c_config: C's configuration (None: C is not run, or not decided yet).
        c_detail: Why C runs or does not.
        final: The selected configuration (after C, or after A3 without C).
        rows: The decisions table's rows (dcn_search_decisions).
        tried: Every comparison rule D4 looks back at.
    """

    after_b1: Incumbent | None = None
    after_middle: Incumbent | None = None
    after_a3: Incumbent | None = None
    c_config: DcnConfig | None = None
    c_detail: str = ""
    final: Incumbent | None = None
    rows: list[dict[str, str]] = field(default_factory=list)
    tried: list[Tried] = field(default_factory=list)


@dataclass(frozen=True)
class SearchStatus:
    """Where phase B stands: the finished parts, the runnable ones, the group, the decisions."""

    finished: tuple[str, ...]
    runnable: tuple[str, ...]
    group: str
    decisions: Decisions

    @property
    def is_finished(self) -> bool:
        """True once the blends part is finished."""
        return self.group == "finished"


def group_of(settings: DcnSearchSettings, part: SearchPart) -> str:
    """The group of a part (see the module docstring)."""
    if not part.candidates:
        return "blends"
    stages = {settings.candidates[name].stage for name in part.candidates}
    if stages == {"B1"}:
        return "b1"
    if stages <= set(MIDDLE_STAGES):
        return "middle"
    if stages == {"A3"}:
        return "a3-unit" if part.name == A3_UNIT else "a3"
    return "c"


def parts_of_group(settings: DcnSearchSettings, group: str) -> list[str]:
    """The parts of a group, in the config's order."""
    return [name for name, part in settings.parts.items() if group_of(settings, part) == group]


def targets_of(settings: DcnSearchSettings) -> tuple[str, ...]:
    """V1-V4, in phase A's order."""
    return tuple(settings.phase_a.targets)


def candidate_runs(settings: DcnSearchSettings, candidate: str) -> tuple[str, ...]:
    """The runs of a candidate's seeds."""
    return tuple(training_run(candidate, seed) for seed in settings.seeds)


def first_incumbent(settings: DcnSearchSettings) -> Incumbent:
    """Phase A's reference, read from its records."""
    return Incumbent(INCUMBENT, settings.incumbent_runs, settings.base_config())


def mean_of(book: SearchBook, settings: DcnSearchSettings, holder: Incumbent) -> Value:
    """A candidate's (or the incumbent's) mean after its last epoch."""
    return book.mean_value(holder.name, holder.runs, targets_of(settings), holder.config.epochs)


def decision_row(
    stage: str, item: tuple[Value, Value], flags: tuple[bool, bool], config: DcnConfig, detail: str
) -> dict[str, str]:
    """One row of the decisions table: a candidate against what it was compared with."""
    value, reference = item
    passes, adopted = flags
    difference = value.pooled - reference.pooled
    return {
        "stage": stage, "candidate": value.name, "compared_with": reference.name,
        "mean": repr(value.pooled), "reference_mean": repr(reference.pooled),
        "difference": repr(difference), "relative_difference": repr(difference / reference.pooled),
        "weeks_above": str(weeks_better(value, reference)), "passes": str(passes),
        "adopted": str(adopted), "config": json.dumps(config.as_dict(), sort_keys=True),
        "detail": detail,
    }  # fmt: skip


def holder_of(settings: DcnSearchSettings, candidate: str, config: DcnConfig) -> Incumbent:
    """A candidate as a possible incumbent."""
    return Incumbent(candidate, candidate_runs(settings, candidate), config)


def decide_b1(settings: DcnSearchSettings, book: SearchBook, decisions: Decisions) -> None:
    """B1's decision (its own rule) and its rows."""
    incumbent = first_incumbent(settings)
    reference = mean_of(book, settings, incumbent)
    items = []
    for candidate in settings.of_stage("B1"):
        holder = holder_of(settings, candidate.name, candidate_config(settings, decisions,
                                                                      candidate.name))  # fmt: skip
        items.append((holder, EpochsCandidate(mean_of(book, settings, holder),
                                              holder.config.epochs)))  # fmt: skip
    chosen = epochs_choice(reference, [item for _, item in items],
                           settings.rule.fewer_epochs_within)  # fmt: skip
    decisions.after_b1 = incumbent
    for holder, item in items:
        adopted = chosen is not None and chosen.value.name == holder.name
        if adopted:
            decisions.after_b1 = holder
        passes = item.value.pooled >= reference.pooled
        detail = "B1's rule: adopted if not below the incumbent's mean; fewer epochs within 1%"
        decisions.rows.append(decision_row("B1", (item.value, reference), (passes, adopted),
                                           holder.config, detail))  # fmt: skip
        decisions.tried.append(Tried("epochs", holder.name, item.value, reference, adopted))


def decide_by_rule(
    settings: DcnSearchSettings, book: SearchBook, decisions: Decisions,
    stage: tuple[str, tuple[str, ...], Incumbent], rule: SelectionRule,
) -> Incumbent:  # fmt: skip
    """The rule's decision of some candidates against an incumbent; return the new incumbent."""
    label, names, incumbent = stage
    reference = mean_of(book, settings, incumbent)
    holders = [holder_of(settings, name, candidate_config(settings, decisions, name))
               for name in names]  # fmt: skip
    values = [mean_of(book, settings, holder) for holder in holders]
    winner, checks = beats_by_rule(reference, values, rule, settings.rule.about_equal)
    after = incumbent
    for holder, value, result in zip(holders, values, checks, strict=True):
        adopted = winner.name == holder.name
        if adopted:
            after = holder
        stage_name = settings.candidates[holder.name].stage
        decisions.rows.append(decision_row(stage_name, (value, reference), (result.beats, adopted),
                                           holder.config, f"the selection rule on the means "
                                           f"({label})"))  # fmt: skip
        decisions.tried.append(Tried(PARAMETER_OF_STAGE.get(stage_name, stage_name),
                                     holder.name, value, reference, adopted))  # fmt: skip
    return after


def a3_against_a2(
    settings: DcnSearchSettings, book: SearchBook, decisions: Decisions, rule: SelectionRule
) -> None:
    """The reported row of A3 against A2 (what the attention adds to the ID; selects nothing)."""
    a2 = settings.of_stage("A2")[0].name
    a3 = settings.of_stage("A3")[0].name
    first = holder_of(settings, a3, candidate_config(settings, decisions, a3))
    second = holder_of(settings, a2, candidate_config(settings, decisions, a2))
    value, reference = mean_of(book, settings, first), mean_of(book, settings, second)
    passes = check(value, reference, rule).beats
    decisions.rows.append(decision_row("A3 vs A2", (value, reference), (passes, False),
                                       first.config, "reported only: what the attention adds "
                                       "on top of the ID; it selects nothing"))  # fmt: skip


def d4_change(settings: DcnSearchSettings, item: Tried) -> dict[str, object]:
    """The change rule D4 takes from a candidate: its parameter's value.

    The attention's value carries the ID with it, since A3 is A2 plus the attention.
    """
    change = settings.candidates[item.candidate].change or {}
    if item.parameter == "attention":
        return {"item_id": True, "attention": True}
    return {item.parameter: change[item.parameter]}


def combined_config(settings: DcnSearchSettings, decisions: Decisions) -> None:
    """Rule D4: C's configuration, or why C is not run (sets c_config and c_detail)."""
    if decisions.after_a3 is None:
        raise ValueError("rule D4 looks back once A3's decision is made")
    chosen = d4_choice(decisions.tried, settings.rule.min_folds_better)
    if not chosen:
        decisions.c_detail = "no parameter has a value for rule D4: C is not run"
        return
    config = decisions.after_a3.config
    for item in chosen.values():
        config = config.with_change(d4_change(settings, item))
    values = {name: item.candidate for name, item in chosen.items()}
    trained = [name for name in settings.candidates
               if settings.candidates[name].change is not None
               and settings.candidates[name].stage != "C"
               and candidate_config(settings, decisions, name) == config]  # fmt: skip
    if config == decisions.after_a3.config or trained:
        decisions.c_detail = (f"rule D4's values {values} give the configuration of "
                              f"{trained or [decisions.after_a3.name]}, already trained: C is not "
                              "run")  # fmt: skip
        return
    decisions.c_config = config
    decisions.c_detail = f"rule D4's values: {values}"


def candidate_config(settings: DcnSearchSettings, decisions: Decisions, name: str) -> DcnConfig:
    """A candidate's configuration (see the module docstring).

    Raises:
        ValueError: If the decision it builds on is not made yet.
    """
    candidate = settings.candidates[name]
    if candidate.stage == "B1":
        return settings.base_config().with_change(candidate.change or {})
    if candidate.stage == "C":
        if decisions.c_config is None:
            raise ValueError(f"{name}: C runs only once rule D4 gives it a configuration")
        return decisions.c_config
    if decisions.after_b1 is None:
        raise ValueError(f"{name}: its configuration needs B1's decision")
    return decisions.after_b1.config.with_change(candidate.change or {})


def decide(settings: DcnSearchSettings, book: SearchBook, rule: SelectionRule) -> Decisions:
    """Every decision the finished parts allow, in the walk's order."""
    decisions = Decisions()
    done = book.search_parts
    if not set(parts_of_group(settings, "b1")) <= done:
        return decisions
    decide_b1(settings, book, decisions)
    if not set(parts_of_group(settings, "middle")) <= done:
        return decisions
    if decisions.after_b1 is None:
        raise ValueError("the decision of B2, A1 and A2 needs B1's")
    names = tuple(item.name for stage in MIDDLE_STAGES for item in settings.of_stage(stage))
    stage = ("middle", names, decisions.after_b1)
    decisions.after_middle = decide_by_rule(settings, book, decisions, stage, rule)
    a3_parts = parts_of_group(settings, "a3-unit") + parts_of_group(settings, "a3")
    if not set(a3_parts) <= done:
        return decisions
    a3 = tuple(item.name for item in settings.of_stage("A3"))
    decisions.after_a3 = decide_by_rule(settings, book, decisions,
                                        ("A3", a3, decisions.after_middle), rule)  # fmt: skip
    a3_against_a2(settings, book, decisions, rule)
    combined_config(settings, decisions)
    if decisions.c_config is None:
        decisions.final = decisions.after_a3
        return decisions
    if not set(parts_of_group(settings, "c")) <= done:
        return decisions
    c = tuple(item.name for item in settings.of_stage("C"))
    decisions.final = decide_by_rule(settings, book, decisions, ("C", c, decisions.after_a3), rule)
    return decisions


def resolve(settings: DcnSearchSettings, book: SearchBook, rule: SelectionRule) -> SearchStatus:
    """The walk of the module docstring.

    Raises:
        ValueError: If a finished part is not a part of the config.
    """
    done = book.search_parts
    unknown = done - set(settings.parts)
    if unknown:
        raise ValueError(f"finished parts outside configs/v2/ranking_dcnv2_search.yaml: "
                         f"{sorted(unknown)}")  # fmt: skip
    decisions = decide(settings, book, rule)
    ordered = tuple(name for name in settings.parts if name in done)
    for group in GROUPS:
        if group == "c" and decisions.after_a3 is not None and decisions.c_config is None:
            continue
        waiting = tuple(name for name in parts_of_group(settings, group) if name not in done)
        if waiting:
            return SearchStatus(ordered, waiting, group, decisions)
    return SearchStatus(ordered, (), "finished", decisions)


def require_runnable(
    settings: DcnSearchSettings, book: SearchBook, rule: SelectionRule, part: str
) -> SearchStatus:
    """Stop a job whose part is not runnable now; return the walk's status.

    Raises:
        ValueError: If the walk does not name the part as runnable.
    """
    status = resolve(settings, book, rule)
    if part not in status.runnable:
        runnable, finished = list(status.runnable), list(status.finished)
        raise ValueError(f"{part} is not runnable now (group {status.group}; runnable: "
                         f"{runnable}; finished: {finished})")  # fmt: skip
    return status
