"""The runs of v2-s3-m2, derived from its config and the state's tables (docs/proposal.md §5.9).

configs/v2/prerank_panels.yaml. resolve() walks m2's steps in order with the results that exist
and returns what each step decided and the run that can start now. A job runs only a run that
resolve() names as runnable at that moment (scripts/v2_prerank_panels.py):

    final   the chosen run's models (v2-s3-m1's run A) scored at the chosen trees on every
            candidate of F1-F4, measured at the lock's four depths
    depth   the shallowest depth no deeper depth beats (cost-ordered: one scoring, margin 1%,
            configs/selection_rule.yaml), read from `final`. The two slice gates at that depth
            (a slice's retention >= gate_ratio x the overall retention): a failure stops m2.
            Below the selection's depth (1,500) the configuration is trained again at the
            depth (a run of its own) and its gates are checked again.
    lock    ready once the model the lock names is known and every gate at the depth passes;
            written on the laptop (hmrec.preranking.prerank_lock)
    panels  named only once the lock exists and names the same model, trees and depth

This module imports neither polars, torch nor lightgbm.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace

from hmrec.config import SelectionRule
from hmrec.preranking.panel_settings import PanelSettings, source_run
from hmrec.preranking.search_plan import (
    LIGHTGBM,
    FinalConfig,
    LgbConfig,
    RunResult,
    RunSpec,
    added_config,
    single_read,
)
from hmrec.preranking.search_rule import Check, Value, cost_ordered
from hmrec.preranking.search_settings import SearchSettings

FINAL_STAGE, DEPTH_STAGE, PANELS_STAGE = "final", "depth", "panels"


@dataclass(frozen=True)
class Slices:
    """Pooled over the targets at one (point, depth, K): Recall@K and the two slices.

    Each value is a sum over the targets of a sums column divided by the sum of its count
    (as m0's baselines.csv: hmrec.preranking.tables):

        recall = sum recall_sum / sum queries          union = sum union_recall_sum / sum queries
        new = sum new_hits / sum new_labels            new_union = sum new_union_hits / ...
        no_history = sum nohist_recall_sum / sum nohist_queries   (and its union)
    """

    recall: float
    union: float
    new: float
    new_union: float
    no_history: float
    no_history_union: float

    @property
    def retention(self) -> float:
        """The share of the union's recall the top K keeps."""
        return self.recall / self.union

    @property
    def new_ratio(self) -> float:
        """The new-article slice's retention / the overall retention."""
        return (self.new / self.new_union) / self.retention

    @property
    def no_history_ratio(self) -> float:
        """The no-history slice's retention / the overall retention."""
        return (self.no_history / self.no_history_union) / self.retention

    def failed_gates(self, gate_ratio: float) -> list[str]:
        """The slices whose ratio is below gate_ratio (empty: both gates pass)."""
        ratios = {"new-article": self.new_ratio, "no-history": self.no_history_ratio}
        return [f"{name} {ratio:.4f}" for name, ratio in ratios.items() if ratio < gate_ratio]


def pooled_slices(
    rows: Sequence[Mapping[str, str]], targets: Sequence[str], at: tuple[int, int, int]
) -> Slices:
    """The Slices of a run's sums rows at (point, depth, K), pooled over the targets.

    Raises:
        ValueError: If the rows do not hold exactly one row per target there.
    """
    point, depth, k = at
    wanted = (point, depth, k)
    mine = [row for row in rows if (int(row["point"]), int(row["depth"]), int(row["k"])) == wanted]
    if sorted(row["week"] for row in mine) != sorted(targets):
        raise ValueError(f"the sums do not hold one row per target at {at}")

    def total(column: str) -> float:
        return sum(float(row[column]) for row in mine)

    return Slices(
        total("recall_sum") / total("queries"), total("union_recall_sum") / total("queries"),
        total("new_hits") / total("new_labels"), total("new_union_hits") / total("new_labels"),
        total("nohist_recall_sum") / total("nohist_queries"),
        total("nohist_union_sum") / total("nohist_queries"),
    )  # fmt: skip


@dataclass(frozen=True)
class LockedModel:
    """What the lock names, for the panels: the model's run, its trees and the depth."""

    run: str
    trees: int
    depth: int


@dataclass(frozen=True)
class PanelInputs:
    """What resolve() reads.

    Attributes:
        panel: configs/v2/prerank_panels.yaml.
        search: configs/v2/preranking_search.yaml.
        rule: configs/selection_rule.yaml.
        results: Finished run -> its measures (the state's search_sums tables).
        done: Every finished run's name.
        sums: m2's finished runs -> their sums rows (for the slices).
        gate_ratio: configs/v2/preranking.yaml: measures.gate_ratio.
        lock: What configs/v2/prerank.lock.yaml names; None while it does not exist.
    """

    panel: PanelSettings
    search: SearchSettings
    rule: SelectionRule
    results: Mapping[str, RunResult]
    done: set[str]
    sums: Mapping[str, Sequence[Mapping[str, str]]]
    gate_ratio: float
    lock: LockedModel | None


@dataclass
class PanelStatus:
    """Where m2 stands.

    Attributes:
        source: The chosen run of v2-s3-m1 (its configuration to its own trees).
        choice: The chosen configuration at its trees, read once, at the selection's depth.
        notes: What each step decided, in order.
        runnable: The run that can start now (at most one).
        named: Every run named so far, by name.
        depth_values: (depth, Recall@300 of `final` there), shallowest first.
        depth_checks: The depth rule's checks.
        depth: The depth by the rule (None until `final` ran).
        slices: Run -> its Slices at (trees, the depth, K) (final, and the retraining).
        model: The model the lock names, once every gate passed (None before).
        stopped: Why m2 stops (a gate failed), or "".
    """

    source: RunSpec
    choice: LgbConfig
    notes: list[str] = field(default_factory=list)
    runnable: list[RunSpec] = field(default_factory=list)
    named: dict[str, RunSpec] = field(default_factory=dict)
    depth_values: list[tuple[int, Value]] = field(default_factory=list)
    depth_checks: list[Check] = field(default_factory=list)
    depth: int | None = None
    slices: dict[str, Slices] = field(default_factory=dict)
    model: LockedModel | None = None
    stopped: str = ""

    def name(self, run: RunSpec, done: set[str]) -> bool:
        """Name the run; it becomes runnable if it is not done. True if it is done."""
        self.named[run.name] = run
        if run.name in done:
            return True
        self.runnable.append(run)
        return False

    def runnable_run(self, name: str) -> RunSpec:
        """The run a job may start now.

        Raises:
            ValueError: If the plan does not name it as runnable now.
        """
        for run in self.runnable:
            if run.name == name:
                return run
        raise ValueError(f"{name} is not a run of v2-s3-m2 that can start now")


def start(inputs: PanelInputs) -> PanelStatus:
    """The status with the source and the choice; the source must be finished.

    Raises:
        ValueError: If the source run is not finished in the state.
    """
    added = source_run(inputs.panel, inputs.search)
    source = RunSpec(added.name, "added", added_config(added, inputs.search.measure.depth))
    if source.name not in inputs.done:
        raise ValueError(f"the chosen run {source.name} is not finished in the state")
    assert isinstance(source.config, LgbConfig)
    choice = single_read(replace(source.config, num_trees=inputs.panel.trees))
    return PanelStatus(source, choice)


def gates_at(inputs: PanelInputs, status: PanelStatus, run: str, depth: int) -> bool:
    """Record the run's Slices at (trees, depth, K); False (and stop) if a gate fails."""
    at = (inputs.panel.trees, depth, inputs.search.measure.k)
    slices = pooled_slices(inputs.sums[run], list(inputs.search.targets), at)
    status.slices[run] = slices
    failed = slices.failed_gates(inputs.gate_ratio)
    status.notes.append(f"{run} at depth {depth}: Recall@300 {slices.recall:.5f}, new-article "
                        f"ratio {slices.new_ratio:.4f}, no-history ratio "
                        f"{slices.no_history_ratio:.4f} (gate {inputs.gate_ratio})")  # fmt: skip
    if failed:
        status.stopped = f"a gate fails for {run} at depth {depth}: {', '.join(failed)}"
    return not failed


def decide_depth(inputs: PanelInputs, status: PanelStatus, final: str) -> int:
    """The depth by the rule over `final`'s Recall@300 at the four depths."""
    measure = inputs.search.measure
    status.depth_values = []
    for depth in measure.final_depths:
        value = inputs.results[final].at(inputs.panel.trees, depth, measure.k)
        # The run's values share one name (run@trees): name each by its depth for the checks.
        status.depth_values.append((depth, replace(value, name=f"{value.name} at {depth}")))
    winner, checks = cost_ordered([value for _, value in status.depth_values], inputs.rule)
    status.depth_checks = checks
    depth = next(depth for depth, value in status.depth_values if value is winner)
    status.notes.append(f"depth {depth} by the rule ({winner.pooled:.5f} at {depth})")
    return depth


def locked_model(inputs: PanelInputs, status: PanelStatus, depth: int) -> LockedModel | None:
    """The model the lock names: the source's at 1,500, else the retraining at the depth.

    None while the retraining is not finished, or if a gate of the retraining fails.
    """
    trees = inputs.panel.trees
    if depth == inputs.search.measure.depth:
        return LockedModel(status.source.name, trees, depth)
    retrain = RunSpec(inputs.panel.depth_run(depth), DEPTH_STAGE, replace(status.choice,
                                                                         depth=depth))  # fmt: skip
    if not status.name(retrain, inputs.done):
        return None
    value = inputs.results[retrain.name].at(trees, depth, inputs.search.measure.k)
    status.notes.append(f"{retrain.name}: trained again at {depth}, {value.pooled:.5f}")
    if not gates_at(inputs, status, retrain.name, depth):
        return None
    return LockedModel(retrain.name, trees, depth)


def resolve(inputs: PanelInputs) -> PanelStatus:
    """Walk m2's steps with the results that exist (see the module docstring).

    Raises:
        ValueError: If the lock exists and names another model, trees or depth than the plan.
    """
    status = start(inputs)
    panel = inputs.panel
    final = RunSpec(panel.final_run, FINAL_STAGE,
                    FinalConfig(LIGHTGBM, status.source.name, panel.trees))  # fmt: skip
    if not status.name(final, inputs.done):
        return status
    depth = decide_depth(inputs, status, final.name)
    status.depth = depth
    if not gates_at(inputs, status, final.name, depth):
        return status
    status.model = locked_model(inputs, status, depth)
    if status.model is None or inputs.lock is None:
        return status
    if inputs.lock != status.model:
        raise ValueError(f"the lock names {inputs.lock}, the plan {status.model}")
    status.name(RunSpec(panel.panels_run, PANELS_STAGE, replace(status.choice, depth=depth)),
                inputs.done)  # fmt: skip
    return status
