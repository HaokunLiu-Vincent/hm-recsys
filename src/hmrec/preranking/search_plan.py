"""The stages of v2-s3-m1's search: every run, derived from the config and the results so far.

docs/proposal.md §5.8, configs/v2/preranking_search.yaml. The search goes stage by stage and a
stage's winner is the incumbent of the later stages, so the runs of a stage are known only once
the stages before it are decided. resolve() walks the stages in order with the results that
exist (the runs' tables in the state) and returns every stage's report and the runs that can
start now. A job runs only a run that resolve() names as runnable at that moment, with the
configuration it names (hmrec.preranking.search_job): nothing outside the config is run.

    L1  rates x trees      L2  groups       L3  objective     L4  leaves (+ edges)
    L5  min_data_in_leaf (+ edges)          L6  negatives (+ edges; 320 after a new draw)
    C1  seeds -> the spread (after L2: the COLD-MLP uses the groups L2 kept); one job per target
        week trains the three seeds (C1-<week>); C2-C5 wait while cold_mlp.after_c1 is "wait"
    C2  learning rate (+ edges, then the refinement)          C3  hidden layers
    C4  listwise weight (+ 0.55 if 0.3 and 1.0 differ by more than the spread)
    C5  8 epochs, if the final COLD-MLP configuration chose its last epoch
    L7  the final LightGBM configuration's trees again, the ablations, the linear baseline
    final   the two learned arms scored at their final points: every candidate, four depths
    arms, depth   decided from the results (the depth's retraining is a run)

This module imports neither polars, torch nor lightgbm.
"""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace

from hmrec.config import SelectionRule
from hmrec.preranking.search_rule import (
    Check,
    Value,
    check,
    cost_ordered,
    cost_ordered_by,
    edge_state,
    incumbent_choice,
)
from hmrec.preranking.search_settings import (
    DEFAULT,
    WAIT,
    AddedRun,
    Edges,
    RateCurve,
    SearchSettings,
)

LIGHTGBM, COLD_MLP, LINEAR = "lightgbm", "cold_mlp", "linear"
# The stage whose runs share a job per target week (the user's instruction of 2026-12-06).
GROUP_STAGE = "C1"
RRF, R6_ORDER = "rrf", "r6_order"
BASE_GROUP = "base"


def plain(value: float) -> str:
    """A number in a run's name: 6 significant digits, "p" for the point (0.05 -> 0p05).

    A run's name is its job's part and label, which hold a-z, 0-9, "_" and "-" only.
    """
    return f"{value:.6g}".replace(".", "p")


@dataclass(frozen=True)
class LgbConfig:
    """A LightGBM run: trained to num_trees, read every read_every trees."""

    objective: str
    learning_rate: float
    num_trees: int
    read_every: int
    num_leaves: int
    min_data_in_leaf: int
    negatives: int
    groups: tuple[str, ...]
    depth: int


@dataclass(frozen=True)
class NeuralConfig:
    """A COLD-MLP or linear run: trained for `epochs` epochs, read after each."""

    model: str
    learning_rate: float
    hidden_dims: tuple[int, ...]
    listwise_weight: float
    epochs: int
    seed: int
    negatives: int
    groups: tuple[str, ...]
    depth: int


@dataclass(frozen=True)
class DrawConfig:
    """A new draw of one training week's samples with more negatives per positive."""

    week: str
    negatives: int


@dataclass(frozen=True)
class FinalConfig:
    """A learned arm's final configuration scored at its point on every candidate."""

    arm: str
    source: str
    point: int


RunConfig = LgbConfig | NeuralConfig | DrawConfig | FinalConfig


@dataclass(frozen=True)
class RunSpec:
    """One run of the search: its name (the job's part), stage and configuration."""

    name: str
    stage: str
    config: RunConfig

    @property
    def arm(self) -> str:
        """lightgbm, cold_mlp, linear, or the arm a draw or a final scoring serves."""
        config = self.config
        if isinstance(config, LgbConfig | DrawConfig):
            return LIGHTGBM
        if isinstance(config, NeuralConfig):
            return config.model
        return config.arm


@dataclass(frozen=True)
class RunResult:
    """A finished run's measures: (point, depth, k) -> its Value."""

    name: str
    values: dict[tuple[int, int, int], Value]

    def curve(self, depth: int, k: int) -> list[tuple[int, Value]]:
        """(point, value) at the depth and K, by point."""
        return sorted((point, value) for (point, d, top), value in self.values.items()
                      if d == depth and top == k)  # fmt: skip

    def at(self, point: int, depth: int, k: int) -> Value:
        """The value at a point.

        Raises:
            KeyError: If the run was not read there.
        """
        return self.values[(point, depth, k)]


@dataclass
class StageReport:
    """What a stage named, what it waits for, and what it decided."""

    stage: str
    runs: list[str] = field(default_factory=list)
    waiting: list[str] = field(default_factory=list)
    decision: str = ""
    checks: list[Check] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@dataclass
class Book:
    """The resolution so far: the results, the reports and the runs that can start now."""

    settings: SearchSettings
    rule: SelectionRule
    results: Mapping[str, RunResult]
    done: set[str]
    reports: dict[str, StageReport] = field(default_factory=dict)
    runnable: list[RunSpec] = field(default_factory=list)
    named: dict[str, RunSpec] = field(default_factory=dict)

    def report(self, stage: str) -> StageReport:
        """The stage's report (created on first use)."""
        return self.reports.setdefault(stage, StageReport(stage))

    def ready(self, runs: Sequence[RunSpec]) -> bool:
        """Name the runs; the missing ones become runnable. True if every one is done."""
        missing = []
        for run in runs:
            if run.name in self.named and self.named[run.name] != run:
                raise ValueError(f"{run.name} is named twice with different configurations")
            self.named[run.name] = run
            report = self.report(run.stage)
            if run.name not in report.runs:
                report.runs.append(run.name)
            if run.name not in self.done:
                missing.append(run)
                if run.name not in report.waiting:
                    report.waiting.append(run.name)
                    self.runnable.append(run)
        return not missing

    @property
    def depth(self) -> int:
        """The selection's depth."""
        return self.settings.measure.depth

    def curve(self, name: str) -> list[tuple[int, Value]]:
        """A finished run's (point, value) at the selection's depth and K."""
        return self.results[name].curve(self.depth, self.settings.measure.k)

    def at(self, name: str, point: int) -> Value:
        """A finished run's value at a point (the selection's depth and K)."""
        return self.results[name].at(point, self.depth, self.settings.measure.k)


def single_read(config: LgbConfig) -> LgbConfig:
    """The configuration read at its own trees only: one prediction.

    The user's instruction of 2026-12-06: only L1 and L7's final curve are read every step.
    """
    return replace(config, read_every=config.num_trees)


def chosen_point(book: Book, name: str, stage: str) -> tuple[int, Value]:
    """A run's point by the cost-ordered rule over its readings (one training: margin 1%)."""
    curve = book.curve(name)
    value, checks = cost_ordered([value for _, value in curve], book.rule)
    book.report(stage).checks += checks
    point = next(point for point, item in curve if item is value)
    return point, value


# ---------------------------------------------------------------- LightGBM, L1-L6


@dataclass(frozen=True)
class LgbIncumbent:
    """LightGBM's incumbent: its run, its configuration at its trees, its value, its curve."""

    run: str
    config: LgbConfig
    value: Value
    curve: RateCurve


def l1_runs(settings: SearchSettings) -> list[tuple[RunSpec, RateCurve]]:
    """L1's runs: each rate trained to its maximum (the defaults otherwise)."""
    lgb = settings.lightgbm
    d = lgb.defaults
    runs = []
    for curve in lgb.stages.rates:
        config = LgbConfig(d.objective, curve.rate, curve.max_trees, curve.read_every,
                           d.num_leaves, d.min_data_in_leaf, d.negatives_per_positive, d.groups,
                           settings.measure.depth)  # fmt: skip
        runs.append((RunSpec(f"L1-lr{plain(curve.rate)}", "L1", config), curve))
    return runs


def stage_l1(book: Book) -> LgbIncumbent | None:
    """Each rate's trees (cost-ordered), then the rate, fewer trees the cheaper (ties: listed)."""
    runs = l1_runs(book.settings)
    if not book.ready([run for run, _ in runs]):
        return None
    chosen = []
    for position, (run, curve) in enumerate(runs):
        trees, value = chosen_point(book, run.name, "L1")
        chosen.append((trees, position, run, curve, value))
    chosen.sort(key=lambda item: (item[0], item[1]))
    winner, checks = cost_ordered([item[4] for item in chosen], book.rule)
    report = book.report("L1")
    report.checks += checks
    trees, _, run, curve, value = next(item for item in chosen if item[4] is winner)
    report.decision = f"learning rate {curve.rate:g} at {trees} trees ({value.name})"
    config = run.config
    assert isinstance(config, LgbConfig)
    return LgbIncumbent(run.name, replace(config, num_trees=trees), value, curve)


def lgb_option(
    book: Book, incumbent: LgbIncumbent, run: RunSpec, stage: str
) -> LgbIncumbent | None:
    """One option against the incumbent (incumbent form); None while it runs."""
    if not book.ready([run]):
        return None
    config = run.config
    assert isinstance(config, LgbConfig)
    value = book.at(run.name, config.num_trees)
    item = check(value, incumbent.value, book.rule)
    book.report(stage).checks.append(item)
    return replace(incumbent, run=run.name, config=config, value=value) if item.beats else incumbent


def stage_l2(book: Book, incumbent: LgbIncumbent) -> LgbIncumbent | None:
    """The groups added in order; each stays if it beats the incumbent set."""
    for group in book.settings.lightgbm.stages.groups:
        config = single_read(replace(incumbent.config, groups=(*incumbent.config.groups, group)))
        decided = lgb_option(book, incumbent, RunSpec(f"L2-{group}", "L2", config), "L2")
        if decided is None:
            return None
        incumbent = decided
    book.report("L2").decision = f"groups {' '.join(incumbent.config.groups)} ({incumbent.run})"
    return incumbent


def stage_l3(book: Book, incumbent: LgbIncumbent) -> LgbIncumbent | None:
    """The objective (lambdarank against the incumbent's)."""
    objective = book.settings.lightgbm.stages.objective
    config = single_read(replace(incumbent.config, objective=objective))
    decided = lgb_option(book, incumbent, RunSpec(f"L3-{objective}", "L3", config), "L3")
    if decided is not None:
        book.report("L3").decision = f"objective {decided.config.objective} ({decided.run})"
    return decided


@dataclass(frozen=True)
class Grid:
    """A grid stage: its values, edges, how a value becomes a run, and how a run is valued."""

    stage: str
    incumbent_key: float
    incumbent_value: Value
    values: tuple[float, ...]
    edges: Edges
    make_run: Callable[[float], RunSpec]
    value_of: Callable[[RunSpec], Value]
    spread: float = 0.0


def grid_known(book: Book, grid: Grid) -> Callable[[float], Value | None]:
    """Value -> its measured value (the incumbent's included), or None if not run yet."""

    def known(key: float) -> Value | None:
        if math.isclose(key, grid.incumbent_key, rel_tol=1e-12):
            return grid.incumbent_value
        run = grid.make_run(key)
        return grid.value_of(run) if run.name in book.done else None

    return known


def grid_values(
    book: Book, grid: Grid, prerequisite: Callable[[float], bool] | None = None
) -> dict[float, Value] | None:
    """Every value of the grid and of its edge steps, measured; None while some still run.

    Args:
        book: The resolution.
        grid: The stage.
        prerequisite: For a value, whether what its run needs exists (it names that work as
            runnable itself); None if nothing is needed.
    """
    if not book.ready([grid.make_run(value) for value in grid.values]):
        return None
    known = grid_known(book, grid)

    def beat(candidate: Value, reference: Value) -> bool:
        return check(candidate, reference, book.rule, grid.spread).beats

    state = edge_state((grid.incumbent_key, *grid.values), known,
                       (grid.edges.down, grid.edges.up), beat)  # fmt: skip
    notes = book.report(grid.stage).notes
    notes += [f"edge step {item}" for item in state.fired if f"edge step {item}" not in notes]
    if state.needed:
        allowed = [v for v in state.needed if prerequisite is None or prerequisite(v)]
        book.ready([grid.make_run(value) for value in allowed])
        return None
    measured = {key: known(key) for key in state.values}
    return {key: value for key, value in measured.items() if value is not None}


def options_in_order(grid: Grid, measured: Mapping[float, Value]) -> list[Value]:
    """The options other than the incumbent: the grid's listed order, then the edge steps."""
    keys = [*grid.values, *grid.edges.down, *grid.edges.up]
    return [measured[key] for key in keys if key in measured and key != grid.incumbent_key]


def lgb_grid(
    book: Book,
    incumbent: LgbIncumbent,
    stage: tuple[str, str],
    grid_parts: tuple[tuple[float, ...], Edges],
    make_config: Callable[[float], LgbConfig],
) -> Grid:
    """A LightGBM grid stage at the incumbent's trees.

    Args:
        book: The resolution.
        incumbent: The incumbent.
        stage: (the stage, the name prefix of its runs).
        grid_parts: (the values, the edges).
        make_config: Value -> the run's configuration.
    """
    name, prefix = stage

    def make_run(key: float) -> RunSpec:
        return RunSpec(f"{prefix}{plain(key)}", name, make_config(key))

    def value_of(run: RunSpec) -> Value:
        return book.at(run.name, incumbent.config.num_trees)

    current = {"L4": incumbent.config.num_leaves, "L5": incumbent.config.min_data_in_leaf,
               "L6": incumbent.config.negatives}[name]  # fmt: skip
    return Grid(name, float(current), incumbent.value, grid_parts[0], grid_parts[1], make_run,
                value_of)  # fmt: skip


def decide_lgb_grid(
    book: Book, incumbent: LgbIncumbent, grid: Grid, measured: Mapping[float, Value], cost: bool
) -> LgbIncumbent:
    """The stage's choice (cost-ordered by the value, or the incumbent form)."""
    if cost:
        ordered = [measured[key] for key in sorted(measured)]
        winner, checks = cost_ordered(ordered, book.rule)
    else:
        winner, checks = incumbent_choice(incumbent.value, options_in_order(grid, measured),
                                          book.rule)  # fmt: skip
    report = book.report(grid.stage)
    report.checks += checks
    key = next(key for key, value in measured.items() if value is winner)
    report.decision = f"{key:g} ({winner.name})"
    if math.isclose(key, grid.incumbent_key, rel_tol=1e-12):
        return incumbent
    run = grid.make_run(key)
    assert isinstance(run.config, LgbConfig)
    return replace(incumbent, run=run.name, config=run.config, value=winner)


def stage_l4(book: Book, incumbent: LgbIncumbent) -> LgbIncumbent | None:
    """The leaves (cost-ordered, with edges)."""
    stages = book.settings.lightgbm.stages
    grid = lgb_grid(book, incumbent, ("L4", "L4-leaves"),
                    (tuple(float(v) for v in stages.leaves), stages.leaves_edges),
                    lambda key: single_read(replace(incumbent.config,
                                                    num_leaves=int(key))))  # fmt: skip
    measured = grid_values(book, grid)
    return None if measured is None else decide_lgb_grid(book, incumbent, grid, measured, True)


def stage_l5(book: Book, incumbent: LgbIncumbent) -> LgbIncumbent | None:
    """min_data_in_leaf (incumbent form, with edges)."""
    stages = book.settings.lightgbm.stages
    grid = lgb_grid(book, incumbent, ("L5", "L5-mdl"),
                    (tuple(float(v) for v in stages.min_data), stages.min_data_edges),
                    lambda key: single_read(replace(incumbent.config,
                                                    min_data_in_leaf=int(key))))  # fmt: skip
    measured = grid_values(book, grid)
    return None if measured is None else decide_lgb_grid(book, incumbent, grid, measured, False)


def draw_runs(book: Book, negatives: int) -> list[RunSpec]:
    """The new draws of the training weeks' samples that a run with `negatives` needs."""
    return [RunSpec(f"L6-draw{negatives}-{week}", "L6", DrawConfig(week, negatives))
            for week in book.settings.lightgbm.stages.draw_weeks]  # fmt: skip


def stage_l6(book: Book, incumbent: LgbIncumbent, stored: int) -> LgbIncumbent | None:
    """Negatives per positive (cost-ordered, with edges); above `stored` a new draw first."""
    stages = book.settings.lightgbm.stages
    grid = lgb_grid(book, incumbent, ("L6", "L6-neg"),
                    (tuple(float(v) for v in stages.negatives), stages.negatives_edges),
                    lambda key: single_read(replace(incumbent.config,
                                                    negatives=int(key))))  # fmt: skip

    def drawn(key: float) -> bool:
        return key <= stored or book.ready(draw_runs(book, int(key)))

    measured = grid_values(book, grid, drawn)
    if measured is None:
        return None
    for key in measured:
        if key > stored:
            book.ready(draw_runs(book, int(key)))  # done: named for the report
    return decide_lgb_grid(book, incumbent, grid, measured, True)


# ---------------------------------------------------------------- the COLD-MLP, C1-C5


@dataclass(frozen=True)
class NeuralIncumbent:
    """The COLD-MLP's incumbent: its run, configuration, chosen epoch and value."""

    run: str
    config: NeuralConfig
    epoch: int
    value: Value


def cold_default(settings: SearchSettings, groups: tuple[str, ...], seed: int) -> NeuralConfig:
    """The COLD-MLP's default configuration with a seed, on LightGBM's kept groups."""
    d = settings.cold_mlp.defaults
    return NeuralConfig(COLD_MLP, d.learning_rate, d.hidden_dims, d.listwise_weight, d.epochs,
                        seed, d.negatives_per_positive, groups, settings.measure.depth)  # fmt: skip


def neural_value(book: Book, run: RunSpec) -> tuple[int, Value]:
    """A finished neural run's epoch (cost-ordered, one training) and value."""
    return chosen_point(book, run.name, run.stage)


def stage_c1(book: Book, groups: tuple[str, ...]) -> tuple[NeuralIncumbent, float] | None:
    """The default with three seeds: the incumbent (the first seed's run) and the seed spread."""
    runs = [RunSpec(f"C1-seed{seed}", "C1", cold_default(book.settings, groups, seed))
            for seed in book.settings.cold_mlp.seeds]  # fmt: skip
    if not book.ready(runs):
        return None
    values = [neural_value(book, run) for run in runs]
    pooled = [value.pooled for _, value in values]
    spread = max(pooled) - min(pooled)
    epoch, value = values[0]
    first = runs[0].config
    assert isinstance(first, NeuralConfig)
    report = book.report("C1")
    report.decision = f"seed spread {spread:.6g} (pooled {', '.join(f'{p:.6g}' for p in pooled)})"
    return NeuralIncumbent(runs[0].name, first, epoch, value), spread


def neural_grid(
    book: Book, incumbent: NeuralIncumbent, stage: tuple[str, str, float],
    grid_parts: tuple[tuple[float, ...], Edges], make_config: Callable[[float], NeuralConfig],
) -> Grid:  # fmt: skip
    """A neural grid stage (incumbent form, margin with the spread).

    Args:
        book: The resolution.
        incumbent: The incumbent.
        stage: (the stage, the name prefix of its runs, the seed spread).
        grid_parts: (the values, the edges).
        make_config: Value -> the run's configuration.
    """
    name, prefix, spread = stage

    def make_run(key: float) -> RunSpec:
        return RunSpec(f"{prefix}{plain(key)}", name, make_config(key))

    def value_of(run: RunSpec) -> Value:
        return neural_value(book, run)[1]

    current = {"C2": incumbent.config.learning_rate, "C4": incumbent.config.listwise_weight}[name]
    return Grid(name, current, incumbent.value, grid_parts[0], grid_parts[1], make_run, value_of,
                spread)  # fmt: skip


def decide_neural(
    book: Book, incumbent: NeuralIncumbent, options: Sequence[RunSpec], spread: float, stage: str
) -> NeuralIncumbent:
    """The incumbent form over finished neural runs, margin max(1%, spread)."""
    values = [neural_value(book, run) for run in options]
    winner, checks = incumbent_choice(incumbent.value, [value for _, value in values], book.rule,
                                      spread)  # fmt: skip
    report = book.report(stage)
    report.checks += checks
    if winner is incumbent.value:
        report.decision = f"the incumbent stays ({incumbent.value.name})"
        return incumbent
    position = next(i for i, (_, value) in enumerate(values) if value is winner)
    config = options[position].config
    assert isinstance(config, NeuralConfig)
    report.decision = f"{options[position].name} ({winner.name})"
    return NeuralIncumbent(options[position].name, config, values[position][0], winner)


def refine_runs(grid: Grid, measured: Mapping[float, Value]) -> list[RunSpec]:
    """The geometric midpoints on both sides of the value with the highest pooled measure.

    A tie goes to the incumbent, then to the first in the stage's order (the grid's values,
    then the edge steps).
    """
    keys = [grid.incumbent_key, *grid.values, *grid.edges.down, *grid.edges.up]
    ordered = [key for key in dict.fromkeys(keys) if key in measured]
    best = max(ordered, key=lambda key: measured[key].pooled)
    return [grid.make_run(best / math.sqrt(2)), grid.make_run(best * math.sqrt(2))]


def stage_c2(book: Book, incumbent: NeuralIncumbent, spread: float) -> NeuralIncumbent | None:
    """The learning rate: the grid, its edges, then the refinement; the incumbent form."""
    stages = book.settings.cold_mlp.stages
    grid = neural_grid(book, incumbent, ("C2", "C2-lr", spread), (stages.rates, stages.rate_edges),
                       lambda key: replace(incumbent.config, learning_rate=key))  # fmt: skip
    measured = grid_values(book, grid)
    if measured is None:
        return None
    refined = refine_runs(grid, measured) if stages.refine else []
    if not book.ready(refined):
        return None
    keys = [*grid.values, *grid.edges.down, *grid.edges.up]
    options = [grid.make_run(key) for key in keys if key in measured]
    return decide_neural(book, incumbent, [*options, *refined], spread, "C2")


def stage_c3(book: Book, incumbent: NeuralIncumbent, spread: float) -> NeuralIncumbent | None:
    """The hidden layers (incumbent form)."""
    runs = [RunSpec("C3-hidden" + "-".join(str(v) for v in dims), "C3",
                    replace(incumbent.config, hidden_dims=dims))
            for dims in book.settings.cold_mlp.stages.hidden]  # fmt: skip
    if not book.ready(runs):
        return None
    return decide_neural(book, incumbent, runs, spread, "C3")


def stage_c4(book: Book, incumbent: NeuralIncumbent, spread: float) -> NeuralIncumbent | None:
    """The listwise weight (incumbent form), with 0.55 if 0.3 and 1.0 differ by > the spread."""
    stages = book.settings.cold_mlp.stages
    grid = neural_grid(book, incumbent, ("C4", "C4-lw", spread),
                       (stages.listwise, Edges((), ())),
                       lambda key: replace(incumbent.config, listwise_weight=key))  # fmt: skip
    measured = grid_values(book, grid)
    if measured is None:
        return None
    low, high = stages.listwise_between
    options = [grid.make_run(key) for key in stages.listwise]
    if low in measured and high in measured:
        gap = abs(measured[low].pooled - measured[high].pooled)
        if gap > spread:
            extra = grid.make_run(stages.listwise_conditional)
            book.report("C4").notes.append(f"{low:g} and {high:g} differ by {gap:.6g} > spread")
            if not book.ready([extra]):
                return None
            options.append(extra)
    return decide_neural(book, incumbent, options, spread, "C4")


def stage_c5(book: Book, incumbent: NeuralIncumbent) -> NeuralIncumbent | None:
    """If the final configuration chose its last epoch, it is trained once to final_epochs."""
    report = book.report("C5")
    if incumbent.epoch < incumbent.config.epochs:
        report.decision = f"epoch {incumbent.epoch} < {incumbent.config.epochs}: not run"
        return incumbent
    epochs = book.settings.cold_mlp.final_epochs
    run = RunSpec(f"C5-epochs{epochs}", "C5", replace(incumbent.config, epochs=epochs))
    if not book.ready([run]):
        return None
    epoch, value = neural_value(book, run)
    assert isinstance(run.config, NeuralConfig)
    report.decision = f"epoch {epoch} of {epochs} ({value.name})"
    return NeuralIncumbent(run.name, run.config, epoch, value)


# ---------------------------------------------------------------- L7, the finals, arms, depth


def linear_config(settings: SearchSettings, groups: tuple[str, ...]) -> NeuralConfig:
    """The linear baseline: the COLD-MLP's default training with no hidden layer."""
    d = settings.cold_mlp.defaults
    return NeuralConfig(LINEAR, d.learning_rate, (), d.listwise_weight, d.epochs, d.seed,
                        d.negatives_per_positive, groups, settings.measure.depth)  # fmt: skip


def stage_l7(book: Book, incumbent: LgbIncumbent) -> LgbIncumbent | None:
    """The final configuration's trees read again to its rate's maximum.

    Then the ablations (one model without each kept optional group) and the linear baseline
    are named.
    """
    curve = incumbent.curve
    config = replace(incumbent.config, num_trees=curve.max_trees, read_every=curve.read_every)
    run = RunSpec("L7-final", "L7", config)
    if not book.ready([run]):
        return None
    trees, value = chosen_point(book, run.name, "L7")
    final = LgbIncumbent(run.name, replace(config, num_trees=trees), value, curve)
    book.report("L7").decision = f"{trees} trees ({value.name})"
    groups = final.config.groups
    others = [
        RunSpec(f"L7-without-{group}", "L7",
                single_read(replace(final.config, groups=tuple(g for g in groups if g != group))))
        for group in groups if group != BASE_GROUP and book.settings.lightgbm.stages.ablation
    ]  # fmt: skip
    others.append(RunSpec("L7-linear", "L7", linear_config(book.settings, groups)))
    book.ready(others)
    return final


def final_run(arm: str, source: str, point: int) -> RunSpec:
    """The scoring of a learned arm's final configuration on every candidate."""
    return RunSpec(f"final-{arm}", "final", FinalConfig(arm, source, point))


@dataclass(frozen=True)
class ArmPoint:
    """A trained arm's final configuration: its run, point and the run's configuration."""

    run: str
    point: int
    config: LgbConfig | NeuralConfig
    value: Value


@dataclass(frozen=True)
class ArmsInputs:
    """What the arms and the depth are decided from, besides the runs' measures.

    Attributes:
        costs: Arm -> its measured cost per week in USD (training plus scoring, mean over the
            targets; hmrec.preranking.search_records.arm_costs). Empty until the finals ran.
        baselines: Untrained arm (rrf, r6_order) -> depth -> its Recall@300 (m0's sums).
    """

    costs: Mapping[str, float]
    baselines: Mapping[str, Mapping[int, Value]]


@dataclass
class SearchStatus:
    """Where the search stands: the reports in order, the runs that can start, the decisions."""

    reports: list[StageReport]
    runnable: list[RunSpec]
    named: dict[str, RunSpec]
    lightgbm: LgbIncumbent | None
    cold_mlp: NeuralIncumbent | None
    spread: float | None
    points: dict[str, ArmPoint]
    arm: str | None = None
    depth: int | None = None

    def group_runs(self, name: str, targets: Sequence[str]) -> tuple[list[RunSpec], str]:
        """The runs and target of a group job "C1-<week>": C1's seeds, all runnable now.

        Raises:
            ValueError: If the name is not C1-<a target>, or C1's runs are not all runnable.
        """
        stage, _, target = name.partition("-")
        runs = [run for run in self.runnable if run.stage == stage]
        if stage != GROUP_STAGE or target not in targets or not runs:
            raise ValueError(f"{name} is not a group job the search can start now")
        if any(run.name not in {item.name for item in runs} for run in self.named.values()
               if run.stage == stage):  # fmt: skip
            raise ValueError(f"some runs of {stage} are finished or not runnable")
        return runs, target

    def runnable_run(self, name: str) -> RunSpec:
        """The run a job may start now.

        Raises:
            ValueError: If the plan does not name it as runnable now.
        """
        for run in self.runnable:
            if run.name == name:
                return run
        raise ValueError(f"{name} is not a run the search can start now")


def lgb_chain(book: Book, stored: int) -> tuple[LgbIncumbent | None, LgbIncumbent | None]:
    """L1-L6 then L7: (the incumbent after L2, the final configuration), each None if not yet."""
    incumbent = stage_l1(book)
    after_l2 = None if incumbent is None else stage_l2(book, incumbent)
    incumbent = after_l2
    for stage in (stage_l3, stage_l4, stage_l5):
        incumbent = None if incumbent is None else stage(book, incumbent)
    incumbent = None if incumbent is None else stage_l6(book, incumbent, stored)
    final = None if incumbent is None else stage_l7(book, incumbent)
    return after_l2, final


def cold_chain(book: Book, groups: tuple[str, ...]) -> tuple[NeuralIncumbent | None, float | None]:
    """C1-C5: (the final COLD-MLP configuration, the seed spread), each None if not yet."""
    first = stage_c1(book, groups)
    if first is None:
        return None, None
    incumbent, spread = first
    if book.settings.cold_mlp.after_c1 == DEFAULT:
        book.report("C2").decision = (
            "C2-C5 are not run (the user's decision of 2026-12-07): the COLD-MLP's final "
            f"configuration is C1's default, {incumbent.run} at epoch {incumbent.epoch}"
        )
        return incumbent, spread
    if book.settings.cold_mlp.after_c1 == WAIT:
        book.report("C2").decision = (
            "C2-C5 wait for the user's decision (configs/v2/preranking_search.yaml: "
            "cold_mlp.after_c1)"
        )
        return None, spread
    decided: NeuralIncumbent | None = incumbent
    for stage in (stage_c2, stage_c3, stage_c4):
        decided = None if decided is None else stage(book, decided, spread)
    decided = None if decided is None else stage_c5(book, decided)
    return decided, spread


def arm_points(
    book: Book, final_lgb: LgbIncumbent | None, final_cold: NeuralIncumbent | None
) -> dict[str, ArmPoint]:
    """The trained arms' final points known so far (the linear's from its L7 run)."""
    points = {}
    if final_lgb is not None:
        points[LIGHTGBM] = ArmPoint(final_lgb.run, final_lgb.config.num_trees, final_lgb.config,
                                    final_lgb.value)  # fmt: skip
    if final_cold is not None:
        points[COLD_MLP] = ArmPoint(final_cold.run, final_cold.epoch, final_cold.config,
                                    final_cold.value)  # fmt: skip
    if "L7-linear" in book.done:
        linear = book.named["L7-linear"]
        assert isinstance(linear.config, NeuralConfig)
        epoch, value = neural_value(book, linear)
        points[LINEAR] = ArmPoint(linear.name, epoch, linear.config, value)
    return points


def stage_arms(
    book: Book, trained: Mapping[str, ArmPoint], spread: float, inputs: ArmsInputs
) -> str | None:
    """The cheapest arm that no costlier arm beats; None until every arm has a cost.

    The margin takes the seed spread when the COLD-MLP is one side of a comparison.
    """
    arms = book.settings.arms
    if any(arm not in inputs.costs for arm in arms):
        return None
    depth = book.depth
    values = {arm: inputs.baselines[arm][depth] for arm in (RRF, R6_ORDER)}
    values |= {arm: point.value for arm, point in trained.items()}
    ordered = sorted(arms, key=lambda arm: (inputs.costs[arm], arms.index(arm)))
    by_value = {id(values[arm]): arm for arm in arms}

    def spread_of(candidate: Value, reference: Value) -> float:
        pair = {by_value[id(candidate)], by_value[id(reference)]}
        return spread if COLD_MLP in pair else 0.0

    winner, checks = cost_ordered_by([values[arm] for arm in ordered], book.rule, spread_of)
    report = book.report("arms")
    report.checks += checks
    arm = by_value[id(winner)]
    costs = ", ".join(f"{name} {inputs.costs[name]:.4f}" for name in ordered)
    report.decision = f"{arm} (cost per week, USD: {costs})"
    return arm


def depth_values(
    book: Book, arm: str, trained: Mapping[str, ArmPoint], inputs: ArmsInputs
) -> list[tuple[int, Value]] | None:
    """The arm's Recall@300 at the four depths from its scoring at 1,500 (None if not scored)."""
    depths = book.settings.measure.final_depths
    if arm in (RRF, R6_ORDER):
        return [(depth, inputs.baselines[arm][depth]) for depth in depths]
    final = f"final-{arm}"
    if arm == LINEAR:
        point = trained[arm]
        if not book.ready([final_run(arm, point.run, point.point)]):
            return None
    k = book.settings.measure.k
    point = trained[arm].point
    return [(depth, book.results[final].at(point, depth, k)) for depth in depths]


def stage_depth(
    book: Book, arm: str, trained: Mapping[str, ArmPoint], inputs: ArmsInputs
) -> int | None:
    """The shallowest depth no deeper one beats (one scoring: margin 1%).

    Then, for a trained arm and a depth below the selection's, the arm is trained again at
    that depth (a run of its own).
    """
    values = depth_values(book, arm, trained, inputs)
    if values is None:
        return None
    winner, checks = cost_ordered([value for _, value in values], book.rule)
    report = book.report("depth")
    report.checks += checks
    depth = next(depth for depth, value in values if value is winner)
    report.decision = f"{depth} for {arm} ({winner.name})"
    if depth == book.depth or arm not in trained:
        return depth
    point = trained[arm]
    config = point.config
    if isinstance(config, LgbConfig):
        config = single_read(replace(config, num_trees=point.point, depth=depth))
    else:
        config = replace(config, epochs=point.point, depth=depth)
    run = RunSpec(f"depth{depth}-{arm}", "depth", config)
    if book.ready([run]):
        again = book.results[run.name].at(point.point, depth, book.settings.measure.k)
        weeks = " ".join(f"{week:.5f}" for week in again.weeks)
        read = f"against {winner.pooled:.5f} read from the scoring at {book.depth}"
        report.notes.append(f"trained again at {depth}: {again.pooled:.5f} (weeks {weeks}), {read}")
    return depth


def added_config(added: AddedRun, depth: int) -> LgbConfig:
    """An added run's configuration, trained to its trees and read every read_every."""
    return LgbConfig(added.objective, added.learning_rate, added.max_trees, added.read_every,
                     added.num_leaves, added.min_data_in_leaf, added.negatives_per_positive,
                     added.groups, depth)  # fmt: skip


def stage_added(book: Book, final: LgbIncumbent) -> None:
    """The LightGBM runs added after results were seen (outside the search).

    Each one's trees come from the cost-ordered rule on its own curve, and it is compared with
    LightGBM's final configuration by the rule; nothing is selected.
    """
    runs = [RunSpec(added.name, "added", added_config(added, book.depth))
            for added in book.settings.added]  # fmt: skip
    if not runs:
        return
    book.ready(runs)
    report = book.report("added")
    for run in runs:
        if run.name not in book.done:
            continue
        trees, value = chosen_point(book, run.name, "added")
        item = check(value, final.value, book.rule)
        report.checks.append(item)
        verdict = "beats" if item.beats else "does not beat"
        report.notes.append(f"{run.name}: {trees} trees, {value.pooled:.5f}; {verdict} "
                            f"{final.value.name}")  # fmt: skip
    report.decision = "outside the search: nothing is selected (the user decides at the review)"


def finals_and_arms(
    book: Book,
    finals: tuple[LgbIncumbent | None, NeuralIncumbent | None],
    spread: float | None,
    inputs: ArmsInputs,
) -> tuple[dict[str, ArmPoint], str | None, int | None]:
    """Name the two finals; once every arm is measured, decide the arm and the depth.

    Returns:
        (the trained arms' points known so far, the arm, the depth; None while undecided).
    """
    final_lgb, final_cold = finals
    if final_lgb is not None:
        book.ready([final_run(LIGHTGBM, final_lgb.run, final_lgb.config.num_trees)])
    if final_cold is not None:
        book.ready([final_run(COLD_MLP, final_cold.run, final_cold.epoch)])
    points = arm_points(book, final_lgb, final_cold)
    if final_lgb is not None:
        stage_added(book, final_lgb)
    names = (f"final-{LIGHTGBM}", f"final-{COLD_MLP}")
    complete = len(points) == 3 and all(name in book.done for name in names)
    if not complete or spread is None:
        return points, None, None
    arm = stage_arms(book, points, spread, inputs)
    return points, arm, None if arm is None else stage_depth(book, arm, points, inputs)


STAGE_ORDER = ("L1", "L2", "L3", "L4", "L5", "L6", "C1", "C2", "C3", "C4", "C5", "L7", "added",
               "final", "arms", "depth")  # fmt: skip


def resolve(
    settings: SearchSettings,
    rule: SelectionRule,
    finished: tuple[Mapping[str, RunResult], set[str]],
    stored_negatives: int,
    inputs: ArmsInputs,
) -> SearchStatus:
    """Walk the stages with the results that exist (see the module docstring).

    Args:
        settings: configs/v2/preranking_search.yaml.
        rule: configs/selection_rule.yaml.
        finished: (the finished training and scoring runs' measures by run, the names of every
            finished run, the draws included).
        stored_negatives: The negatives per positive m0's samples hold (160).
        inputs: The arms' costs and the untrained baselines.
    """
    results, done = finished
    book = Book(settings, rule, results, done)
    after_l2, final_lgb = lgb_chain(book, stored_negatives)
    final_cold, spread = (None, None) if after_l2 is None else cold_chain(
        book, after_l2.config.groups
    )  # fmt: skip
    points, arm, depth = finals_and_arms(book, (final_lgb, final_cold), spread, inputs)
    reports = [book.reports[stage] for stage in STAGE_ORDER if stage in book.reports]
    return SearchStatus(reports, book.runnable, book.named, final_lgb, final_cold, spread, points,
                        arm, depth)  # fmt: skip
