"""hmrec.preranking.search_plan: the stages of v2-s3-m1's search, walked with made-up results.

Each test plays the search from the start with an oracle that gives every runnable run a
measured value (a made-up pooled Recall@300 and four weekly values), and checks which runs
the plan names, in which order, and what it decides. The values are chosen by hand so that
each rule fires or not (the comments say why).
"""

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest

from hmrec.config import load_selection_rule
from hmrec.preranking.search_plan import (
    COLD_MLP,
    LIGHTGBM,
    LINEAR,
    R6_ORDER,
    RRF,
    ArmsInputs,
    DrawConfig,
    FinalConfig,
    LgbConfig,
    NeuralConfig,
    RunResult,
    RunSpec,
    SearchStatus,
    resolve,
)
from hmrec.preranking.search_rule import Value
from hmrec.preranking.search_settings import (
    CONTINUE,
    DEFAULT,
    WAIT,
    SearchSettings,
    load_search_settings,
)

REPO = Path(__file__).resolve().parents[2]
SAMPLE_WEEKS = ("D1", "D2", "D3", "D4", "F1", "F2", "F3", "F4")
RULE = load_selection_rule(REPO / "configs" / "selection_rule.yaml")
STORED = 160


def settings(after_c1: str = CONTINUE) -> SearchSettings:
    """The committed search; the tests that walk past C1 open the gate after it."""
    search = load_search_settings(REPO / "configs" / "v2" / "preranking_search.yaml", SAMPLE_WEEKS)
    return replace(search, cold_mlp=replace(search.cold_mlp, after_c1=after_c1))


def value(name: str, pooled: float) -> Value:
    """A value equal in every week (so 'better in 3 of 4 weeks' follows the pooled value)."""
    return Value(name, pooled, (pooled,) * 4)


def points_of(spec: RunSpec) -> list[int]:
    config = spec.config
    if isinstance(config, LgbConfig):
        return list(range(config.read_every, config.num_trees + 1, config.read_every))
    if isinstance(config, NeuralConfig):
        return list(range(1, config.epochs + 1))
    if isinstance(config, FinalConfig):
        return [config.point]
    return []


def result_of(
    spec: RunSpec, pooled_at: Callable[[RunSpec, int], float], depths: tuple[int, ...]
) -> RunResult:
    values = {}
    for point in points_of(spec):
        for depth in depths:
            values[(point, depth, 300)] = value(f"{spec.name}@{point}", pooled_at(spec, point))
    return RunResult(spec.name, values)


BASELINES = {
    arm: {d: value(f"{arm}@{d}", pooled) for d in (800, 1000, 1200, 1500)}
    for arm, pooled in ((RRF, 0.26), (R6_ORDER, 0.27))
}


def play(
    pooled_at: Callable[[RunSpec, int], float],
    costs: dict[str, float] | None = None,
    after_c1: str = CONTINUE,
) -> tuple[SearchStatus, list[str]]:
    """Run every runnable run until none is left; return the final status and the run order."""
    limit = 200
    results: dict[str, RunResult] = {}
    done: set[str] = set()
    order: list[str] = []
    search = settings(after_c1)
    status = resolve(search, RULE, (results, done), STORED, ArmsInputs({}, BASELINES))
    for _ in range(limit):
        if not status.runnable:
            return status, order
        for spec in status.runnable:
            config = spec.config
            depths = (800, 1000, 1200, 1500) if isinstance(config, FinalConfig) else (1500,)
            if isinstance(config, LgbConfig | NeuralConfig):
                depths = (config.depth,)  # a run is measured at its own depth
            results[spec.name] = result_of(spec, pooled_at, depths)
            done.add(spec.name)
            order.append(spec.name)
        inputs = ArmsInputs(costs or {}, BASELINES)
        status = resolve(search, RULE, (results, done), STORED, inputs)
    raise AssertionError("the search did not end")


def flat(spec: RunSpec, point: int) -> float:
    """Every run equal at every point: no option ever beats the incumbent."""
    del spec, point
    return 0.30


def test_with_equal_results_every_incumbent_stays_and_only_the_named_runs_run() -> None:
    costs = {R6_ORDER: 0.001, RRF: 0.002, LINEAR: 0.01, LIGHTGBM: 0.05, COLD_MLP: 0.04}
    status, order = play(flat, costs)
    assert order[:3] == ["L1-lr0p1", "L1-lr0p2", "L1-lr0p05"]
    # L1: each rate's first reading is not beaten, so 0.1 at 50, 0.2 at 25, 0.05 at 100; the
    # cheapest is 0.2 at 25 trees.
    assert status.lightgbm is not None and status.lightgbm.config.learning_rate == 0.2
    # L2-L6 run at the incumbent's 25 trees; no edge fires (no edge beats its neighbour).
    assert "L2-g1" in order and "L6-neg40" in order and "L6-neg20" not in order
    assert not any(name.startswith("L6-draw") for name in order)
    # C1 then C2 (+ refinement), C3, C4; the epoch of 5 epochs is 1 (no later epoch beats it),
    # so C5 is not run.
    assert "C5-epochs8" not in order
    assert {"C2-lr0p00141421", "C2-lr0p00282843"} <= set(order)  # the refinement around 0.002
    assert "C4-lw0p55" not in order  # 0.3 and 1.0 are equal: not more than the spread (0)
    # L7: the final curve, one ablation per kept optional group (none kept), the linear model.
    assert "L7-final" in order and "L7-linear" in order
    assert not any(name.startswith("L7-without") for name in order)
    # The arms by cost: the R6 order (0.27) and RRF (0.26) are beaten by the linear model
    # (0.30, +11%), which no costlier arm beats (all 0.30): the linear model. Its depths
    # need its own final scoring; all equal, so the shallowest, and it is trained again.
    assert status.arm == LINEAR and "final-linear" in order
    assert status.depth == 800 and order[-1] == "depth800-linear"


def test_l1_picks_fewer_trees_unless_more_beat_them() -> None:
    def curve(spec: RunSpec, point: int) -> float:
        # Rate 0.05 rises 2% per 100 trees up to 600, then flat; the others stay at 0.30.
        if spec.name == "L1-lr0p05":
            return 0.30 * (1.02 ** min(point // 100, 6))
        return 0.30

    status, _ = play(curve)
    # 0.05's trees: 600 (no costlier reading beats it, 500 is beaten by 600). It costs more
    # trees than 0.2's 25 and 0.1's 50 but beats both by > 1%.
    assert status.lightgbm is not None
    l1 = next(r for r in status.reports if r.stage == "L1")
    assert "0.05 at 600 trees" in l1.decision


def test_the_edge_rule_runs_up_to_two_steps_outward() -> None:
    def leaves(spec: RunSpec, point: int) -> float:
        del point
        config = spec.config
        if spec.stage == "L4" and isinstance(config, LgbConfig):
            # More leaves are better by 2% per doubling: 127 beats 63, 255 beats 127, 511 too.
            return 0.30 * (1.02 ** {31: -1, 127: 1, 255: 2, 511: 3}[config.num_leaves])
        return 0.30

    status, order = play(leaves)
    assert [n for n in order if n.startswith("L4")] == [
        "L4-leaves31", "L4-leaves127", "L4-leaves255", "L4-leaves511",
    ]  # fmt: skip
    l4 = next(r for r in status.reports if r.stage == "L4")
    assert l4.decision.startswith("511") and "edge step up 255" in l4.notes


def test_l6_draws_320_only_after_160_beats_80_and_then_trains_on_the_draw() -> None:
    def negatives(spec: RunSpec, point: int) -> float:
        del point
        config = spec.config
        if spec.stage == "L6" and isinstance(config, LgbConfig):
            return 0.30 * (1.02 if config.negatives >= 160 else 1.0)
        return 0.30

    status, order = play(negatives)
    draws = [n for n in order if n.startswith("L6-draw320")]
    assert draws == [f"L6-draw320-{w}" for w in ("D1", "D2", "D3", "D4", "F1", "F2", "F3")]
    assert order.index("L6-neg320") > max(order.index(n) for n in draws)
    assert all(isinstance(status.named[n].config, DrawConfig) for n in draws)
    # 320 does not beat 160 (equal): the cost-ordered rule keeps 160.
    assert status.lightgbm is not None and status.lightgbm.config.negatives == 160


def test_the_seed_spread_widens_the_cold_mlp_margin_and_c4_runs_055() -> None:
    def cold(spec: RunSpec, point: int) -> float:
        del point
        config = spec.config
        if not isinstance(config, NeuralConfig) or config.model != COLD_MLP:
            return 0.30
        if spec.stage == "C1":
            return {42: 0.300, 43: 0.306, 44: 0.303}[config.seed]  # spread 0.006 (2% of 0.30)
        if spec.stage == "C2":
            return 0.3045 if config.learning_rate == 0.004 else 0.30  # +1.5% < the spread
        if spec.stage == "C4":
            return 0.31 if config.listwise_weight == 1.0 else 0.30  # 0.3 vs 1.0: 0.01 > spread
        return 0.30

    status, order = play(cold)
    assert status.spread == pytest.approx(0.006)
    c2 = next(r for r in status.reports if r.stage == "C2")
    assert c2.decision.startswith("the incumbent stays")  # 1.5% is below the 2% spread
    assert "C4-lw0p55" in order
    assert status.cold_mlp is not None and status.cold_mlp.config.listwise_weight == 1.0


def test_c5_trains_to_8_epochs_when_the_last_epoch_is_chosen() -> None:
    def rising(spec: RunSpec, point: int) -> float:
        if isinstance(spec.config, NeuralConfig) and spec.config.model == COLD_MLP:
            return 0.30 * (1.02 ** min(point, 6))  # better each epoch up to 6
        return 0.30

    status, order = play(rising)
    assert "C5-epochs8" in order
    assert status.cold_mlp is not None and status.cold_mlp.run == "C5-epochs8"
    assert status.cold_mlp.epoch == 6


def test_a_deeper_depth_is_trained_again_for_a_learned_arm() -> None:
    def lgb_best(spec: RunSpec, point: int) -> float:
        del point
        if spec.name == f"final-{LIGHTGBM}":
            return 0.40
        if spec.name == "L7-final":
            return 0.40
        return 0.30

    costs = {R6_ORDER: 0.001, RRF: 0.002, LINEAR: 0.01, LIGHTGBM: 0.05, COLD_MLP: 0.04}
    status, order = play(lgb_best, costs)
    assert status.arm == LIGHTGBM
    # The final scoring's four depths are equal, so the shallowest (800) is chosen and the arm
    # is trained again at 800.
    assert status.depth == 800 and "depth800-lightgbm" in order
    config = status.named["depth800-lightgbm"].config
    assert isinstance(config, LgbConfig) and config.depth == 800


def test_a_job_may_start_only_a_runnable_run() -> None:
    status = resolve(settings(), RULE, ({}, set()), STORED, ArmsInputs({}, BASELINES))
    assert status.runnable_run("L1-lr0p1").name == "L1-lr0p1"
    with pytest.raises(ValueError, match="not a run the search can start now"):
        status.runnable_run("L2-g1")


def test_a_run_named_twice_with_two_configurations_is_refused() -> None:
    from hmrec.preranking.search_plan import Book

    book = Book(settings(), RULE, {}, set())
    first = RunSpec("x", "L1", DrawConfig("D1", 320))
    book.ready([first])
    with pytest.raises(ValueError, match="named twice"):
        book.ready([replace(first, config=DrawConfig("D2", 320))])


def test_the_gate_after_c1_stops_the_cold_mlp_and_not_lightgbm() -> None:
    status, order = play(flat, after_c1=WAIT)
    assert {"C1-seed42", "C1-seed43", "C1-seed44"} <= set(order)
    assert not any(name.startswith(("C2", "C3", "C4", "C5")) for name in order)
    # LightGBM goes on to its final scoring; the arms wait for the COLD-MLP's final.
    assert "L7-final" in order and "final-lightgbm" in order and "final-cold_mlp" not in order
    assert status.arm is None and status.spread == 0.0
    c2 = next(report for report in status.reports if report.stage == "C2")
    assert "wait for the user's decision" in c2.decision


def test_c1_runs_as_one_job_per_target_week() -> None:
    def groups_kept(spec: RunSpec, point: int) -> float:
        del spec, point
        return 0.30

    search = settings(WAIT)
    results: dict[str, RunResult] = {}
    done: set[str] = set()
    status = resolve(search, RULE, (results, done), STORED, ArmsInputs({}, BASELINES))
    while not any(run.stage == "C1" for run in status.runnable):
        for spec in status.runnable:
            results[spec.name] = result_of(spec, groups_kept, (1500,))
            done.add(spec.name)
        status = resolve(search, RULE, (results, done), STORED, ArmsInputs({}, BASELINES))
    runs, target = status.group_runs("C1-F2", list(search.targets))
    assert target == "F2" and [run.name for run in runs] == ["C1-seed42", "C1-seed43", "C1-seed44"]
    with pytest.raises(ValueError, match="not a group job"):
        status.group_runs("C1-V1", list(search.targets))
    with pytest.raises(ValueError, match="not a group job"):
        status.group_runs("C2-F1", list(search.targets))


def test_runs_after_l1_are_read_once_at_their_trees() -> None:
    _, order = play(flat)
    status, _ = play(flat)
    for name, spec in status.named.items():
        config = spec.config
        if isinstance(config, LgbConfig) and spec.stage in ("L2", "L3", "L4", "L5", "L6"):
            assert config.read_every == config.num_trees, name
    l7 = status.named["L7-final"].config
    assert isinstance(l7, LgbConfig) and l7.read_every < l7.num_trees  # its curve, read finely
    assert order


def test_c1s_default_is_the_final_and_the_arms_and_depth_follow() -> None:
    costs = {R6_ORDER: 0.001, RRF: 0.002, LIGHTGBM: 0.01, LINEAR: 0.05, COLD_MLP: 0.06}

    def lgb_best(spec: RunSpec, point: int) -> float:
        del point
        return 0.31 if spec.arm == LIGHTGBM else 0.30

    status, order = play(lgb_best, costs, after_c1=DEFAULT)
    assert not any(name.startswith(("C2", "C3", "C4", "C5")) for name in order)
    assert status.cold_mlp is not None and status.cold_mlp.run == "C1-seed42"
    assert "final-cold_mlp" in order and status.arm == LIGHTGBM
    # The added runs are run and reported, and select nothing.
    assert {"added-A", "added-B"} <= set(order)
    added = next(report for report in status.reports if report.stage == "added")
    assert "nothing is selected" in added.decision and len(added.notes) == 2
    assert status.lightgbm is not None and status.lightgbm.run == "L7-final"
    # The depth: all equal, the shallowest; trained again, and both numbers noted.
    assert status.depth == 800 and "depth800-lightgbm" in order
    depth = next(report for report in status.reports if report.stage == "depth")
    assert any(note.startswith("trained again at 800") for note in depth.notes)
