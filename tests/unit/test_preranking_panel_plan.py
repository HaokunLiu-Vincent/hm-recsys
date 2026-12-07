"""hmrec.preranking.panel_plan and panel_settings: the steps of v2-s3-m2 (torch-free).

The results are built from sums rows by hand (preranking_panel_fake, its docstring gives the
numbers), with the real configs (configs/v2/prerank_panels.yaml, preranking_search.yaml,
selection_rule.yaml).
"""

from dataclasses import replace

import pytest
from preranking_panel_fake import FINAL, PANEL, SEARCH, SOURCE, WEEKS, final_rows, inputs, sums_rows

from hmrec.preranking.panel_plan import (
    DEPTH_STAGE,
    PANELS_STAGE,
    LockedModel,
    Slices,
    pooled_slices,
    resolve,
)
from hmrec.preranking.panel_settings import source_run
from hmrec.preranking.search_plan import FinalConfig, LgbConfig


def test_the_settings_name_run_a_at_50_trees_on_m1s_state() -> None:
    assert (PANEL.source, PANEL.trees, PANEL.state) == ("added-A", 50, SEARCH.state)
    assert PANEL.depth_run(800) == "m2-depth800-A"
    with pytest.raises(ValueError, match="reading point"):
        source_run(replace(PANEL, trees=60), SEARCH)


def test_the_slices_and_their_gates() -> None:
    slices = pooled_slices(sums_rows("x", 800, 0.3), WEEKS, (PANEL.trees, 800, 300))
    assert slices == Slices(0.3, 0.5, 0.3, 0.5, 0.3, 0.5)  # 3.0 / 10 queries, 5.0 / 10
    assert slices.retention == pytest.approx(0.6) and slices.new_ratio == pytest.approx(1.0)
    assert slices.failed_gates(0.8) == []
    low = pooled_slices(sums_rows("x", 800, 0.3, 20), WEEKS, (PANEL.trees, 800, 300))
    assert low.failed_gates(0.8) == ["new-article 0.6667"]


def test_first_the_scoring_of_the_chosen_run() -> None:
    status = resolve(inputs({}))
    (run,) = status.runnable
    assert run.name == FINAL and run.config == FinalConfig("lightgbm", SOURCE, 50)
    assert status.choice.num_trees == 50 and status.choice.read_every == 50
    assert status.choice.groups == ("base", "g1", "g2", "g3", "g4")
    assert status.depth is None and status.model is None


def test_the_shallowest_depth_then_the_retraining_then_the_panels() -> None:
    # 800 < 1,000 < 1,200 < 1,500 by less than 1% each: no deeper depth beats 800.
    rows = {FINAL: final_rows((0.300, 0.301, 0.302, 0.3029))}
    status = resolve(inputs(rows))
    assert status.depth == 800 and status.model is None and not status.stopped
    assert status.depth_checks[0].candidate == "m2-final-A@50 at 1000"
    assert status.depth_checks[0].reference == "m2-final-A@50 at 800"
    (retrain,) = status.runnable
    assert retrain.name == "m2-depth800-A" and retrain.stage == DEPTH_STAGE
    assert isinstance(retrain.config, LgbConfig) and retrain.config.depth == 800
    rows["m2-depth800-A"] = sums_rows("m2-depth800-A", 800, 0.301)
    status = resolve(inputs(rows))
    assert status.model == LockedModel("m2-depth800-A", 50, 800) and not status.runnable
    status = resolve(inputs(rows, LockedModel("m2-depth800-A", 50, 800)))
    (panels,) = status.runnable
    assert panels.name == PANEL.panels_run and panels.stage == PANELS_STAGE
    with pytest.raises(ValueError, match="the lock names"):
        resolve(inputs(rows, LockedModel("m2-depth800-A", 50, 1000)))


def test_at_1500_the_chosen_runs_own_models_are_the_locks() -> None:
    rows = {FINAL: final_rows((0.300, 0.300, 0.300, 0.310))}  # 1,500 beats each by 3.3%
    status = resolve(inputs(rows))
    assert status.depth == 1500 and status.model == LockedModel(SOURCE, 50, 1500)
    assert not status.runnable


def test_a_failed_gate_stops_m2() -> None:
    status = resolve(inputs({FINAL: final_rows((0.300, 0.301, 0.302, 0.3029), new_hits=20)}))
    assert status.depth == 800 and "new-article" in status.stopped
    assert not status.runnable and status.model is None
    rows = {FINAL: final_rows((0.300, 0.301, 0.302, 0.3029)),
            "m2-depth800-A": sums_rows("m2-depth800-A", 800, 0.301, new_hits=20)}  # fmt: skip
    status = resolve(inputs(rows))
    assert "m2-depth800-A" in status.stopped and status.model is None
