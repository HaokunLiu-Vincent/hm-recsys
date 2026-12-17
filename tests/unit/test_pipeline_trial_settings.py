"""The settings of the orchestrator's trial (configs/v2/orchestrator_trial.yaml; v2-s6-m0)."""

from typing import Any

import pytest
import yaml

from hmrec.paths import get_paths
from hmrec.pipeline_trial.settings import (
    TASK_NAMES,
    load_trial_settings,
    parse_trial_settings,
)


def raw_config() -> dict[str, Any]:
    return yaml.safe_load(get_paths().orchestrator_trial_config_file.read_text(encoding="utf-8"))


def test_the_committed_config_is_final_and_complete() -> None:
    settings = load_trial_settings(get_paths().orchestrator_trial_config_file)
    assert settings.milestone == "v2-s6-m0"
    assert settings.pipeline == "trial"
    assert tuple(settings.tasks) == TASK_NAMES
    assert settings.loop_items == ("item-1", "item-2", "item-3", "item-4")
    assert settings.parallelism == 3
    assert settings.hold_seconds == 90
    assert settings.permission_rounds_before_asking == 3
    assert settings.cap_usd == 1.5
    assert dict(settings.states) == {
        "hand": "scratch/s6m0-trial-hand",
        "schedule": "scratch/s6m0-trial-schedule",
    }


def test_the_graph_holds_at_most_three_c4_tasks_at_once() -> None:
    # The loop's 3 items run before decide; fail waits for decide, so it never runs beside
    # the loop (3 jobs of c4-highcpu-16 is the region's quota, configs/v2/runtime.yaml).
    settings = load_trial_settings(get_paths().orchestrator_trial_config_file)
    assert settings.tasks["fail"].after == ("decide",)
    assert settings.tasks["decide"].after == ("gpu", "item")
    assert settings.tasks["after-failure"].ignore_upstream_failure is True
    assert settings.tasks["item"].loop == "items"
    assert settings.tasks["branch-a"].condition == "a"
    assert settings.tasks["branch-b"].condition == "b"


def test_a_draft_config_is_refused() -> None:
    raw = raw_config()
    raw["status"] = "draft"
    with pytest.raises(ValueError, match="final config"):
        parse_trial_settings(raw)


def test_a_state_outside_scratch_is_refused() -> None:
    raw = raw_config()
    raw["states"]["hand"] = "states/s6m0-trial-hand"
    with pytest.raises(ValueError, match="below scratch"):
        parse_trial_settings(raw)


def test_an_unknown_task_a_missing_task_and_an_unknown_dependency_are_refused() -> None:
    raw = raw_config()
    raw["tasks"]["extra"] = {"machine": "cpu", "timeout_minutes": 15, "minutes": 1}
    with pytest.raises(ValueError, match="no task 'extra'"):
        parse_trial_settings(raw)
    raw = raw_config()
    del raw["tasks"]["gpu"]
    with pytest.raises(ValueError, match="missing"):
        parse_trial_settings(raw)
    raw = raw_config()
    raw["tasks"]["fail"]["after"] = ["nothing"]
    with pytest.raises(ValueError, match="unknown tasks"):
        parse_trial_settings(raw)


def test_an_unknown_machine_and_a_bad_condition_are_refused() -> None:
    raw = raw_config()
    raw["tasks"]["cpu"]["machine"] = "tpu"
    with pytest.raises(ValueError, match="unknown machine"):
        parse_trial_settings(raw)
    raw = raw_config()
    raw["tasks"]["branch-a"]["condition"] = "c"
    with pytest.raises(ValueError, match="condition"):
        parse_trial_settings(raw)


def test_another_milestone_is_refused() -> None:
    raw = raw_config()
    raw["milestone"] = "v2-s6-m1"
    with pytest.raises(ValueError, match="milestone"):
        parse_trial_settings(raw)
