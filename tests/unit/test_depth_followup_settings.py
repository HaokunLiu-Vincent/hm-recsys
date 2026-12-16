"""The settings and the walk of v2-s5-m3 (hmrec.depth_followup.settings, .plan; §5.16).

The real configs/v2/depth_followup.yaml loads and passes every check; each refusal is shown on a
copy of its raw form with one value changed. The walk starts with the control check alone, opens
the runs at 1,500 only after c-compare, and the T evaluation only after the V evaluation.
"""

import copy
from typing import Any

import pytest
import yaml

from hmrec.data.folds import FoldManifest, load_fold_manifest
from hmrec.depth_followup.plan import require_runnable, resolve
from hmrec.depth_followup.settings import (
    DepthSettings,
    check_arm,
    check_parts,
    check_states,
    check_windows,
    load_depth_settings,
    parse_settings,
)
from hmrec.paths import get_paths

CONTROL: tuple[str, ...] = ("c-week-V4", "c-prerank-V4", "c-wide-V4", "c-lgb-V4", "c-compare")


def manifest() -> FoldManifest:
    return load_fold_manifest(get_paths().fold_manifest_file)


def raw() -> dict[str, Any]:
    return yaml.safe_load(get_paths().depth_followup_config_file.read_text(encoding="utf-8"))


def settings() -> DepthSettings:
    paths = get_paths()
    return load_depth_settings(paths.depth_followup_config_file, manifest(), paths.project_root)


def test_the_real_config_loads_with_the_design() -> None:
    loaded = settings()
    assert (loaded.depth, loaded.control_depth, loaded.cap_usd) == (1500, 800, 10.0)
    assert loaded.seeds == {"V": (42, 43, 44), "T": (42,)}
    assert (loaded.train_trees, loaded.read_trees) == (1000, 600)
    assert loaded.windows["V1"] == ("F1", "F2", "F3", "F4")
    assert loaded.windows["T4"] == ("V4", "T1", "T2", "T3")
    assert len(loaded.parts) == 40
    assert all(loaded.part(name).depth == 800 for name in CONTROL)
    assert loaded.part("lgb-V1").depth == 1500
    assert loaded.control.v_pooled == {42: 0.034208, 43: 0.034068, 44: 0.034043}
    assert loaded.control.t_pooled == {42: 0.040898}
    assert loaded.seeds_of("T3") == (42,) and loaded.seeds_of("V3") == (42, 43, 44)


def test_a_window_that_is_not_the_four_weeks_before_its_target_is_refused() -> None:
    changed = raw()
    changed["windows"]["V2"] = ["F1", "F2", "F3", "F4"]
    with pytest.raises(ValueError, match="four weeks before"):
        check_windows(parse_settings(changed), manifest())


def test_the_last_t_week_in_a_window_is_refused() -> None:
    changed = raw()
    changed["targets"]["T"] = ["T1", "T2", "T3"]
    with pytest.raises(ValueError):
        check_windows(parse_settings(changed), manifest())


def test_a_run_at_1500_that_does_not_wait_for_the_control_check_is_refused() -> None:
    changed = raw()
    changed["parts"]["week-V1"]["after"] = []
    with pytest.raises(ValueError, match="after c-compare"):
        check_parts(parse_settings(changed))


def test_a_control_part_at_another_depth_is_refused() -> None:
    changed = raw()
    changed["parts"]["c-lgb-V4"]["depth"] = 1500
    with pytest.raises(ValueError, match="control part"):
        check_parts(parse_settings(changed))


def test_the_t_evaluation_before_the_v_evaluation_is_refused() -> None:
    changed = raw()
    changed["parts"]["eval-T"]["after"] = ["lgb-T1", "lgb-T2", "lgb-T3", "lgb-T4"]
    with pytest.raises(ValueError, match="eval-V"):
        check_parts(parse_settings(changed))


def test_another_seed_on_t_is_refused() -> None:
    changed = copy.deepcopy(raw())
    changed["arm"]["ranker"]["seeds"]["T"] = [43]
    with pytest.raises(ValueError, match="seeds"):
        check_arm(parse_settings(changed))


def test_the_control_state_is_a_state_root_next_to_m3s() -> None:
    assert settings().control_state == "states/s5m3-depth-control-2"
    for bad in (
        "states/s5m3-depth/control",
        "states/s5m3-depth",
        "scratch/s5m3-depth-control",
        "states/s4m0-ranking",
    ):
        changed = raw()
        changed["control_check"]["state"] = bad
        with pytest.raises(ValueError):
            check_states(parse_settings(changed))


def test_a_changed_lock_is_refused(tmp_path: Any) -> None:
    changed = raw()
    changed["locks"][0]["sha256"] = "0" * 64
    path = tmp_path / "depth_followup.yaml"
    path.write_text(yaml.safe_dump(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="sha256"):
        load_depth_settings(path, manifest(), get_paths().project_root)


def test_the_walk_starts_with_the_control_check_and_evaluates_v_before_t() -> None:
    loaded = settings()
    assert resolve(loaded, set()).runnable == ("c-week-V4",)
    with pytest.raises(ValueError, match="not runnable"):
        require_runnable(resolve(loaded, set()), "week-V1")
    four: set[str] = set(CONTROL[:-1])
    assert resolve(loaded, four).runnable == ("c-compare",)
    first_wave = resolve(loaded, set(CONTROL)).runnable
    assert first_wave == ("panels-F", "week-V1", "week-V2", "week-V3", "week-V4", "week-T1",
                          "week-T2", "week-T3", "week-T4")  # fmt: skip
    everything_but_evaluations = set(loaded.parts) - {"eval-V", "eval-T"}
    assert resolve(loaded, everything_but_evaluations).runnable == ("eval-V",)
    assert resolve(loaded, everything_but_evaluations | {"eval-V"}).runnable == ("eval-T",)
