"""configs/v2/r12_repeats.yaml and the checks of its loader (v2-s6-m3, part C3)."""

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml
from tick_v2_example import MANIFEST, PROJECT

from hmrec.kept_weeks.repeats_settings import (
    AS_TODAY,
    CONTROL_CHECK,
    DETERMINISTIC,
    load_repeat_settings,
)

CONFIG = PROJECT.r12_repeats_config_file
RAW: dict[str, Any] = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def written(tmp_path: Path, raw: dict[str, Any]) -> Path:
    """The config with a changed field, as a file."""
    path = tmp_path / "r12_repeats.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def test_the_committed_config_is_the_users_measurement() -> None:
    settings = load_repeat_settings(CONFIG, MANIFEST)
    assert (settings.week, settings.update_week, settings.control) == ("V4", "V3", "kept")
    # "three times as today, and twice under the deterministic setting"
    assert settings.updated(AS_TODAY) == ("today1", "today2", "today3")
    assert settings.updated(DETERMINISTIC) == ("det1", "det2")
    # "for each of the four new checkpoints"
    with_week = [name for name, variant in settings.variants.items() if variant.has_week]
    assert with_week == ["kept", "today1", "today2", "today3", "det1"]
    # Decision 4: at most 3 times the time, at most 0.5% below; the control within 1.0e-9.
    assert (settings.decision.max_time_ratio, settings.decision.max_relative_loss) == (3.0, 0.005)
    assert (settings.decision.order, settings.sum_relative) == ("blend", 1.0e-9)


def test_the_seed_noise_is_the_ranker_locks() -> None:
    lock = yaml.safe_load((PROJECT.project_root / "configs/v2/rank.lock.yaml").read_text())
    noise = lock["measured"]["lightgbm"]["spread"]["relative"]
    assert load_repeat_settings(CONFIG, MANIFEST).seed_noise == noise


def test_every_part_after_the_control_waits_for_its_check() -> None:
    settings = load_repeat_settings(CONFIG, MANIFEST)
    for name in ("updates", "weeks-a", "weeks-b", "dcn", "evaluate"):
        assert CONTROL_CHECK in settings.waits_for(name)
    assert settings.waits_for("control-week") == set()


def test_a_variant_has_a_state_of_its_own() -> None:
    settings = load_repeat_settings(CONFIG, MANIFEST)
    states = [settings.variant_state(name) for name in settings.variants]
    assert len(set(states)) == len(states) and settings.state not in states
    # A state root lies directly in states/ and its name has at most 41 characters.
    assert all(state.count("/") == 1 and len(state.split("/")[1]) <= 41 for state in states)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda raw: raw.update(week="T1", update_week="V4"), "a V week"),
        (lambda raw: raw.update(update_week="V2"), "does not predict"),
        (lambda raw: raw["variants"]["det2"].update(update="as_today"), "two deterministic"),
        (lambda raw: raw["variants"]["det1"].update(update="cudnn"), "the updates are"),
        (lambda raw: raw["variants"]["det1"].update(week=False), "needs its week"),
        (lambda raw: raw["parts"]["updates"].update(after=[]), "does not wait"),
        (lambda raw: raw["parts"]["dcn"].update(variants=["today9"]), "unknown variants"),
        (lambda raw: raw["parts"]["dcn"].update(device="mps"), "unknown variants"),
    ],
)
def test_a_config_that_breaks_a_rule_is_refused(tmp_path: Path, change: Any, message: str) -> None:
    raw = copy.deepcopy(RAW)
    change(raw)
    with pytest.raises(ValueError, match=message):
        load_repeat_settings(written(tmp_path, raw), MANIFEST)


def test_a_part_the_config_does_not_name_is_refused() -> None:
    with pytest.raises(ValueError, match="the parts are"):
        load_repeat_settings(CONFIG, MANIFEST).part("weeks-c")
