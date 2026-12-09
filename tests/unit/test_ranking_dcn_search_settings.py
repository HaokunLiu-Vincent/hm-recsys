"""Tests for phase B's settings, rules and walk (v2-s4-m2; hmrec.ranking.dcn_search_*).

The committed config is loaded and its checks are tried on broken copies; the rules are tried on
hand-made means; the walk runs over a made-up book whose values are chosen so that every group
and rule D4 are exercised (the expected decisions are worked out in the comments).
"""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from hmrec.config import SelectionRule, load_selection_rule
from hmrec.paths import get_paths
from hmrec.preranking.search_rule import Value
from hmrec.ranking.dcn_search_plan import candidate_config, resolve
from hmrec.ranking.dcn_search_records import SearchBook, training_run
from hmrec.ranking.dcn_search_rule import (
    EpochsCandidate,
    Tried,
    beats_by_rule,
    d4_choice,
    epochs_choice,
)
from hmrec.ranking.dcn_search_settings import DcnConfig, load_dcn_search_settings

PROJECT = get_paths()
RULE = load_selection_rule(PROJECT.selection_rule_file)
TARGETS = ("V1", "V2", "V3", "V4")
REF = (0.030, 0.031, 0.034, 0.036)


def settings():
    """The committed config."""
    return load_dcn_search_settings(PROJECT.ranking_dcn_search_file, PROJECT.project_root, RULE)


def test_the_committed_config() -> None:
    loaded = settings()
    assert len(loaded.parts) == 18 and len(loaded.candidates) == 7
    assert loaded.base_config() == DcnConfig(5, 0.001, 3, False, False)
    assert loaded.item_id.width == 16 and loaded.item_id.min_rows == 20
    assert loaded.item_id.dropout == 0.1 and loaded.history_length == 20
    assert loaded.parts["a3-unit"].seeds == (42,) and loaded.parts["a3-V1"].seeds == (43, 44)
    assert loaded.parts["blends"].candidates == () and loaded.cap_usd == 11.0


def broken_copy(tmp_path: Path, change: dict) -> Path:
    """A copy of the committed config with one change."""
    raw = yaml.safe_load(PROJECT.ranking_dcn_search_file.read_text(encoding="utf-8"))
    for key, value in change.items():
        raw[key] = value
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def test_the_configs_checks(tmp_path: Path) -> None:
    wrong_sha = {"phase_a": {"config": "configs/v2/ranking_dcnv2.yaml", "sha256": "0" * 64}}
    with pytest.raises(ValueError, match="sha256"):
        load_dcn_search_settings(broken_copy(tmp_path, wrong_sha), PROJECT.project_root, RULE)
    other = SelectionRule(**{**RULE.__dict__, "min_relative_improvement": 0.02})
    with pytest.raises(ValueError, match="selection_rule"):
        load_dcn_search_settings(PROJECT.ranking_dcn_search_file, PROJECT.project_root, other)
    with pytest.raises(ValueError, match="needs item_id"):
        DcnConfig(5, 0.001, 3, False, False).with_change({"attention": True})
    with pytest.raises(ValueError, match="phase B changes only"):
        DcnConfig(5, 0.001, 3, False, False).with_change({"dropout": 0.2})


def value(name: str, weeks: tuple[float, ...]) -> Value:
    """A value whose pooled is the weekly mean (equal queries a week)."""
    return Value(name, sum(weeks) / len(weeks), weeks)


def scaled(weeks: tuple[float, ...], factors: tuple[float, ...]) -> tuple[float, ...]:
    """The weeks times the factors."""
    return tuple(w * f for w, f in zip(weeks, factors, strict=True))


def test_b1s_rule() -> None:
    incumbent = value("ref", REF)
    lower = EpochsCandidate(value("e1", scaled(REF, (0.99,) * 4)), 1)
    near = EpochsCandidate(value("e1", scaled(REF, (1.005,) * 4)), 1)
    high = EpochsCandidate(value("e3", scaled(REF, (1.01,) * 4)), 3)
    far = EpochsCandidate(value("e3", scaled(REF, (1.03,) * 4)), 3)
    assert epochs_choice(incumbent, [lower], 0.01) is None  # below the incumbent: not adopted
    assert epochs_choice(incumbent, [lower, high], 0.01) == high
    # Both adopted, within 1% of each other (0.5% apart): the fewer epochs win.
    assert epochs_choice(incumbent, [near, high], 0.01) == near
    # Both adopted, 2.5% apart: the higher mean wins.
    assert epochs_choice(incumbent, [near, far], 0.01) == far
    # Equal to the incumbent is "not below": adopted.
    assert epochs_choice(incumbent, [EpochsCandidate(value("e1", REF), 1)], 0.01) is not None


def test_the_rule_on_the_means_and_rule_d4() -> None:
    incumbent = value("I", REF)
    b2 = value("B2", scaled(REF, (1.02,) * 4))
    a1 = value("A1", scaled(REF, (1.005,) * 4))
    a2 = value("A2", scaled(REF, (1.016, 1.016, 1.016, 0.999)))
    winner, checks = beats_by_rule(incumbent, [b2, a1, a2], RULE, 0.01)
    # B2 (+2.0%) and A2 (+1.2%, 3 weeks) pass; A2 is within 1% of B2: the first listed, B2, wins.
    assert winner == b2 and [check.beats for check in checks] == [True, False, True]
    assert beats_by_rule(incumbent, [a1], RULE, 0.01)[0] == incumbent
    tried = [
        Tried("learning_rate", "B2", b2, incumbent, True),
        Tried("cross_layers", "A1", value("A1", scaled(REF, (1.01, 1.01, 0.99, 0.99))),
              incumbent, False),
        Tried("item_id", "A2", a2, incumbent, False),
    ]  # fmt: skip
    # B2 was adopted; A1 is above in 2 weeks only; A2 is above in 3 and not adopted.
    assert list(d4_choice(tried, 3)) == ["item_id"]


def put(book: SearchBook, run: str, point: int, weeks: tuple[float, ...]) -> None:
    """Sums of a run at a point: 1,000 queries a week."""
    for target, week in zip(TARGETS, weeks, strict=True):
        book.sums[(run, target, point, "all")] = (1000, week * 1000)


def put_candidate(book: SearchBook, name: str, point: int, weeks: tuple[float, ...]) -> None:
    """The same values for every seed of a candidate."""
    for seed in (42, 43, 44):
        put(book, training_run(name, seed), point, weeks)


def finish(book: SearchBook, prefix: str) -> None:
    """Mark the parts whose name starts with the prefix as finished."""
    book.search_parts |= {name for name in settings().parts if name.startswith(prefix)}


def test_the_walk_and_its_decisions() -> None:
    loaded = settings()
    book = SearchBook()
    for seed in (42, 43, 44):
        put(book, f"ref-seed{seed}", 5, REF)
    status = resolve(loaded, book, RULE)
    assert status.group == "b1" and status.runnable == ("b1-V1", "b1-V2", "b1-V3", "b1-V4")
    # B1: 1 epoch is below; 3 epochs is 0.5% above (adopted, not below the incumbent).
    put_candidate(book, "B1-e1", 1, scaled(REF, (0.99,) * 4))
    put_candidate(book, "B1-e3", 3, scaled(REF, (1.005,) * 4))
    finish(book, "b1-")
    status = resolve(loaded, book, RULE)
    assert status.group == "middle" and status.decisions.after_b1 is not None
    assert status.decisions.after_b1.name == "B1-e3"
    after_b1 = status.decisions.after_b1.config
    assert candidate_config(loaded, status.decisions, "A2-id") == replace(after_b1, item_id=True)
    # Middle, at 3 epochs: B2 +2% everywhere, A1 above in two weeks only, A2 +1.6% in three
    # weeks. B2 and A2 pass, are about equal (A2 0.5% below B2), and B2 is listed first: B2
    # becomes the incumbent. A1 is not above in 3 weeks, so rule D4 never takes it.
    base = scaled(REF, (1.005,) * 4)
    put_candidate(book, "B2-lr0p0005", 3, scaled(base, (1.02,) * 4))
    put_candidate(book, "A1-deep", 3, scaled(base, (1.005, 1.005, 0.99, 0.99)))
    put_candidate(book, "A2-id", 3, scaled(base, (1.0213, 1.0213, 1.0213, 0.999)))
    finish(book, "b2-a1-a2-")
    status = resolve(loaded, book, RULE)
    assert status.runnable == ("a3-unit",)
    assert status.decisions.after_middle is not None
    assert status.decisions.after_middle.name == "B2-lr0p0005"
    finish(book, "a3-unit")
    assert resolve(loaded, book, RULE).runnable == ("a3-V1", "a3-V2", "a3-V3", "a3-V4")
    # A3 (A2's configuration plus the attention: 3 epochs, the rate 0.001) is 0.2% above B2 in
    # all weeks: it does not pass, but is above in 4 weeks; rule D4 takes the ID (A2) and the
    # attention (A3): C is B2's configuration with the ID and the attention.
    put_candidate(book, "A3-attention", 3, scaled(base, (1.022,) * 4))
    finish(book, "a3-")
    status = resolve(loaded, book, RULE)
    a3 = candidate_config(loaded, status.decisions, "A3-attention")
    assert a3 == DcnConfig(3, 0.001, 3, True, True)
    assert status.decisions.c_config == DcnConfig(3, 0.0005, 3, True, True)
    assert status.runnable == ("c-V1", "c-V2", "c-V3", "c-V4")
    stages = [row["stage"] for row in status.decisions.rows]
    assert stages == ["B1", "B1", "B2", "A1", "A2", "A3", "A3 vs A2"]
    # C passes against B2 (+1.5% everywhere): it is the selected configuration.
    put_candidate(book, "C-combined", 3, scaled(base, (1.02 * 1.015,) * 4))
    finish(book, "c-")
    status = resolve(loaded, book, RULE)
    assert status.runnable == ("blends",)
    assert status.decisions.final is not None and status.decisions.final.name == "C-combined"
    assert json.loads(status.decisions.rows[-1]["config"])["learning_rate"] == 0.0005
    finish(book, "blends")
    assert resolve(loaded, book, RULE).is_finished


def test_c_is_not_run_when_it_would_repeat_a3() -> None:
    loaded = settings()
    book = SearchBook()
    for seed in (42, 43, 44):
        put(book, f"ref-seed{seed}", 5, REF)
    put_candidate(book, "B1-e1", 1, scaled(REF, (0.99,) * 4))
    put_candidate(book, "B1-e3", 3, scaled(REF, (0.99,) * 4))
    # Nothing of B1 is adopted (both below): the incumbent keeps its 5 epochs. A2 passes and is
    # adopted; A3 is above A2 in 3 weeks without passing: D4's only value is the attention, and
    # A2 with the attention is A3's own configuration: C is not run.
    put_candidate(book, "B2-lr0p0005", 5, scaled(REF, (0.99,) * 4))
    put_candidate(book, "A1-deep", 5, scaled(REF, (0.98,) * 4))
    put_candidate(book, "A2-id", 5, scaled(REF, (1.02,) * 4))
    put_candidate(book, "A3-attention", 5, scaled(REF, (1.021, 1.021, 1.021, 1.019)))
    finish(book, "b1-")
    finish(book, "b2-a1-a2-")
    finish(book, "a3-")
    status = resolve(loaded, book, RULE)
    assert status.decisions.after_a3 is not None and status.decisions.after_a3.name == "A2-id"
    assert status.decisions.c_config is None and "already trained" in status.decisions.c_detail
    assert status.runnable == ("blends",)
    assert status.decisions.final is not None and status.decisions.final.name == "A2-id"
