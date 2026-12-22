"""The limits of the score sources' signals: the formula, the file, the judging (v2-s6-m3, part D).

The history of eight weeks used here is 9, 11, 9, 11, 9, 11, 9, 11: its mean is 10 and its sample
standard deviation is sqrt(8 / 7) = 1.069045, so 4 of them are 4.276180.
"""

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from hmrec.paths import ProjectPaths, get_paths
from hmrec.tick_v2.monitoring import NOTHING
from hmrec.tick_v2.score_limits import (
    DEFINITIONS_FILE,
    Limits,
    document,
    judged_values,
    limit_of,
    limits_path,
    raised_by,
    read_limits,
    write_limits,
)
from hmrec.tick_v2.score_sources import read_definitions

DEFINITIONS = read_definitions(get_paths())
WEEKS = ("F1", "F2", "F3", "F4", "V1", "V2", "V3", "V4")
EIGHT = tuple(zip(WEEKS, (9.0, 11.0) * 4, strict=True))
REACH = 4 * math.sqrt(8 / 7)


def test_the_limit_is_four_deviations_on_the_side_that_means_worse() -> None:
    loss = limit_of("update_loss:r12", EIGHT, DEFINITIONS)
    assert (loss.mean, loss.weeks) == (10.0, WEEKS)
    assert loss.deviation == pytest.approx(1.069045, abs=1e-6)
    assert loss.lower is None and loss.upper == pytest.approx(10 + REACH)
    cosine = limit_of("item_cosine:r6", EIGHT, DEFINITIONS)
    assert cosine.upper is None and cosine.lower == pytest.approx(10 - REACH)
    norm = limit_of("item_norm:r5", EIGHT, DEFINITIONS)
    assert (norm.lower, norm.upper) == (pytest.approx(10 - REACH), pytest.approx(10 + REACH))


def test_a_psis_limit_is_at_least_a_tenth() -> None:
    small = [(week, 0.01) for week in WEEKS]
    assert limit_of("psi:seq_dot", small, DEFINITIONS).upper == 0.1
    assert limit_of("psi:seq_dot", EIGHT, DEFINITIONS).upper == pytest.approx(10 + REACH)
    # Only a PSI has a least limit.
    assert limit_of("update_loss:r6", small, DEFINITIONS).upper == pytest.approx(0.01)


def test_fewer_than_eight_weeks_have_no_limit() -> None:
    seven = limit_of("update_loss:r12", EIGHT[:7], DEFINITIONS)
    assert (seven.lower, seven.upper) == (None, None)
    assert seven.values == (9.0, 11.0, 9.0, 11.0, 9.0, 11.0, 9.0)
    assert raised_by(1000.0, seven) == NOTHING
    for history in ([], [("F1", float("nan"))]):
        with pytest.raises(ValueError, match="not finite"):
            limit_of("update_loss:r12", history, DEFINITIONS)


def test_what_a_value_raises() -> None:
    norm = limit_of("item_norm:r5", EIGHT, DEFINITIONS)
    assert raised_by(10 + REACH - 1e-6, norm) == NOTHING == raised_by(10 - REACH + 1e-6, norm)
    assert raised_by(14.3, norm).startswith("flag: above 14.2762")
    assert raised_by(5.7, norm).startswith("flag: below 5.72382")
    assert raised_by(float("nan"), norm) == "flag: not a number"


def made_limits() -> Limits:
    """Limits of two signals, the PSI's bins of one column and one strength."""
    signals = {name: limit_of(name, EIGHT, DEFINITIONS) for name in ("item_norm:r5", "psi:tt_dot")}
    signals["update_loss:r6"] = limit_of("update_loss:r6", EIGHT[:7], DEFINITIONS)
    return Limits(signals, {"tt_dot": (0.25, 0.5)}, {"tt_dot": np.array([3, 2, 1, 4])}, "T3",
                  {"tt_dot": (("V3", 0.31), ("V4", 0.32))})  # fmt: skip


def test_a_ticks_values_are_judged_by_the_fixed_limits() -> None:
    values = {"item_norm:r5": 20.0, "psi:tt_dot": 20.0, "update_loss:r6": 99.0,
              "gain:prerank:tt_dot": 0.2}  # fmt: skip
    signals = {signal.name: signal for signal in judged_values(values, made_limits())}
    norm = signals["item_norm:r5"]
    # The row holds the whole fixed history and its mean, not the mean of the last 4 weeks.
    assert norm.raised.startswith("flag: above") and norm.mean == 10.0 and len(norm.history) == 8
    assert norm.source == DEFINITIONS_FILE and norm.layer == "same week"
    # Seven weeks: recorded with their history. No limits at all (a gain): recorded.
    assert signals["update_loss:r6"].raised == NOTHING
    assert len(signals["update_loss:r6"].history) == 7
    assert signals["gain:prerank:tt_dot"].history == ()
    # Another population (a first tick over every customer): recorded, not judged.
    recorded = {signal.name: signal.raised
                for signal in judged_values(values, made_limits(), ["psi:tt_dot"])}  # fmt: skip
    assert recorded["psi:tt_dot"] == NOTHING and recorded["item_norm:r5"].startswith("flag")


def project_of(tmp_path: Path) -> ProjectPaths:
    """A project root of its own with the committed definitions."""
    real = get_paths()
    paths = replace(real, project_root=tmp_path)
    paths.score_sources_config_file.parent.mkdir(parents=True)
    paths.score_sources_config_file.write_bytes(real.score_sources_config_file.read_bytes())
    return paths


def test_the_file_is_written_once_and_read_back(tmp_path: Path) -> None:
    project = project_of(tmp_path)
    with pytest.raises(FileNotFoundError, match="before a tick starts"):
        read_limits(project, DEFINITIONS)
    table = tmp_path / "results" / "history.csv"
    table.parent.mkdir()
    table.write_text("signal,week,value\n", encoding="utf-8")
    limits = made_limits()
    content = document(limits, tmp_path, [table])
    assert content["history_tables"][0]["path"] == "results/history.csv"
    path = limits_path(project, DEFINITIONS)
    assert path == tmp_path / "configs" / "v2" / "score_source_limits.yaml"
    write_limits(path, content)
    read = read_limits(project, DEFINITIONS)
    assert dict(read.signals) == dict(limits.signals)
    assert dict(read.edges) == dict(limits.edges) and dict(read.strength) == dict(limits.strength)
    assert read.reference["tt_dot"].tolist() == [3, 2, 1, 4] and read.reference_week == "T3"
    with pytest.raises(FileExistsError):
        write_limits(path, content)


def test_limits_of_other_definitions_are_refused(tmp_path: Path) -> None:
    project = project_of(tmp_path)
    write_limits(limits_path(project, DEFINITIONS), document(made_limits(), tmp_path, []))
    with project.score_sources_config_file.open("a", encoding="utf-8") as handle:
        handle.write("# changed after the limits were computed\n")
    with pytest.raises(ValueError, match="under other definitions"):
        read_limits(project, DEFINITIONS)
