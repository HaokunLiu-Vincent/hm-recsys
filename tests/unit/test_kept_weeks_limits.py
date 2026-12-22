"""The score sources' limits from the committed history tables (v2-s6-m3, part D; decision 5).

A made-up project root holds the history job's tables with made-up values, written by the job's own
writer, and the two committed update tables of the searches. Every signal alternates between 9 and
11, so over n weeks its mean m and sample deviation s are easy to state:

    14 weeks (the update's signals)   m = 10, s = sqrt(14 / 13)
    10 weeks (the PSI)                m = 10, s = sqrt(10 / 9)
"""

import math
import shutil
import statistics
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml
from tick_v2_example import MANIFEST, PROJECT

from hmrec.kept_weeks.history_context import VALUE_TABLE_COLUMNS, value_rows, write_once
from hmrec.kept_weeks.history_settings import load_history_settings
from hmrec.kept_weeks.limits import HistoryTables, expected_signals, limit_lines, limits_from
from hmrec.kept_weeks.losses import LOG_COLUMNS, update_losses
from hmrec.tick_v2.recall_sums import VALUE_COLUMNS, value_row
from hmrec.tick_v2.score_limits import document, limits_path, read_limits, write_limits
from hmrec.tick_v2.score_signals import HISTOGRAM_COLUMNS, histogram_rows
from hmrec.tick_v2.score_sources import read_definitions
from hmrec.tick_v2.settings import file_sha256

DEFINITIONS = read_definitions(PROJECT)
SETTINGS = load_history_settings(DEFINITIONS, MANIFEST, "T4")
JUDGED = SETTINGS.weeks[1:]
COLUMNS = tuple(DEFINITIONS.columns.values())


def alternating(names: list[str], weeks: tuple[str, ...]) -> list[dict[str, str]]:
    """Every signal's value of every week: 9, 11, 9, 11, ..."""
    rows = []
    for position, week in enumerate(weeks):
        value = 9.0 if position % 2 == 0 else 11.0
        rows += value_rows(week, SETTINGS.before(week), dict.fromkeys(names, value))
    return rows


def write_history(root: Path) -> HistoryTables:
    """Every table the limits are computed from, below a made-up project root."""
    tables = HistoryTables(root, SETTINGS)
    signals = sorted(name for name in expected_signals(DEFINITIONS)
                     if not name.startswith(("psi:", "update_loss:")))  # fmt: skip
    write_once(tables.own("vectors"), VALUE_TABLE_COLUMNS, alternating(signals, JUDGED))
    distribution = alternating([f"psi:{column}" for column in COLUMNS], SETTINGS.psi_weeks)
    write_once(tables.own("psi"), VALUE_TABLE_COLUMNS, distribution)
    checkpoints = [week for week in JUDGED if SETTINGS.phases[week] != "D"]
    write_once(tables.own("losses"), VALUE_TABLE_COLUMNS,
               alternating(["update_loss:r6"], tuple(checkpoints)))  # fmt: skip
    counts = np.array([2, 3, 1], dtype=np.int64)
    bins = histogram_rows("T3", dict.fromkeys(COLUMNS, counts), dict.fromkeys(COLUMNS, (0.25,)))
    write_once(tables.own("bins"), HISTOGRAM_COLUMNS, bins)
    strengths = [value_row(week, ("strength", column, name), (3.0, 0.6, 0.2 + position / 100))
                 for position, week in enumerate(SETTINGS.strength_weeks)
                 for column in COLUMNS for name in ("all", "no_history")]  # fmt: skip
    write_once(tables.own("strength"), VALUE_COLUMNS, strengths)
    logged = [{**dict.fromkeys(LOG_COLUMNS, "x"), "predicts": week, "mean_train_loss": "6.0"}
              for week in checkpoints]  # fmt: skip
    write_once(tables.loss("r12_log_table"), LOG_COLUMNS, logged)
    for key in ("r6_table", "r12_table"):
        copied = tables.loss(key)
        copied.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PROJECT.project_root / copied.relative_to(root), copied)
    return tables


def test_every_defined_signal_gets_its_limit_by_the_formula(tmp_path: Path) -> None:
    tables = write_history(tmp_path)
    limits = limits_from(tables, DEFINITIONS)
    assert set(limits.signals) == expected_signals(DEFINITIONS)
    cosine = limits.signals["item_cosine:r12"]
    assert cosine.weeks == JUDGED and cosine.mean == 10.0 and cosine.upper is None
    assert cosine.lower == pytest.approx(10 - 4 * math.sqrt(14 / 13))
    psi = limits.signals["psi:seq_dot"]
    assert len(psi.values) == 10
    assert psi.upper == pytest.approx(10 + 4 * math.sqrt(10 / 9))
    norm = limits.signals["item_norm:r5"]
    assert norm.lower is not None and norm.upper is not None
    # The PSI's bins and the strengths are carried over for the ticks.
    assert limits.edges["seq_dot"] == (0.25,)
    assert limits.reference["seq_dot"].tolist() == [2, 3, 1]
    assert limits.strength["tt_dot"][0] == ("F1", 0.2)
    assert [week for week, _ in limits.strength["tt_dot"]] == list(SETTINGS.strength_weeks)


def test_a_chains_losses_come_from_its_two_places(tmp_path: Path) -> None:
    tables = write_history(tmp_path)
    limits = limits_from(tables, DEFINITIONS)
    searched = update_losses(tables.loss("r12_table"))
    loss = limits.signals["update_loss:r12"]
    assert loss.weeks == JUDGED
    assert loss.values[:3] == tuple(searched[week] for week in ("D2", "D3", "D4"))
    assert set(loss.values[3:]) == {6.0}
    assert limits.signals["update_loss:r6"].values[3:5] == (9.0, 11.0)


def test_a_history_that_is_not_complete_is_refused(tmp_path: Path) -> None:
    tables = write_history(tmp_path)
    tables.own("psi").unlink()
    write_once(tables.own("psi"), VALUE_TABLE_COLUMNS,
               alternating(["psi:seq_dot"], SETTINGS.psi_weeks))  # fmt: skip
    with pytest.raises(ValueError, match="are not the defined ones"):
        limits_from(tables, DEFINITIONS)
    tables.loss("r12_log_table").unlink()
    with pytest.raises(FileNotFoundError, match="r12_update_losses_from_logs"):
        tables.every()


def test_the_written_limits_are_the_ones_a_tick_reads(tmp_path: Path) -> None:
    tables = write_history(tmp_path)
    paths = replace(PROJECT, project_root=tmp_path)
    config = paths.score_sources_config_file
    config.parent.mkdir(parents=True)
    shutil.copyfile(PROJECT.score_sources_config_file, config)
    limits = limits_from(tables, DEFINITIONS)
    write_limits(limits_path(paths, DEFINITIONS), document(limits, tmp_path, tables.every()))
    read = read_limits(paths, DEFINITIONS)
    assert read.signals == limits.signals and read.strength == limits.strength
    assert len(limit_lines(read)) == len(expected_signals(DEFINITIONS))
    with pytest.raises(FileExistsError):
        write_limits(limits_path(paths, DEFINITIONS), document(limits, tmp_path, tables.every()))


def test_the_committed_limits_are_the_formula_over_the_committed_tables() -> None:
    """configs/v2/score_source_limits.yaml: written once on 2026-12-22, never edited."""
    raw = yaml.safe_load((PROJECT.project_root / DEFINITIONS.limits_file).read_text("utf-8"))
    for table in raw["history_tables"]:
        assert file_sha256(PROJECT.project_root / table["path"]) == table["sha256"], table["path"]
    tables = HistoryTables(PROJECT.project_root, SETTINGS)
    limits = limits_from(tables, DEFINITIONS)
    assert document(limits, PROJECT.project_root, tables.every()) == raw
    # The same numbers without the module: the standard library's mean and sample deviation, by the
    # side of each signal that means worse; a PSI's limit is at least 0.1.
    for name, entry in raw["signals"].items():
        mean, reach = statistics.mean(entry["values"]), 4 * statistics.stdev(entry["values"])
        worse = DEFINITIONS.worse[name.split(":")[0]]
        upper = max(mean + reach, 0.1 if name.startswith("psi:") else -math.inf)
        assert (entry["lower"] is None, entry["upper"] is None) == (worse == "above",
                                                                    worse == "below")  # fmt: skip
        assert entry["lower"] in (None, pytest.approx(mean - reach, abs=1e-12))
        assert entry["upper"] in (None, pytest.approx(upper, abs=1e-12))
