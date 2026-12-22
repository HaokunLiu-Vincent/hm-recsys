"""The score sources' signals of a tick, from its committed files (v2-s6-m3, part D).

Two ticks of a made-up full-customer state with two shards. The bins of seq_dot are cut at 0.0 and
0.5, so a histogram is (<= 0, (0, 0.5], > 0.5, missing):

    T4   S01: -1.0, 0.2, 0.9        S02: 0.3, 0.8, missing        sum (1, 2, 2, 1)
    K    S01: -1.0, 0.1, 0.4        S02: 0.2, 0.3, 0.9            sum (1, 4, 1, 0)

The PSI is over the shares of the present values: (0.2, 0.4, 0.4) and (1/6, 4/6, 1/6).
"""

import math
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import polars as pl
import pytest
from tick_v2_example import T4, K, commit, state_paths

from hmrec.paths import RecallDiagnosisPaths, get_paths
from hmrec.r6_search.records import part_table_file
from hmrec.tick_v2.monitoring import LABELLED, NOTHING
from hmrec.tick_v2.recall_sums import value_row
from hmrec.tick_v2.score_limits import DEFINITIONS_FILE, Limits
from hmrec.tick_v2.score_signals import (
    HISTOGRAM_TABLE,
    WeekBefore,
    distribution_values,
    gain_values,
    loss_values,
    read_histograms,
    strength_signals,
    week_before,
    write_histograms,
)
from hmrec.tick_v2.score_sources import read_definitions
from hmrec.tick_v2.view import BOOT, PREV, TickView, TickWeek, chain_plans

DEFINITIONS = read_definitions(get_paths())
T4_WORK, K_WORK, BOOTSTRAP = "s6m3-smoke-20200916-a1", "s6m3-smoke-20200923-a1", "s6m3-smoke-boot"
SHARDS = ("S01", "S02")
NAN = float("nan")
COLUMNS = ("tt_dot", "seq_dot", "wals_dot", "icf_pair_score")
EDGES = {column: (0.0, 0.5) for column in COLUMNS}
T3_COUNTS = {column: np.array([2, 2, 1, 7]) for column in COLUMNS}
LIMITS = Limits({}, EDGES, T3_COUNTS, "T3", {"seq_dot": (("V3", 0.20), ("V4", 0.22))})
SEQ_DOT = {
    T4_WORK: {"S01": (-1.0, 0.2, 0.9), "S02": (0.3, 0.8, NAN)},
    K_WORK: {"S01": (-1.0, 0.1, 0.4), "S02": (0.2, 0.3, 0.9)},
}


def write_table(paths: RecallDiagnosisPaths, shard: str, values: tuple[float, ...]) -> None:
    """A shard's committed table: seq_dot as given, the other three always 0.1."""
    frame = pl.DataFrame({column: [0.1] * len(values) for column in COLUMNS}).with_columns(
        pl.Series("seq_dot", values)).cast(pl.Float32)  # fmt: skip
    commit(paths.prerank_output_dir(shard, "table"), {"part-00000.parquet": frame}, {})


def tick_of(tmp_path: Path, week: str) -> TickView:
    """The parts of a tick's view these functions read."""
    names = {BOOT: BOOTSTRAP, PREV: T4_WORK}
    first = week == "T4"
    work = T4_WORK if first else K_WORK
    window = ("V4", "T1", "T2", "T3") if first else ("T1", "T2", "T3", "T4")
    tick = TickWeek(week, T4 if first else K, "v2-s6-m3", f"states/{work}", f"states/{BOOTSTRAP}",
                    "" if first else f"states/{T4_WORK}", {})  # fmt: skip
    settings = SimpleNamespace(windows={week: window}, chains=chain_plans(tick, window))
    view = SimpleNamespace(tick=tick, paths=state_paths(tmp_path, work), settings=settings,
                           state=lambda name: state_paths(tmp_path, names[name]))  # fmt: skip
    return cast(TickView, view)


def count_shards(tmp_path: Path, week: str) -> TickView:
    """The tick's two shards' tables, and their histograms as o5-shard writes them."""
    view = tick_of(tmp_path, week)
    for shard, values in SEQ_DOT[view.paths.state_root.name].items():
        write_table(view.paths, shard, values)
        write_histograms(view, shard, LIMITS)
    return view


def test_a_shard_counts_its_table_once_and_the_shards_are_summed(tmp_path: Path) -> None:
    view = count_shards(tmp_path, "T4")
    counts = read_histograms(view.paths, SHARDS, EDGES)
    assert counts is not None and counts["seq_dot"].tolist() == [1, 2, 2, 1]
    assert counts["tt_dot"].tolist() == [0, 6, 0, 0]
    table = part_table_file(view.paths, HISTOGRAM_TABLE, "S01")
    written = table.read_bytes()
    write_histograms(view, "S01", LIMITS)  # a resumed shard: nothing is written again
    assert table.read_bytes() == written
    # Four columns of four counts each, the missing values last.
    lines = written.decode().splitlines()
    assert lines[0] == "week,column,bin,upper_edge,count" and len(lines) == 17
    assert "S01,seq_dot,2,inf,1" in lines and "S01,seq_dot,3,missing,0" in lines


def test_histograms_that_are_missing_or_over_other_bins(tmp_path: Path) -> None:
    view = count_shards(tmp_path, "T4")
    assert read_histograms(view.paths, (*SHARDS, "S03"), EDGES) is None
    with pytest.raises(ValueError, match="counted over other bins"):
        read_histograms(view.paths, SHARDS, {**EDGES, "seq_dot": (0.0, 0.6)})


def test_the_week_before_is_the_bootstraps_last_or_the_closed_one(tmp_path: Path) -> None:
    first = week_before(tick_of(tmp_path, "T4"), ())
    assert (first.paths.state_root.name, first.shards, first.first_tick) == (
        BOOTSTRAP, ("T3",), True)  # fmt: skip
    later = week_before(tick_of(tmp_path, "K"), SHARDS)
    assert (later.paths.state_root.name, later.shards, later.first_tick) == (
        T4_WORK, SHARDS, False)  # fmt: skip


def test_the_psi_against_the_week_before(tmp_path: Path) -> None:
    earlier, later = count_shards(tmp_path, "T4"), count_shards(tmp_path, "K")
    rules = (DEFINITIONS, LIMITS)
    values = distribution_values(later, SHARDS, week_before(later, SHARDS), rules)
    old, new = np.array([0.2, 0.4, 0.4]), np.array([1 / 6, 4 / 6, 1 / 6])
    expected = float(((new - old) * np.log(new / old)).sum())
    # By hand: -1/30 ln(5/6) + 4/15 ln(5/3) - 7/30 ln(5/12) = 0.006077 + 0.136220 + 0.204276.
    assert values["psi:seq_dot"] == pytest.approx(expected) == pytest.approx(0.346574, abs=1e-6)
    assert values["psi:tt_dot"] == 0.0 and set(values) == {f"psi:{name}" for name in COLUMNS}
    # The first tick's week before is T3: its counts are the limits file's.
    first = distribution_values(earlier, SHARDS, week_before(earlier, ()), rules)
    shares = np.array([0.4, 0.4, 0.2])  # (2, 2, 1) of T3's present values
    assert first["psi:seq_dot"] == pytest.approx(
        float(((old - shares) * np.log(old / shares)).sum())
    )
    # A week before without histograms (a state of before v2-s6-m3) gives no PSI.
    without = WeekBefore(state_paths(tmp_path, "s6m2-smoke-20200916-a1"), SHARDS, False)
    assert distribution_values(later, SHARDS, without, rules) == {}


def test_the_loss_is_the_chains_own_record_of_the_update(tmp_path: Path) -> None:
    later = tick_of(tmp_path, "K")
    for chain, loss in (("r6", 5.25), ("r12", 6.125)):
        folder = later.paths.chain_model_dir(chain, "T4")
        commit(folder, {"T4.pt": b"model"}, {"fine_tune": {"mean_train_loss": loss}})
    assert loss_values(later) == {"update_loss:r6": 5.25, "update_loss:r12": 6.125}
    # A state's first tick updates nothing: its checkpoints are the bootstrap's.
    assert loss_values(tick_of(tmp_path, "T4")) == {}


def test_the_gain_shares_come_from_the_training_records() -> None:
    records = {"prerank": {"gain_shares": {"seq_dot": 0.25}, "seconds": 3.0}, "lightgbm": {}}
    # A record of before v2-s6-m3 has no shares.
    assert gain_values(records) == {"gain:prerank:seq_dot": 0.25}


def test_the_strengths_history_is_the_kept_weeks() -> None:
    rows = [value_row("T4", ("strength", "seq_dot", "all"), (3.0, 0.6, 0.2)),
            value_row("T4", ("strength", "seq_dot", "no_history"), (0.0, 0.1, 0.1)),
            value_row("T4", ("strength", "tt_dot", "all"), (3.0, 0.9, 0.3)),
            value_row("T4", ("order", "blend", "all"), (3.0, 0.9, 0.3))]  # fmt: skip
    signals = strength_signals(rows, LIMITS)
    assert [(signal.name, signal.value, signal.history) for signal in signals] == [
        ("strength:seq_dot", 0.2, (0.20, 0.22)), ("strength:tt_dot", 0.3, ())]  # fmt: skip
    assert all((signal.layer, signal.raised, signal.source) == (LABELLED, NOTHING, DEFINITIONS_FILE)
               for signal in signals)  # fmt: skip
    assert not any(math.isnan(signal.value) for signal in signals)
