"""The score sources' signals of a tick (v2-s6-m3, part D; docs/mlops_v2.md §12.4).

What configs/v2/score_sources.yaml defines, computed by hmrec.tick_v2.score_sources' functions from
the tick's committed files:

    o5-shard, step "histograms"   each shard counts the four columns of its table at depth 800 into
                                  the fixed bins, in results/score_histograms_<shard>.csv, so that
                                  o8-publish reads no shard's table again
    o8-publish (same week)        1. the update: the first shard's vectors against the week
                                     before's (the item side is every shard's: one checkpoint, one
                                     fit), and the loss from the chains' own records
                                  2. the distribution: the PSI of the shards' summed histograms
                                     against the week before's
                                  4. the four columns' shares of the two models' gain, from the
                                     records of o2-prerank and o3-lgb (recorded only)
    c2-evaluate (a week late)     3. the strength (hmrec.tick_v2.recall_sums.strength_rows), judged
                                     with the other labelled signals (hmrec.tick_v2.rules)

The week before is the previous release's work state; on a state's first tick it is T3: its vectors
are the bootstrap's, its histogram is in the limits file. A first tick over every customer compares
two populations (T3's are a week's buyers): its PSI is recorded and not judged.

This module imports neither torch nor lightgbm.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from hmrec.csv_records import append_rows, read_rows
from hmrec.logging_utils import get_logger
from hmrec.paths import RecallDiagnosisPaths
from hmrec.r6_search.records import output_record, part_table_file
from hmrec.ranking.trace import source_folders
from hmrec.tick_v2.monitoring import LABELLED, NOTHING, Signal
from hmrec.tick_v2.score_limits import DEFINITIONS_FILE, Limits, judged_values
from hmrec.tick_v2.score_sources import (
    Definitions,
    probe_articles,
    psi,
    table_histograms,
    update_values,
)
from hmrec.tick_v2.signals import tick_transactions
from hmrec.tick_v2.view import BOOT, PREV, TickView
from hmrec.union_search.parts import part_files

LOGGER = get_logger("tick_v2.score_signals")

TABLE = "table"
HISTOGRAM_TABLE = "score_histograms"
HISTOGRAM_COLUMNS = ("week", "column", "bin", "upper_edge", "count")
OPEN_END, MISSING = "inf", "missing"
FINE_TUNE, LOSS = "fine_tune", "mean_train_loss"
GAIN_SHARES = "gain_shares"  # the fact o2-prerank and o3-lgb record
STRENGTH = "strength"


@dataclass(frozen=True)
class WeekBefore:
    """The week the tick's sources are compared with.

    Attributes:
        paths: The state that holds it (the previous release's work state, or the bootstrap).
        shards: Its shards, in order; the first one's vectors are compared.
        first_tick: True if it is the bootstrap's last week (T3).
    """

    paths: RecallDiagnosisPaths
    shards: tuple[str, ...]
    first_tick: bool


def week_before(view: TickView, closed_shards: Sequence[str]) -> WeekBefore:
    """The tick's week before.

    Args:
        view: The tick's view.
        closed_shards: The shards of the closed week in the previous work state (not read on a
            first tick).
    """
    if not view.tick.previous_state:
        last = view.settings.windows[view.tick.week][-1]
        return WeekBefore(view.state(BOOT), (last,), True)
    return WeekBefore(view.state(PREV), tuple(closed_shards), False)


# ---------------------------------------------------------------- the histograms (o5-shard)


def histogram_rows(
    shard: str, counts: Mapping[str, np.ndarray], edges: Mapping[str, Sequence[float]]
) -> list[dict[str, str]]:
    """A shard's counts as rows: per column its bins in order, then its missing values."""
    rows = []
    for column, values in counts.items():
        ends = [*(repr(edge) for edge in edges[column]), OPEN_END, MISSING]
        for position, (end, count) in enumerate(zip(ends, values, strict=True)):
            rows.append({"week": shard, "column": column, "bin": str(position),
                         "upper_edge": end, "count": str(int(count))})  # fmt: skip
    return rows


def write_histograms(view: TickView, shard: str, limits: Limits) -> None:
    """o5-shard's step "histograms": the four columns' counts over the shard's table, once.

    The table was committed by the step before, so its files are not hashed again; only the four
    columns are read.
    """
    target = part_table_file(view.paths, HISTOGRAM_TABLE, shard)
    if target.exists():
        LOGGER.info("%s: the histograms were written before", shard)
        return
    parts = part_files(view.paths.prerank_output_dir(shard, TABLE))
    counts = table_histograms(parts, limits.edges)
    append_rows(target, HISTOGRAM_COLUMNS, histogram_rows(shard, counts, limits.edges))
    LOGGER.info("%s: the histograms of %s over %d rows", shard, sorted(counts),
                int(next(iter(counts.values())).sum()))  # fmt: skip


def read_histograms(
    paths: RecallDiagnosisPaths, shards: Sequence[str], edges: Mapping[str, Sequence[float]]
) -> dict[str, np.ndarray] | None:
    """The counts summed over the shards, or None if a shard has none (a state of before m3).

    Raises:
        ValueError: If a shard's counts are not over these bins.
    """
    totals = {column: np.zeros(len(edge) + 2, dtype=np.int64) for column, edge in edges.items()}
    for shard in shards:
        table = part_table_file(paths, HISTOGRAM_TABLE, shard)
        if not table.exists():
            return None
        rows = read_rows(table, HISTOGRAM_COLUMNS)
        for column, edge in edges.items():
            own = [row for row in rows if row["column"] == column]
            if [row["upper_edge"] for row in own] != [*(repr(e) for e in edge), OPEN_END, MISSING]:
                raise ValueError(f"{table.name}: {column} was counted over other bins")
            totals[column] += np.asarray([int(row["count"]) for row in own], dtype=np.int64)
    return totals


# ---------------------------------------------------------------- the values (o8-publish)


def loss_values(view: TickView) -> dict[str, float]:
    """The last epoch's mean training loss of each chain's update ({} on a first tick)."""
    values = {}
    for chain, plan in view.settings.chains.items():
        if plan.update_weeks:
            record = output_record(view.paths.chain_model_dir(chain, plan.update_weeks[-1]))
            values[f"update_loss:{chain}"] = float(record[FINE_TUNE][LOSS])
    return values


def distribution_values(
    view: TickView, shards: Sequence[str], before: WeekBefore, rules: tuple[Definitions, Limits]
) -> dict[str, float]:
    """The PSI of each column against the week before ({} if either week has no histograms)."""
    definitions, limits = rules
    new = read_histograms(view.paths, shards, limits.edges)
    old = dict(limits.reference) if before.first_tick else read_histograms(
        before.paths, before.shards, limits.edges
    )  # fmt: skip
    if new is None or old is None:
        LOGGER.info(
            "no PSI: %s has no histograms", "the tick" if new is None else "the week before"
        )
        return {}
    return {f"psi:{column}": psi(old[column], new[column], definitions.psi_floor)
            for column in definitions.columns.values()}  # fmt: skip


def gain_values(records: Mapping[str, Mapping[str, Any]]) -> dict[str, float]:
    """The columns' shares as "gain:<model>:<column>", from the training tasks' records."""
    return {
        f"gain:{model}:{column}": float(share)
        for model, record in records.items()
        for column, share in record.get(GAIN_SHARES, {}).items()
    }


def score_signals(
    view: TickView,
    shards: Sequence[str],
    before: WeekBefore,
    training: Mapping[str, Mapping[str, Any]],
    rules: tuple[Definitions, Limits, bool],
) -> list[Signal]:
    """o8-publish's signals of the score sources, judged by the committed limits.

    Args:
        view: The tick's view.
        shards: Every shard of the tick, in order.
        before: The week before.
        training: Model ("prerank", "lightgbm") -> its training task's record.
        rules: (the definitions, the limits, whether the state's customers are every customer).
    """
    definitions, limits, every_customer = rules
    day_zero = view.m0.stage3.preprocess.day_zero
    probe = probe_articles(tick_transactions(view), view.tick.anchor, day_zero, definitions.probe)
    old = source_folders(before.paths, before.paths, before.shards[0])
    new = source_folders(view.paths, view.paths, shards[0])
    values = {
        **loss_values(view),
        **update_values(old, new, probe, definitions),
        **distribution_values(view, shards, before, (definitions, limits)),
        **gain_values(training),
    }
    # Another population: every customer against T3's buyers.
    unjudged = [name for name in values if name.startswith("psi:")]
    recorded_only = unjudged if before.first_tick and every_customer else []
    return judged_values(values, limits, recorded_only)


# ---------------------------------------------------------------- the strength (c2-evaluate)


def strength_signals(rows: Sequence[Mapping[str, str]], limits: Limits) -> list[Signal]:
    """The closed week's strength of each source, with the kept weeks' values as its history.

    What it raises is hmrec.tick_v2.rules' (the channel rule), which adds the state's own earlier
    ticks to the history and keeps the last weeks.
    """
    signals = []
    for row in rows:
        if row["kind"] != STRENGTH or row["slice"] != "all":
            continue
        history = tuple(value for _, value in limits.strength.get(row["name"], ()))
        signals.append(Signal(LABELLED, f"{STRENGTH}:{row['name']}", float(row["value"]), history,
                              NOTHING, DEFINITIONS_FILE))  # fmt: skip
    return signals
