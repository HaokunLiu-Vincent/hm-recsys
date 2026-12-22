"""The score sources' limits from the committed history (v2-s6-m3, part D; decision 5).

Runs on the laptop, once, after the history job's tables were copied into the repository and
committed (configs/v2/score_sources.yaml, history.records). It computes nothing but the formula
(hmrec.tick_v2.score_limits.limit_of) over one value a week, and carries over what a tick needs of
the history: the PSI's edges, the reference week's counts, and the strengths of F1-V4.

The gains have a history and no limit: they are recorded only.

This module imports neither torch nor lightgbm.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hmrec.csv_records import read_rows
from hmrec.kept_weeks.history import BINS, LOSSES, PSI, STRENGTH, VECTORS
from hmrec.kept_weeks.history_context import ITEM, VALUE_TABLE_COLUMNS
from hmrec.kept_weeks.history_settings import HistorySettings
from hmrec.kept_weeks.losses import LOG_COLUMNS, history_of, update_losses
from hmrec.tick_v2.recall_sums import VALUE_COLUMNS
from hmrec.tick_v2.score_limits import Limit, Limits, limit_of
from hmrec.tick_v2.score_signals import HISTOGRAM_COLUMNS, MISSING, OPEN_END
from hmrec.tick_v2.score_sources import Definitions

UPDATE_LOSS = "update_loss"
Values = dict[str, list[tuple[str, float]]]


@dataclass(frozen=True)
class HistoryTables:
    """The committed tables the limits are computed from.

    Attributes:
        project_root: The repository.
        settings: The history's settings.
    """

    project_root: Path
    settings: HistorySettings

    def own(self, name: str) -> Path:
        """One table of the history job, as copied into the repository."""
        return self.project_root / self.settings.records / f"{ITEM}_{name}.csv"

    def loss(self, key: str) -> Path:
        """One of the loss tables of the config."""
        return self.project_root / str(self.settings.raw["losses"][key])

    def every(self) -> list[Path]:
        """All of them, in the order the limits file names them.

        Raises:
            FileNotFoundError: If one is not in the repository.
        """
        own = [self.own(name) for name in (VECTORS, LOSSES, BINS, PSI, STRENGTH)]
        losses = [self.loss(key) for key in ("r6_table", "r12_table", "r12_log_table")]
        tables = [*own, *losses]
        missing = [table.name for table in tables if not table.exists()]
        if missing:
            raise FileNotFoundError(f"the history's tables {missing} are not in the repository")
        return tables


def values_by_name(rows: Sequence[dict[str, str]], weeks: Sequence[str]) -> Values:
    """Signal name -> (week, value), in the order of `weeks`.

    Raises:
        ValueError: If a signal has two values of one week, or a value of a week outside the list.
    """
    found: dict[str, dict[str, float]] = {}
    for row in rows:
        values = found.setdefault(row["name"], {})
        if row["week"] in values or row["week"] not in weeks:
            raise ValueError(f"{row['name']}: a second value of {row['week']}, or another week")
        values[row["week"]] = float(row["value"])
    return {name: [(week, values[week]) for week in weeks if week in values]
            for name, values in found.items()}  # fmt: skip


def loss_histories(tables: HistoryTables) -> Values:
    """The losses of both chains, one value a judged week."""
    weeks = tables.settings.weeks[1:]
    checkpoints = {row["week"]: float(row["value"])
                   for row in read_rows(tables.own(LOSSES), VALUE_TABLE_COLUMNS)}  # fmt: skip
    logged = {row["predicts"]: float(row["mean_train_loss"])
              for row in read_rows(tables.loss("r12_log_table"), LOG_COLUMNS)}  # fmt: skip
    return {
        f"{UPDATE_LOSS}:r6": history_of(
            [update_losses(tables.loss("r6_table")), checkpoints], weeks
        ),
        f"{UPDATE_LOSS}:r12": history_of([update_losses(tables.loss("r12_table")), logged], weeks),
    }


def bins_of(tables: HistoryTables, column: str) -> tuple[tuple[float, ...], np.ndarray]:
    """(the inner edges, the reference week's counts) of one column.

    Raises:
        ValueError: If the table's rows are not that week's bins in order.
    """
    week = tables.settings.reference_week
    rows = [row for row in read_rows(tables.own(BINS), HISTOGRAM_COLUMNS)
            if (row["week"], row["column"]) == (week, column)]  # fmt: skip
    ends = [row["upper_edge"] for row in rows]
    if ends[-2:] != [OPEN_END, MISSING] or [int(row["bin"]) for row in rows] != [*range(len(rows))]:
        raise ValueError(f"{column}: the counts of {week} are not its bins in order")
    return tuple(float(end) for end in ends[:-2]), np.asarray([int(row["count"]) for row in rows],
                                                              dtype=np.int64)  # fmt: skip


def strength_histories(tables: HistoryTables, columns: Sequence[str]) -> dict[
    str, tuple[tuple[str, float], ...]
]:  # fmt: skip
    """Column -> (week, Recall@300) of every strength week, oldest first (the slice "all")."""
    rows = [row for row in read_rows(tables.own(STRENGTH), VALUE_COLUMNS) if row["slice"] == "all"]
    named = values_by_name(rows, tables.settings.strength_weeks)
    return {column: tuple(named[column]) for column in columns}


def expected_signals(definitions: Definitions) -> set[str]:
    """Every signal of the definitions' parts 1 and 2 ("item_cosine:r12", "psi:seq_dot")."""
    update = {f"{name}:{source}" for name, sources in definitions.update_sources.items()
              for source in sources}  # fmt: skip
    return update | {f"{PSI}:{column}" for column in definitions.columns.values()}


def limits_from(tables: HistoryTables, definitions: Definitions) -> Limits:
    """Every limit by the formula, and what a tick needs of the history.

    Raises:
        ValueError: If the history lacks a defined signal or holds another one.
    """
    settings = tables.settings
    vectors = read_rows(tables.own(VECTORS), VALUE_TABLE_COLUMNS)
    distribution = read_rows(tables.own(PSI), VALUE_TABLE_COLUMNS)
    histories = {
        **values_by_name(vectors, settings.weeks[1:]),
        **values_by_name(distribution, settings.psi_weeks),
        **loss_histories(tables),
    }
    if set(histories) != expected_signals(definitions):
        raise ValueError(f"the history's signals {sorted(histories)} are not the defined ones")
    signals: dict[str, Limit] = {
        name: limit_of(name, history, definitions) for name, history in histories.items()
    }
    columns = list(definitions.columns.values())
    bins = {column: bins_of(tables, column) for column in columns}
    return Limits(
        signals=signals,
        edges={column: edges for column, (edges, _) in bins.items()},
        reference={column: counts for column, (_, counts) in bins.items()},
        reference_week=settings.reference_week,
        strength=strength_histories(tables, columns),
    )


def limit_lines(limits: Limits) -> list[str]:
    """The limits as text, one line a signal, for the person who runs the command."""
    lines = []
    for name, limit in sorted(limits.signals.items()):
        lines.append(
            f"{name}: {len(limit.values)} weeks {limit.weeks[0]}-{limit.weeks[-1]}, "
            f"mean {limit.mean:.6g}, deviation {limit.deviation:.6g}, lower {limit.lower}, "
            f"upper {limit.upper}"
        )
    return lines
