"""One week trained twice inside the tick (v2-s6-m3, part C4; docs/mlops_v2.md §12.5; torch side).

m2 found that a second training of the same week changes 4.3% of the customers' lists, and every
difference it traced came from R12's weekly update, which was not reproducible. If the
deterministic setting is adopted (configs/v2/tick.yaml, r12_update), that is measured again: after
the smoke's T4 tick its pipeline state and its bootstrap are copied (infra/operate.sh
v2-copy-state), and the K tick runs on both. The copied records name the T4 tick's work state, so
both K ticks start from the same release and read the same files.

The part repeat-k runs on the copy, after both K ticks, and compares the copy's K release with the
first one's (configs/v2/tick.yaml, repeat_k). It writes acceptance_repeat-k.csv of the copy:

    rule       the two updates of R12 on T4 have the same parent and the same rows, and their
               tensors are equal (the first condition of the user's decision 4 of 2026-12-22, here
               inside the tick)
    reported   R6's tensors, the three rankers' models, R5's list; seq_dot on every row of the
               table; both arms' Top-12 for every customer of the state

The reported rows have no threshold: they say what a second training of a week still changes, and
which of its trainings changed. The query ids of the two ticks are the same (K's base plus
customer_idx), and so are their shards. This module reads no label. It loads torch, never lightgbm.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl

from hmrec.csv_records import read_rows
from hmrec.final_test.chains import update_row
from hmrec.r6_search.records import output_record, verified_folder
from hmrec.tick_v2.compare import Attempt, Outcome, acceptance_row, closed_attempt
from hmrec.tick_v2.compare_chains import (
    EXACT_FIELDS,
    R6,
    R12,
    UPDATED_WEEK,
    checkpoint,
    compare_tensors,
    tensors_report,
)
from hmrec.tick_v2.compare_k import (
    ARTICLE,
    KEYS,
    QUERY,
    RANK,
    Correlation,
    top12_statistics,
    values_differ,
)
from hmrec.tick_v2.layout import PipelineState, state_root_of
from hmrec.tick_v2.read_once import read_columns
from hmrec.tick_v2.settings import TickSettings
from hmrec.tick_v2.shards import SHARD_COLUMNS, shards_table_file

PART = "repeat-k"
SEQ_DOT = "seq_dot"
WEEK = "K"
RESULTS = "results"
# The files of the week's three models: the two of LightGBM are compared by their sha256, C by its
# tensors (its file also holds the run's fields).
LIGHTGBM_MODELS = (f"prerank_search/m0-models/{WEEK}", f"final_test/lgb_model/{WEEK}")
DCN_MODEL = f"final_test/dcn_model/{WEEK}/model.pt"
R5_LIST = "r5_wals"


@dataclass(frozen=True)
class Repeat:
    """The two K ticks.

    Attributes:
        mine: The work state's root of the copy's K tick.
        theirs: The work state's root of the first K tick.
        against: The first tick's work state, for the table.
        shards: The shards both ticks have.
        readers: How many files are read at once.
    """

    mine: Path
    theirs: Path
    against: str
    shards: tuple[str, ...]
    readers: int

    def frames(
        self, folder: str, shard: str, columns: Sequence[str]
    ) -> tuple[pl.DataFrame, pl.DataFrame]:
        """(mine, theirs): some columns of one shard's folder ("prerank/{week}/table")."""
        key = folder.format(week=shard)
        return (
            read_columns(self.mine / key, columns, self.readers),
            read_columns(self.theirs / key, columns, self.readers),
        )


@dataclass
class ColumnGap:
    """One column of the two ticks over every shard (add once a shard).

    Attributes:
        sums: The running sums of its correlation and its mean absolute difference.
        differing: The rows both ticks hold whose values differ (two missing values are equal).
        largest: The largest absolute difference.
        only_mine: The rows only the copy's tick holds.
        only_theirs: The rows only the first tick holds.
    """

    sums: Correlation = field(default_factory=Correlation)
    differing: int = 0
    largest: float = 0.0
    only_mine: int = 0
    only_theirs: int = 0

    def add(self, mine: pl.DataFrame, theirs: pl.DataFrame, column: str) -> None:
        """Add one shard's rows (query_id, article_idx, the column)."""
        joined = theirs.join(mine, on=KEYS, how="inner", suffix="_mine")
        a, b = joined[f"{column}_mine"].to_numpy(), joined[column].to_numpy()
        self.sums.add(a, b)
        self.differing += int(np.count_nonzero(values_differ(a, b)))
        gaps = np.abs(a.astype(np.float64) - b.astype(np.float64))
        present = gaps[~np.isnan(gaps)]
        self.largest = max(self.largest, float(present.max()) if present.size else 0.0)
        self.only_mine += mine.height - joined.height
        self.only_theirs += theirs.height - joined.height

    def report(self) -> str:
        """The numbers in words, for a reported row."""
        correlation, mean_gap = self.sums.values()
        return (
            f"rows both hold with a value {self.sums.n}; values that differ {self.differing}; "
            f"missing in one tick only {self.sums.mismatched}; correlation {correlation!r}; mean "
            f"absolute difference {mean_gap!r} of the mean; largest {self.largest!r}; rows only "
            f"the copy's tick holds {self.only_mine}, only the first {self.only_theirs}"
        )


def shards_of(work_root: Path) -> tuple[str, ...]:
    """The shards of a full-customer tick, from its shards' table."""
    return tuple(row["shard"] for row in read_rows(shards_table_file(work_root), SHARD_COLUMNS))


def last_tick(settings: TickSettings, state: PipelineState) -> Attempt:
    """The closed attempt of the state's K tick."""
    return closed_attempt(settings, state, settings.replay_anchors[-1])


def repeat_of(settings: TickSettings, state: PipelineState) -> Repeat:
    """The two K ticks of the config's repeat_k, for a job on the copy.

    Raises:
        ValueError: If the job's state is not the copy, the deterministic setting is off (the
            comparison is only for an adopted setting), or the two ticks have other shards.
    """
    names = settings.raw["repeat_k"]
    if state.root.name != str(names["copy"]):
        raise ValueError(f"{PART} runs on the state {names['copy']}, not on {state.root.name}")
    if not settings.r12_deterministic:
        raise ValueError(f"{PART} compares two ticks of the deterministic setting, which is off")
    first = PipelineState(state_root_of(state.root, f"{settings.state_folder}/{names['first']}"))
    mine, theirs = last_tick(settings, state).work_root, last_tick(settings, first).work_root
    shards = shards_of(mine)
    if shards != shards_of(theirs):
        raise ValueError(f"the two ticks have other shards: {shards} and {shards_of(theirs)}")
    against = f"{settings.state_folder}/{theirs.name}"
    return Repeat(mine, theirs, against, shards, settings.buyers_view_readers)


# ---------------------------------------------------------------- the rows


def update_rows(repeat: Repeat, chain: str, part: str) -> list[dict[str, str]]:
    """The rule: a chain's two updates on T4 from one parent and the same rows, equal tensors.

    Args:
        repeat: The two K ticks.
        chain: "r6" or "r12"; also the rows' name in the table.
        part: The part of the acceptance the rows belong to (repeat-k, or v2-s6-m5's repeat-smoke).
    """
    compared = f"chains/{chain}/{UPDATED_WEEK}"
    mine = update_row(repeat.mine / RESULTS, chain, UPDATED_WEEK)
    theirs = update_row(repeat.theirs / RESULTS, chain, UPDATED_WEEK)
    same = all(mine[name] == theirs[name] for name in EXACT_FIELDS)
    update = ", ".join(f"{name} {mine[name]} against {theirs[name]}" for name in EXACT_FIELDS)
    files = (checkpoint(repeat.mine, chain)[0], checkpoint(repeat.theirs, chain)[0])
    tensors = Outcome(compare_tensors(*files).all_equal, tensors_report(*files))
    judged = ((f"{compared}: the update", "exact", Outcome(same, update)),
              (f"{compared}: the tensors", "every tensor equal", tensors))  # fmt: skip
    return [
        acceptance_row(part, chain, (name, repeat.against), rule, outcome)
        for name, rule, outcome in judged
    ]


def model_rows(repeat: Repeat) -> list[dict[str, str]]:
    """The week's other trainings, reported: R6's update, the two LightGBM models, and C."""
    r6 = tensors_report(checkpoint(repeat.mine, R6)[0], checkpoint(repeat.theirs, R6)[0])
    rows = [("models", f"chains/{R6}/{UPDATED_WEEK}: the tensors", r6)]
    for folder in LIGHTGBM_MODELS:
        files = [output_record(verified_folder(root / folder))["files"]
                 for root in (repeat.mine, repeat.theirs)]  # fmt: skip
        rows.append(("models", folder, f"every file's sha256 equal: {files[0] == files[1]}"))
    for root in (repeat.mine, repeat.theirs):
        verified_folder((root / DCN_MODEL).parent)
    dcn = tensors_report(repeat.mine / DCN_MODEL, repeat.theirs / DCN_MODEL)
    rows.append(("models", f"{DCN_MODEL}: the tensors", dcn))
    return [reported(repeat, *row) for row in rows]


def reported(repeat: Repeat, row: str, compared: str, measured: str) -> dict[str, str]:
    """A reported row of the part."""
    return acceptance_row(PART, row, (compared, repeat.against), "reported", measured)


def column_rows(repeat: Repeat) -> list[dict[str, str]]:
    """seq_dot on every row of the table, and R5's list (its scores), over every shard."""
    folders = {SEQ_DOT: ("prerank/{week}/table", SEQ_DOT),
               R5_LIST: (f"search/{{week}}/{R5_LIST}", "score")}  # fmt: skip
    rows = []
    for name, (folder, column) in folders.items():
        gap = ColumnGap()
        for shard in repeat.shards:
            gap.add(*repeat.frames(folder, shard, [QUERY, ARTICLE, column]), column)
        rows.append(reported(repeat, name, f"{folder}: {column}, every shard", gap.report()))
    return rows


def top12_measured(repeat: Repeat, order: str) -> str:
    """One arm's Top-12 of every customer of the state in the two ticks, compared in words."""
    pairs = [repeat.frames(f"final_test/top12-{order}/{{week}}", shard, [QUERY, ARTICLE, RANK])
             for shard in repeat.shards]  # fmt: skip
    mine, theirs = (pl.concat(frames) for frames in zip(*pairs, strict=True))
    statistics, _ = top12_statistics(mine, theirs)
    return statistics


def top12_rows(repeat: Repeat, orders: Sequence[str]) -> list[dict[str, str]]:
    """Both arms' Top-12 of every customer of the state."""
    return [reported(repeat, "top12", f"top12-{order}, every customer",
                     top12_measured(repeat, order)) for order in orders]  # fmt: skip


def repeat_rows(
    settings: TickSettings, state: PipelineState, orders: Sequence[str]
) -> list[dict[str, str]]:
    """The rows of acceptance_repeat-k.csv (see the module docstring).

    Args:
        settings: configs/v2/tick.yaml.
        state: The copy's pipeline state (the job's).
        orders: The served arms' orders (acceptance_m2.served_orders).
    """
    repeat = repeat_of(settings, state)
    return [*update_rows(repeat, R12, PART), *model_rows(repeat), *column_rows(repeat),
            *top12_rows(repeat, orders)]  # fmt: skip
