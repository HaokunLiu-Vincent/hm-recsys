"""Part B's check of the lock, and the channels outside it, on D1-D4 (v2-s2-m3; torch side).

docs/proposal.md §5.6. One CPU job (scripts/v2_lock_check.py) on part A's second run's state
(scratch/s2m3-ceiling), after the lock (configs/v2/recall.lock.yaml) is committed. Every
channel folder it reads is checked against its record first. Per D week: the label sets
through hmrec.union_search.ceiling_measure.ceiling_answers (the read recorded FIRST in
label_access_lock_check.csv), then ONE pass over the week's chunks of queries; each chunk reads
one part of every channel: the lock's channels within their locked quotas, every channel
outside the lock within the deepest K of configs/v2/lock_check.yaml. It writes, once, into
{state}/results/:

  lock_check.csv     the lock applied to the D weeks' files. At each depth of the lock (its
                     quotas as the lock names them): candidates per query, union recall,
                     zero-hit share, RRF Recall@300 (hmrec.union_search.rrf, the order of the
                     tables job), new-article and no-history recall, pooled and per week, each
                     against the lock's table (ceiling_proposed.csv, its sha256 checked) within
                     the relative tolerance; and each depth's quotas against the table's row.
                     The job exits 1 if a row differs (after writing both tables).
  outside_lock.csv   the user's addition of 2026-12-06, which selects nothing. For each channel
                     outside the lock at each K: its rows per query, its rows not in the locked
                     union, the union recall the locked union would gain with them, that gain
                     per 100 added candidates, and the gains on the new-article and no-history
                     slices. For comparison, R6's own steps of 50 within the locked union (every
                     other channel at its locked quota) up to its locked quota.

Definitions, as part A's (hmrec.union_search.allocate.union_values), pooled by summing over the
weeks before dividing:
    candidates          the union's (query, article) pairs / queries
    union recall        sum over the covered labels of 1 / |L(q)|, over the queries
    zero-hit share      queries without a covered label / queries
    new-article recall  covered labels of new articles / labels of new articles
    no-history recall   union recall over the queries of customers without history
    gain per 100        union recall gained / added candidates per query * 100

Torch side (the RRF order); no lightgbm.
"""

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml

from hmrec.csv_records import read_rows
from hmrec.eval.label_access import LOCK_CHECK_LABELS_PURPOSE
from hmrec.frozen_candidates.lock import RecallLock
from hmrec.locks import check_file_sha256
from hmrec.logging_utils import get_logger
from hmrec.memory import read_process_peak_memory
from hmrec.r6_search.records import verified_folder
from hmrec.recall_diagnosis.records import write_new_table
from hmrec.union_search.ceiling_context import CeilingRun
from hmrec.union_search.ceiling_measure import ceiling_answers, depth_rows
from hmrec.union_search.pairs import ChannelRows, WeekPairs, chunk_labels, pairs_from_rows
from hmrec.union_search.parts import chunk_count, chunk_rows, read_part_rows
from hmrec.union_search.rrf import quota_vector, week_rrf_hits

LOGGER = get_logger("union_search.lock_check")

R6 = "r6_twotower"
LABEL_PART = "lock_check"  # label_access_lock_check.csv
LOCK_CHECK_TABLE = "lock_check"
OUTSIDE_TABLE = "outside_lock"
POOLED = "pooled"
OK, DIFFERS = "ok", "differs"
# The sums of a union over a chunk, in this order (union_sums).
PAIRS, HITS, ZERO, NEW_HITS, NO_HISTORY_HITS = range(5)
N_SUMS = 5
# The totals of a chunk, in this order (chunk_totals).
QUERIES, NEW_LABELS, NO_HISTORY_QUERIES = range(3)
MEASURES = ("candidates", "recall", "zero_hit", "rrf_recall", "new_article", "no_history")
LOCK_CHECK_COLUMNS = (
    "depth", "measure", "scope", "expected", "measured", "relative_difference", "status",
)  # fmt: skip
OUTSIDE_COLUMNS = (
    "kind", "channel", "k_from", "k", "scope", "queries", "rows_per_query", "added_per_query",
    "recall_gain", "gain_per_100", "new_article_gain", "no_history_gain",
)  # fmt: skip


@dataclass(frozen=True)
class LockCheckSettings:
    """configs/v2/lock_check.yaml (see the file)."""

    relative_tolerance: float
    outside_k: tuple[int, ...]
    r6_steps: tuple[int, ...]


def load_lock_check_settings(path: Path) -> LockCheckSettings:
    """Read configs/v2/lock_check.yaml.

    Raises:
        ValueError: If a K or a step is not positive and rising.
    """
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    settings = LockCheckSettings(
        relative_tolerance=float(raw["relative_tolerance"]),
        outside_k=tuple(int(k) for k in raw["outside_k"]),
        r6_steps=tuple(int(q) for q in raw["r6_steps"]),
    )
    for values in (settings.outside_k, settings.r6_steps):
        if (
            not values
            or values[0] <= 0
            or any(b <= a for a, b in zip(values, values[1:], strict=False))
        ):
            raise ValueError(f"{path}: K and steps must be positive and rising, got {values}")
    return settings


# ---------------------------------------------------------------- the sums of a chunk


def union_sums(pairs: WeekPairs, mask: np.ndarray) -> np.ndarray:
    """float64 [5]: pairs, hits, zero-hit queries, new-article hits, no-history hits.

    Args:
        pairs: The pairs of a chunk of queries (every channel read).
        mask: bool [P]: the pairs the union holds.
    """
    found = pairs.label_pair < pairs.n_pairs
    covered = np.zeros(found.size, dtype=bool)
    covered[found] = mask[pairs.label_pair[found]]
    weights = 1.0 / pairs.n_labels.astype(np.float64)[pairs.label_query]
    query_hits = np.bincount(pairs.label_query[covered], minlength=pairs.query_ids.size)
    no_history = covered & pairs.no_history[pairs.label_query]
    return np.array([
        float(np.count_nonzero(mask)), float(np.sum(weights[covered])),
        float(np.count_nonzero(query_hits == 0)),
        float(np.count_nonzero(covered & pairs.new_article)), float(np.sum(weights[no_history])),
    ])  # fmt: skip


def chunk_totals(pairs: WeekPairs) -> np.ndarray:
    """float64 [3]: queries, labels of new articles, queries without history."""
    return np.array([
        float(pairs.query_ids.size), float(np.count_nonzero(pairs.new_article)),
        float(np.count_nonzero(pairs.no_history)),
    ])  # fmt: skip


def within(pairs: WeekPairs, quotas: Mapping[str, int]) -> np.ndarray:
    """Mask bool [P]: the pair is within a channel's quota (absent channels hold nothing)."""
    limits = np.array([quotas.get(channel, 0) for channel in pairs.channels], dtype=np.int16)
    return ((pairs.ranks > 0) & (pairs.ranks <= limits[None, :])).any(axis=1)


def channel_mask(pairs: WeekPairs, channel: str, low: int, high: int) -> np.ndarray:
    """Mask bool [P]: the channel returned the pair at a rank in (low, high]."""
    ranks = pairs.ranks[:, pairs.channels.index(channel)]
    return (ranks > low) & (ranks <= high)


# ---------------------------------------------------------------- one week


@dataclass
class WeekSums:
    """Everything one week gives, summed over its chunks.

    Attributes:
        totals: float64 [3] (chunk_totals).
        depths: float64 [n_depths, 5]: each depth of the lock (union_sums).
        rrf: float64 [n_depths]: each depth's sum of RRF hits / |L(q)|.
        base: float64 [5]: the locked union over the pairs with the outside channels.
        outside: float64 [n_outside, n_k, 6]: the locked union with the channel at K
            (union_sums), then the channel's rows within K.
        r6: float64 [n_steps, 6]: the locked union with R6 at each step's quota
            (union_sums), then R6's rows within it.
    """

    totals: np.ndarray
    depths: np.ndarray
    rrf: np.ndarray
    base: np.ndarray
    outside: np.ndarray
    r6: np.ndarray


def new_week_sums(n_depths: int, n_outside: int, settings: LockCheckSettings) -> WeekSums:
    """Zeros of every sum."""
    return WeekSums(
        totals=np.zeros(3), depths=np.zeros((n_depths, N_SUMS)), rrf=np.zeros(n_depths),
        base=np.zeros(N_SUMS), outside=np.zeros((n_outside, len(settings.outside_k), 6)),
        r6=np.zeros((len(settings.r6_steps), 6)),
    )  # fmt: skip


def read_depths(run: CeilingRun, lock: RecallLock, settings: LockCheckSettings) -> dict[str, int]:
    """Each channel's deepest rank read: its locked quota, or the deepest K outside the lock."""
    deepest = max(settings.outside_k)
    return {name: lock.quotas.get(name, deepest) for name in run.ceiling.channel_names}


def chunk_rows_of(
    run: CeilingRun, fold: str, chunk: int, depths: Mapping[str, int], chunk_ids: np.ndarray
) -> dict[str, ChannelRows]:
    """Every channel's rows of one chunk within its depth, in the order R1 ... R12."""
    rows = {}
    for channel, depth in depths.items():
        folder = run.paths.ceiling_channel_dir(fold, channel)
        rows[channel] = depth_rows(read_part_rows(folder, chunk, depth, chunk_ids), depth)
    return rows


def add_lock_chunk(
    sums: WeekSums, pairs: WeekPairs, lock: RecallLock, settings: LockCheckSettings,
    rrf: tuple[int, int],
) -> None:  # fmt: skip
    """The depths (with their RRF) and R6's steps, from the lock's channels' pairs."""
    vectors = [quota_vector(pairs.channels, dict(depth.quotas)) for depth in lock.depths]
    for position, depth in enumerate(lock.depths):
        sums.depths[position] += union_sums(pairs, within(pairs, depth.quotas))
    sums.rrf += week_rrf_hits(pairs, vectors, rrf, max(pairs.query_ids.size, 1))
    others = within(pairs, {name: q for name, q in lock.quotas.items() if name != R6})
    for position, quota in enumerate(settings.r6_steps):
        r6 = channel_mask(pairs, R6, 0, quota)
        sums.r6[position, :N_SUMS] += union_sums(pairs, others | r6)
        sums.r6[position, N_SUMS] += float(np.count_nonzero(r6))


def add_outside_chunk(
    sums: WeekSums, pairs: WeekPairs, lock: RecallLock, outside: Sequence[str],
    settings: LockCheckSettings,
) -> None:  # fmt: skip
    """The locked union alone and with each outside channel at each K, from every channel."""
    locked = within(pairs, lock.quotas)
    sums.base += union_sums(pairs, locked)
    for row, channel in enumerate(outside):
        for column, k in enumerate(settings.outside_k):
            added = channel_mask(pairs, channel, 0, k)
            sums.outside[row, column, :N_SUMS] += union_sums(pairs, locked | added)
            sums.outside[row, column, N_SUMS] += float(np.count_nonzero(added))


def week_sums(
    run: CeilingRun, fold: str, lock: RecallLock, settings: LockCheckSettings
) -> WeekSums:
    """One D week: the label sets (read recorded first), then one pass over its chunks."""
    outside = [name for name in run.ceiling.channel_names if name not in lock.quotas]
    labels = ceiling_answers(run, fold, LABEL_PART, LOCK_CHECK_LABELS_PURPOSE)
    depths = read_depths(run, lock, settings)
    for channel in depths:
        verified_folder(run.paths.ceiling_channel_dir(fold, channel))
    size = run.ceiling.query_chunk_size
    rrf = (run.union.rrf_k, run.union.rrf_top)
    sums = new_week_sums(len(lock.depths), len(outside), settings)
    for chunk in range(chunk_count(labels.query_ids.size, size)):
        first, last = chunk_rows(labels.query_ids.size, size, chunk)
        rows = chunk_rows_of(run, fold, chunk, depths, labels.query_ids[first:last])
        sub = chunk_labels(labels, first, last)
        width = max(last - first, 1)
        lock_rows = {name: rows[name] for name in depths if name in lock.quotas}
        lock_pairs = pairs_from_rows(fold, lock_rows, sub, width)
        sums.totals += chunk_totals(lock_pairs)
        add_lock_chunk(sums, lock_pairs, lock, settings, rrf)
        add_outside_chunk(sums, pairs_from_rows(fold, rows, sub, width), lock, outside, settings)
    return sums


# ---------------------------------------------------------------- the values


def values_of(sums: np.ndarray, totals: np.ndarray, rrf: float) -> dict[str, float]:
    """A union's six measures from its sums (union_sums), the totals and its RRF hits."""
    # Plain Python floats: their repr is what the tables hold.
    queries = float(totals[QUERIES])
    return {
        "candidates": float(sums[PAIRS]) / queries, "recall": float(sums[HITS]) / queries,
        "zero_hit": float(sums[ZERO]) / queries, "rrf_recall": float(rrf) / queries,
        "new_article": float(sums[NEW_HITS]) / float(totals[NEW_LABELS]),
        "no_history": float(sums[NO_HISTORY_HITS]) / float(totals[NO_HISTORY_QUERIES]),
    }  # fmt: skip


def scopes(weeks: Mapping[str, WeekSums]) -> dict[str, WeekSums]:
    """Every week, then the weeks summed ("pooled")."""
    every = list(weeks.values())
    pooled = WeekSums(
        totals=np.sum([week.totals for week in every], axis=0),
        depths=np.sum([week.depths for week in every], axis=0),
        rrf=np.sum([week.rrf for week in every], axis=0),
        base=np.sum([week.base for week in every], axis=0),
        outside=np.sum([week.outside for week in every], axis=0),
        r6=np.sum([week.r6 for week in every], axis=0),
    )
    return {**weeks, POOLED: pooled}


def table_rows(lock: RecallLock, root: Path) -> dict[int, Mapping[str, str]]:
    """Budget -> the row of the lock's table, after its sha256 is checked."""
    source = dict(lock.source or {})
    table = root / str(source["table"])
    check_file_sha256(table, str(source["table_sha256"]))
    with table.open(newline="", encoding="utf-8") as handle:
        header = handle.readline().strip().split(",")
    return {int(row["budget"]): row for row in read_rows(table, header)}


def compared(
    depth: int, measure: str, scope: str, values: tuple[float, float], tolerance: float
) -> dict[str, str]:
    """One row of lock_check.csv (values: expected, measured)."""
    expected, measured = values
    difference = abs(measured - expected) / abs(expected) if expected else abs(measured)
    return {
        "depth": str(depth), "measure": measure, "scope": scope, "expected": repr(expected),
        "measured": repr(measured), "relative_difference": repr(difference),
        "status": OK if difference <= tolerance else DIFFERS,
    }  # fmt: skip


def quota_rows(
    lock: RecallLock, channels: Sequence[str], rows: Mapping[int, Mapping[str, str]]
) -> list[dict[str, str]]:
    """Each depth's quotas against its row of the table (exact)."""
    out = []
    for depth in lock.depths:
        for channel in channels:
            expected = int(rows[depth.budget][f"q_{channel}"])
            measured = int(depth.quotas.get(channel, 0))
            out.append(compared(depth.budget, f"q_{channel}", "", (expected, measured), 0.0))
    return out


def check_rows(
    run: CeilingRun, lock: RecallLock, weeks: Mapping[str, WeekSums], tolerance: float
) -> list[dict[str, str]]:
    """lock_check.csv: the quotas, then every depth, measure and scope against the table."""
    rows = table_rows(lock, run.paths.project_root)
    out = quota_rows(lock, run.ceiling.channel_names, rows)
    for position, depth in enumerate(lock.depths):
        for scope, sums in scopes(weeks).items():
            values = values_of(sums.depths[position], sums.totals, sums.rrf[position])
            suffix = "" if scope == POOLED else f"_{scope}"
            for measure in MEASURES:
                expected = float(rows[depth.budget][f"{measure}{suffix}"])
                out.append(compared(depth.budget, measure, scope, (expected, values[measure]),
                                    tolerance))  # fmt: skip
    return out


def gain_row(
    names: tuple[str, str, int, int, str], before: np.ndarray, after: np.ndarray,
    totals: np.ndarray, rows: float,
) -> dict[str, str]:  # fmt: skip
    """One row of outside_lock.csv: the union from `before` to `after` (union_sums each).

    Args:
        names: (kind, channel, k_from, k, scope).
        before: The union's sums before the rows are added.
        after: Its sums after.
        totals: chunk_totals summed over the scope.
        rows: The channel's rows in (k_from, k], summed over the scope.
    """
    kind, channel, k_from, k, scope = names
    # Plain Python floats: their repr is what the table holds.
    queries = float(totals[QUERIES])
    added = float(after[PAIRS] - before[PAIRS]) / queries
    gain = float(after[HITS] - before[HITS]) / queries
    new_gain = float(after[NEW_HITS] - before[NEW_HITS]) / float(totals[NEW_LABELS])
    no_history = after[NO_HISTORY_HITS] - before[NO_HISTORY_HITS]
    no_history_gain = float(no_history) / float(totals[NO_HISTORY_QUERIES])
    return {
        "kind": kind, "channel": channel, "k_from": str(k_from), "k": str(k), "scope": scope,
        "queries": str(int(queries)), "rows_per_query": repr(float(rows) / queries),
        "added_per_query": repr(added), "recall_gain": repr(gain),
        "gain_per_100": repr(100.0 * gain / added) if added else "",
        "new_article_gain": repr(new_gain), "no_history_gain": repr(no_history_gain),
    }  # fmt: skip


def outside_rows(
    run: CeilingRun, lock: RecallLock, weeks: Mapping[str, WeekSums], settings: LockCheckSettings
) -> list[dict[str, str]]:
    """outside_lock.csv: each outside channel at each K, then R6's steps; pooled first."""
    outside = [name for name in run.ceiling.channel_names if name not in lock.quotas]
    every = scopes(weeks)
    # Pooled first, then the weeks in their order.
    ordered = {POOLED: every[POOLED], **{name: every[name] for name in weeks}}
    out = []
    for row, channel in enumerate(outside):
        for column, k in enumerate(settings.outside_k):
            for scope, sums in ordered.items():
                after = sums.outside[row, column]
                names = ("outside", channel, 0, k, scope)
                out.append(gain_row(names, sums.base, after[:N_SUMS], sums.totals, after[N_SUMS]))
    steps = settings.r6_steps
    for position in range(1, len(steps)):
        for scope, sums in ordered.items():
            before, after = sums.r6[position - 1], sums.r6[position]
            names = ("r6_step", R6, steps[position - 1], steps[position], scope)
            rows = after[N_SUMS] - before[N_SUMS]
            out.append(gain_row(names, before[:N_SUMS], after[:N_SUMS], sums.totals, rows))
    return out


# ---------------------------------------------------------------- the job


def check_lock_against(run: CeilingRun, lock: RecallLock) -> None:
    """The lock must hold depths and name this run's state as the D weeks' files.

    Raises:
        ValueError: Otherwise.
    """
    if not lock.depths:
        raise ValueError("the lock holds no depths")
    if lock.ceiling_state != run.ceiling.state:
        raise ValueError(f"the lock's D weeks are in {lock.ceiling_state}, not {run.ceiling.state}")
    if lock.depths[-1].quotas != lock.quotas or any(
        name not in run.ceiling.channel_names for name in lock.quotas
    ):
        raise ValueError("the lock's deepest depth must be its union of the twelve's channels")
    if R6 not in lock.quotas:
        raise ValueError("the lock's union must hold R6")


def run_lock_check(run: CeilingRun, lock: RecallLock, settings: LockCheckSettings) -> bool:
    """Both tables of the check, written once; True if every row of lock_check.csv is ok.

    Raises:
        ValueError: If the lock does not fit this run (check_lock_against), or R6's last step
            is not its locked quota.
        RuntimeError: If the true peak passed the memory line (after the tables).
    """
    check_lock_against(run, lock)
    if settings.r6_steps[-1] != lock.quotas[R6]:
        raise ValueError(f"R6's steps must end at its locked quota {lock.quotas[R6]}")
    torch.set_num_threads(run.base.num_threads)
    weeks = {}
    for fold in run.ceiling.folds:
        started = time.perf_counter()
        weeks[fold] = week_sums(run, fold, lock, settings)
        LOGGER.info("%s: done in %.1f s", fold, time.perf_counter() - started)
    checks = check_rows(run, lock, weeks, settings.relative_tolerance)
    table = run.paths.diagnosis_table_file
    write_new_table(table(LOCK_CHECK_TABLE), LOCK_CHECK_COLUMNS, checks)
    write_new_table(table(OUTSIDE_TABLE), OUTSIDE_COLUMNS, outside_rows(run, lock, weeks, settings))
    peak = read_process_peak_memory().process_max_rss_gb
    LOGGER.info("lock check: true peak %.2f GB", peak)
    if peak > run.runtime.memory_limit_gb:
        raise RuntimeError(
            f"the lock check: true peak {peak:.2f} GB is above the memory line "
            f"{run.runtime.memory_limit_gb} GB; the run stops for the user"
        )
    return all(row["status"] == OK for row in checks)
