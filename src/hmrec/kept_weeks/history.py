"""The history of the score sources' signals: the vectors and the tables (v2-s6-m3, part D).

For every kept week, what a tick of that week would have recorded, by the tick's own functions
(hmrec.tick_v2.score_sources, .score_signals, .recall_sums), so a tick's value and its history mean
the same:

    vectors   D2-T3: broken vectors, R5's norm, the cosines and the neighbour overlaps against the
              week before (history_vectors.csv)
    tables    the PSI's bin edges (the reference week's deciles), every week's counts
              (history_bins.csv), the PSI of F2-T3 (history_psi.csv), and the strength of F1-V4
              (history_strength.csv; label reads, each recorded first)
    losses    R6's from the checkpoints' metadata (hmrec.kept_weeks.history_torch)
    gains     the models' gain shares (hmrec.kept_weeks.history_lgb)

A table's folder is copied to the local disk once, checked against its record there, and removed
before the next week's is copied, so the bucket's mount is read once per file. Only the four score
columns are read from it, one part at a time.

This module imports neither torch nor lightgbm.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import polars as pl

from hmrec.data.metadata import scan_processed_parquet
from hmrec.kept_weeks.answers import history_answers
from hmrec.kept_weeks.history_context import HistoryRun, value_rows, write_once
from hmrec.logging_utils import get_logger
from hmrec.preranking.columns import DEPTH
from hmrec.preranking.search_job import local_copies
from hmrec.tick_v2.recall_sums import VALUE_COLUMNS, strength_rows
from hmrec.tick_v2.score_signals import HISTOGRAM_COLUMNS, histogram_rows
from hmrec.tick_v2.score_sources import (
    Definitions,
    decile_edges,
    probe_articles,
    psi,
    table_histograms,
    update_values,
)
from hmrec.union_search.parts import part_files

LOGGER = get_logger("kept_weeks.history")

VECTORS, LOSSES, TABLES, GAINS = "vectors", "losses", "tables", "gains"
STEPS = (VECTORS, LOSSES, TABLES, GAINS)
BINS, PSI, STRENGTH = "bins", "psi", "strength"

Edges = Mapping[str, tuple[float, ...]]


# ---------------------------------------------------------------- the vectors


def run_vectors(run: HistoryRun) -> None:
    """history_vectors.csv: every update signal but the loss, one week pair after another."""
    paths, preprocess = run.own.paths, run.own.preprocess
    transactions = scan_processed_parquet(
        paths.transactions_file, paths.processed_metadata_file, preprocess
    )
    rows = []
    for week in run.settings.weeks[1:]:
        before = run.settings.before(week)
        anchor = run.own.manifest.get(week).anchor
        # The purchases of the 28 days before the week's anchor, as a tick at that anchor sees them.
        probe = probe_articles(transactions, anchor, preprocess.day_zero, run.definitions.probe)
        values = update_values(run.vectors(before), run.vectors(week), probe, run.definitions)
        rows += value_rows(week, before, values)
        LOGGER.info("%s against %s: %d values over %d probe articles", week, before, len(values),
                    probe.size)  # fmt: skip
    run.write_values(VECTORS, rows)


# ---------------------------------------------------------------- the tables


def reference_edges(parts: Sequence[Path], definitions: Definitions) -> Edges:
    """Each score column's inner bin edges: the deciles of a table's present values.

    Args:
        parts: The parts of the reference week's table (checked by the caller).
        definitions: The columns, the bins and the depth.
    """
    edges = {}
    for column in definitions.columns.values():
        rows = pl.concat([pl.read_parquet(part, columns=[column, DEPTH]) for part in parts])
        kept = rows.filter(pl.col(DEPTH) <= definitions.depth)
        edges[column] = decile_edges(kept[column].fill_null(float("nan")).to_numpy(),
                                     definitions.bins)  # fmt: skip
    return edges


def psi_rows(
    run: HistoryRun, counts: Mapping[str, Mapping[str, np.ndarray]]
) -> list[dict[str, str]]:
    """The PSI of every column against the week before, for every week that has one.

    counts: week -> column -> its histogram.
    """
    rows = []
    for week in run.settings.psi_weeks:
        before = run.settings.before(week)
        values = {f"{PSI}:{column}": psi(counts[before][column], counts[week][column],
                                         run.definitions.psi_floor)
                  for column in run.definitions.columns.values()}  # fmt: skip
        rows += value_rows(week, before, values)
    return rows


def run_tables(run: HistoryRun) -> None:
    """The bins, the PSI and the strength (see the module docstring)."""
    settings, definitions = run.settings, run.definitions
    reference = settings.reference_week
    # The reference week first: its deciles are the edges every week is counted with.
    order = [reference, *(week for week in settings.table_weeks if week != reference)]
    edges: Edges = {}
    counts: dict[str, dict[str, np.ndarray]] = {}
    strengths: list[dict[str, str]] = []
    for week in order:
        with local_copies() as copies:
            parts = part_files(copies.folder(run.folder(settings.table_folder(week))))
            if week == reference:
                edges = reference_edges(parts, definitions)
            counts[week] = table_histograms(parts, edges, definitions.depth)
            if week in settings.strength_weeks:
                answers = history_answers(run.own, week)
                strengths += strength_rows(week, parts, answers.labels,
                                           list(definitions.columns.values()),
                                           definitions.strength_k, definitions.depth)  # fmt: skip
            LOGGER.info("%s: %d bytes copied and checked in %.1f s", week, copies.bytes,
                        copies.seconds)  # fmt: skip
    bins = [row for week in settings.table_weeks
            for row in histogram_rows(week, counts[week], edges)]  # fmt: skip
    write_once(run.table_file(BINS), HISTOGRAM_COLUMNS, bins)
    run.write_values(PSI, psi_rows(run, counts))
    write_once(run.table_file(STRENGTH), VALUE_COLUMNS, strengths)
