"""The top-300 panels of F1-F4 (v2-s3-m2; docs/proposal.md §5.9; LightGBM side).

For each F week the lock's model (configs/v2/prerank.lock.yaml; trained on the four weeks
before the week) scores every candidate of the week's table, part by part of m0's table, at the
lock's trees (one block: hmrec.preranking.lgb_search.block_scores). Of each query, the rows
with depth <= the locked depth are ranked by score DESC, article_idx ASC (a NaN score last;
hmrec.preranking.search_measure.order_keys) and the first `cut` are the query's panel:

    panel row   query_id, article_idx (the table's dtypes), score (float32, the model's raw
                score at the lock's trees), rank (int16, 1 = the best)
    files       one per part of the table (the part's queries, by query then rank), next to
                the week's record; written once (a committed week is not computed again)

The checks of each week, before its panel is committed (any failure stops the job):

    model       the model file's sha256 is the lock's
    scoring     the measure's sums of the scores at (trees, depth, cut) equal, as written, the
                model run's record of the week (the same model, table and measure)
    panel       read back: no repeated pair; per query the ranks are 1..n; n = min(cut, the
                query's rows at the depth), so at most `cut`; the queries are those with a row
                at the depth. Recall@cut, the new-article hits and the no-history recall
                computed from the panel and the week's labels (a join, summed per query)
                equal the record's: the hits exactly, the sums within the search's tolerance
                (another order of summation)

LightGBM side: this module never imports torch (AGENTS.md §5).
"""

import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl

from hmrec.csv_records import read_rows
from hmrec.locks import file_sha256
from hmrec.preranking.columns import ARTICLE_IDX, QUERY_ID
from hmrec.preranking.lgb_search import MODEL_FILE, block_scores
from hmrec.preranking.measure import WeekSums
from hmrec.preranking.panel_plan import LockedModel
from hmrec.preranking.prerank_lock import PrerankLock
from hmrec.preranking.search_context import SearchRun
from hmrec.preranking.search_job import (
    RESULTS,
    LocalCopies,
    TargetClock,
    answers_labels,
    finish_run,
    require_machine,
    run_targets,
    score_table,
    search_sum_rows,
    staged_folder,
    timing_rows,
)
from hmrec.preranking.search_measure import PartRows, add_scored, order_keys, top_masks
from hmrec.preranking.search_plan import LIGHTGBM, LgbConfig, RunSpec
from hmrec.preranking.search_records import SEARCH_SUM_COLUMNS, SUMS, table_file, usd_per_hour
from hmrec.preranking.training_rows import tracked_step
from hmrec.r6_search.records import verified_folder
from hmrec.recall_diagnosis.records import write_new_table
from hmrec.recall_search.measure import WeekLabels
from hmrec.union_search.pairs import LABEL_KEY_BITS
from hmrec.union_search.parts import part_files, part_name

SCORE, RANK = "score", "rank"
CHECKS = "panel_checks"
CHECK_COLUMNS = (
    "run", "week", "model_run", "model_sha256", "trees", "depth", "cut", "queries",
    "queries_with_rows", "rows", "max_rows_per_query", "recall_sum", "record_recall_sum",
    "new_hits", "record_new_hits", "nohist_recall_sum", "record_nohist_recall_sum",
    "largest_relative_difference", "passed",
)  # fmt: skip


def panel_rows(rows: PartRows, scores: np.ndarray, depth: int, cut: int) -> np.ndarray:
    """int64 [n]: the part's rows in the panel, by query then rank (see the module docstring).

    Args:
        rows: The part's rows (hmrec.preranking.search_measure.PartRows).
        scores: float32 [N]: the scores of the part's rows.
        depth: The locked depth.
        cut: The rows kept per query.
    """
    keys = order_keys(scores, rows.articles)
    mask = top_masks(rows, keys, rows.depth <= depth, [cut])[cut]
    kept = np.flatnonzero(mask)
    order = np.lexsort((keys[kept], rows.query_row[kept]))
    return kept[order]


def ranks_of(query_row: np.ndarray) -> np.ndarray:
    """int16 [n]: 1, 2, ... within each run of equal query rows (rows grouped by query)."""
    starts = np.flatnonzero(np.r_[True, query_row[1:] != query_row[:-1]])
    lengths = np.diff(np.r_[starts, query_row.size])
    return (np.arange(query_row.size) - np.repeat(starts, lengths) + 1).astype(np.int16)


def panel_frame(keys: pl.DataFrame, rows: PartRows, scores: np.ndarray, at: tuple[int, int]) -> (
    pl.DataFrame
):  # fmt: skip
    """The panel of one part: query_id, article_idx, score, rank (at: the depth, the cut)."""
    depth, cut = at
    kept = panel_rows(rows, scores, depth, cut)
    frame = keys.select(QUERY_ID, ARTICLE_IDX)[kept]
    return frame.with_columns(pl.Series(SCORE, scores[kept], dtype=pl.Float32),
                              pl.Series(RANK, ranks_of(rows.query_row[kept])))  # fmt: skip


class PanelScorer:
    """Scores each part at the lock's trees, adds its sums, and writes its panel."""

    def __init__(self, booster: lgb.Booster, lock: PrerankLock, staged: Path, threads: int) -> (
        None
    ):  # fmt: skip
        """Hold the model, the lock and the staging folder of the week's panel."""
        self.booster = booster
        self.lock = lock
        self.staged = staged
        self.threads = threads
        self.parts = 0
        self.expected_rows = 0
        self.expected_queries = 0

    def __call__(
        self, values: np.ndarray, keys: pl.DataFrame, rows: PartRows, sums: WeekSums,
        clock: TargetClock,
    ) -> None:  # fmt: skip
        """Score the part, add its sums at (trees, depth, cut), write its panel."""
        model = self.lock.model
        (scores,), (seconds,) = block_scores(self.booster, values, [model.trees], self.threads)
        clock.score[model.trees] = clock.score.get(model.trees, 0.0) + seconds
        started = time.perf_counter()
        add_scored(sums, rows, (str(model.trees), scores), ([model.depth], [self.lock.cut]))
        panel = panel_frame(keys, rows, scores, (model.depth, self.lock.cut))
        panel.write_parquet(self.staged / part_name(self.parts))
        at_depth = np.bincount(rows.query_row[rows.depth <= model.depth],
                               minlength=int(rows.query_row[-1]) + 1)  # fmt: skip
        self.expected_rows += int(np.minimum(at_depth, self.lock.cut).sum())
        self.expected_queries += int(np.count_nonzero(at_depth))
        self.parts += 1
        clock.measure += time.perf_counter() - started


def record_sums(run: SearchRun, model: LockedModel, target: str, cut: int) -> dict[str, str]:
    """The model run's sums row of the week at (trees, depth, cut).

    Raises:
        ValueError: If there is not exactly one such row.
    """
    path = table_file(run.paths.state_root / RESULTS, SUMS, model.run)
    key = (str(model.trees), str(model.depth), str(cut))
    rows = [row for row in read_rows(path, SEARCH_SUM_COLUMNS)
            if row["week"] == target and (row["point"], row["depth"], row["k"]) == key]  # fmt: skip
    if len(rows) != 1:
        raise ValueError(f"{model.run} has no single sums row of {target} at {key}")
    return rows[0]


def same_as_record(
    sums: Sequence[Mapping[str, str]], record: Mapping[str, str], at: tuple[int, int, int]
) -> str:
    """The job's sums at (trees, depth, cut) must be the record's, as written.

    Raises:
        ValueError: If they differ (another model, table or measure).
    """
    key = tuple(str(value) for value in at)
    mine = [row for row in sums if (row["point"], row["depth"], row["k"]) == key]
    fields = ("queries", "recall_sum", "new_hits", "nohist_recall_sum")
    if len(mine) != 1 or any(mine[0][field] != record[field] for field in fields):
        raise ValueError(f"{record['week']}: the scoring differs from {record['run']}'s record")
    return f"{record['week']} at {at} = {record['run']}'s record"


def panel_shape(panel: pl.DataFrame, expected: tuple[int, int], cut: int) -> int:
    """Check the panel's rows (see the module docstring); returns the most rows of a query.

    Args:
        panel: The week's panel.
        expected: (the rows, the queries) the panel must hold.
        cut: The rows kept per query.

    Raises:
        ValueError: If a check fails.
    """
    rows, queries = expected
    per_query = panel.group_by(QUERY_ID).agg(
        pl.len().alias("n"), pl.col(RANK).min().alias("low"), pl.col(RANK).max().alias("high"),
        pl.col(RANK).n_unique().alias("distinct"),
    )  # fmt: skip
    if panel.height != rows or per_query.height != queries:
        raise ValueError(f"the panel holds {panel.height} rows of {per_query.height} queries, "
                         f"expected {rows} of {queries}")  # fmt: skip
    if panel.select(QUERY_ID, ARTICLE_IDX).is_duplicated().any():
        raise ValueError("the panel repeats a (query, article) pair")
    bad = per_query.filter((pl.col("low") != 1) | (pl.col("high") != pl.col("n"))
                           | (pl.col("distinct") != pl.col("n")) | (pl.col("n") > cut))  # fmt: skip
    if bad.height:
        raise ValueError(f"{bad.height} queries have ranks that are not 1..n or more than {cut}")
    return int(per_query["n"].to_numpy().max())


def panel_sums(panel: pl.DataFrame, labels: WeekLabels) -> tuple[float, int, float]:
    """(recall_sum, new_hits, nohist_recall_sum) of the panel against the week's labels.

    Recall of a query = its labels in the panel / its labels; the sums are over the queries
    (a join of the panel's pairs with the labels, then per query).

    Raises:
        ValueError: If a query of the panel is not one of the week's queries.
    """
    keys = (panel[QUERY_ID].to_numpy().astype(np.int64) << LABEL_KEY_BITS) | panel[
        ARTICLE_IDX
    ].to_numpy().astype(np.int64)
    pairs = pl.DataFrame({QUERY_ID: panel[QUERY_ID].cast(pl.Int64), "__key": keys})
    label_frame = pl.DataFrame({"__key": labels.label_keys, "__new": labels.new_article})
    hits = pairs.join(label_frame, on="__key", how="inner").group_by(QUERY_ID).agg(
        pl.len().alias("__hits"), pl.col("__new").sum().alias("__new_hits"))  # fmt: skip
    queries = pl.DataFrame({QUERY_ID: labels.query_ids.astype(np.int64),
                            "__labels": labels.labels_per_query,
                            "__no_history": labels.no_history})  # fmt: skip
    if pairs.join(queries, on=QUERY_ID, how="anti").height:
        raise ValueError("a query of the panel is not one of the week's queries")
    joined = hits.join(queries, on=QUERY_ID, how="inner")
    recall = joined["__hits"].cast(pl.Float64) / joined["__labels"].cast(pl.Float64)
    no_history = recall.filter(joined["__no_history"])
    return float(recall.sum()), int(joined["__new_hits"].sum()), float(no_history.sum())


def check_panel(
    run: SearchRun, folder: Path, labels: WeekLabels, check: tuple[dict[str, str], PanelScorer]
) -> dict[str, str]:
    """Read the week's panel back and check it (see the module docstring); its check row.

    Args:
        run: The job.
        folder: The staged panel.
        labels: The week's labels.
        check: (the model run's sums row at (trees, depth, cut), the week's scorer).

    Raises:
        ValueError: If a check fails.
    """
    record, scorer = check
    panel = pl.concat([pl.read_parquet(path) for path in part_files(folder)])
    largest = panel_shape(panel, (scorer.expected_rows, scorer.expected_queries), scorer.lock.cut)
    recall_sum, new_hits, nohist_sum = panel_sums(panel, labels)
    theirs = (float(record["recall_sum"]), float(record["nohist_recall_sum"]))
    mine = (recall_sum, nohist_sum)
    differences = [abs(value - other) / max(abs(other), 1e-300)
                   for value, other in zip(mine, theirs, strict=True)]  # fmt: skip
    same_hits = new_hits == int(record["new_hits"])
    passed = max(differences) <= run.settings.measure.r6_check_tolerance and same_hits
    if not passed:
        raise ValueError(f"{record['week']}: the panel gives {recall_sum}, {new_hits}, "
                         f"{nohist_sum}; the record {record}")  # fmt: skip
    model = scorer.lock.model
    return {
        "week": record["week"], "model_run": model.run, "trees": str(model.trees),
        "depth": str(model.depth), "cut": str(scorer.lock.cut), "queries": record["queries"],
        "queries_with_rows": str(scorer.expected_queries), "rows": str(panel.height),
        "max_rows_per_query": str(largest), "recall_sum": repr(recall_sum),
        "record_recall_sum": record["recall_sum"], "new_hits": str(new_hits),
        "record_new_hits": record["new_hits"], "nohist_recall_sum": repr(nohist_sum),
        "record_nohist_recall_sum": record["nohist_recall_sum"],
        "largest_relative_difference": repr(max(differences)), "passed": str(passed),
    }  # fmt: skip


def locked_booster(run: SearchRun, lock: PrerankLock, target: str) -> tuple[lgb.Booster, str]:
    """The lock's model of the week.

    Its folder is checked against its record, and its file's sha256 against the lock.

    Raises:
        ValueError: If the model file's sha256 is not the lock's.
    """
    folder = verified_folder(run.paths.prerank_search_dir(lock.model.run, target))
    sha256 = file_sha256(folder / MODEL_FILE)
    if sha256 != lock.model_sha256[target]:
        raise ValueError(f"{folder / MODEL_FILE}: sha256 {sha256}, the lock's "
                         f"{lock.model_sha256[target]}")  # fmt: skip
    return lgb.Booster(model_file=str(folder / MODEL_FILE)), sha256


def panel_target(
    run: SearchRun, spec: RunSpec, lock: PrerankLock, where: tuple[str, LocalCopies]
) -> tuple[Path, dict[str, Any]]:
    """The panel of one F week, checked (see the module docstring).

    Args:
        run: The job.
        spec: The panels' run (its configuration: the locked one).
        lock: The lock.
        where: (the F week, its local copies).
    """
    target, copies = where
    config = spec.config
    assert isinstance(config, LgbConfig)
    memory: list[dict[str, str]] = []
    clock = TargetClock()
    labels = answers_labels(run, spec, target)
    booster, sha256 = locked_booster(run, lock, target)
    staged = staged_folder(run, spec, target)
    scorer = PanelScorer(booster, lock, staged, run.prerank.base.num_threads)
    names = run.prerank.columns.of_groups(config.groups)
    with tracked_step(run.prerank, LIGHTGBM, f"{target} panel", memory) as note:
        table = score_table(run, target, labels, scorer, (names, clock, copies))
        note.rows = table.rows
    model = lock.model
    clock.train = {model.trees: 0.0}
    sums = search_sum_rows(spec, target, table.sums, LIGHTGBM)
    record = record_sums(run, model, target, lock.cut)
    same = same_as_record(sums, record, (model.trees, model.depth, lock.cut))
    with tracked_step(run.prerank, LIGHTGBM, f"{target} check", memory) as note:
        check = check_panel(run, staged, labels, (record, scorer))
        note.rows = int(check["rows"])
    extra = {"clock": clock, "train_rows": 0, "train_queries": 0, "score_rows": table.rows,
             "gpu_peak_memory_gb": "", "library": f"lightgbm {lgb.__version__}",
             "usd_per_hour": usd_per_hour(run.prices, run.prerank.runtime)}  # fmt: skip
    return staged, {
        "sums": sums, "timing": timing_rows(run, spec, target, extra), "memory": memory,
        "check": f"{table.check}; {same}", "model_sha256": sha256,
        "panel_check": {"run": spec.name, **check, "model_sha256": sha256},
    }  # fmt: skip


def finish_panels(run: SearchRun, spec: RunSpec, records: Sequence[Mapping[str, Any]]) -> None:
    """The panels' check table (one row per week), then the run's tables (its record last).

    A job resumed after the check table was written finds the same rows there.

    Raises:
        ValueError: If an existing check table holds other rows.
    """
    rows = [{column: str(record["panel_check"][column]) for column in CHECK_COLUMNS}
            for record in records]  # fmt: skip
    path = table_file(run.paths.state_root / RESULTS, CHECKS, spec.name)
    if path.exists():
        if read_rows(path, CHECK_COLUMNS) != rows:
            raise ValueError(f"{path} holds other rows than the committed weeks' checks")
    else:
        write_new_table(path, CHECK_COLUMNS, rows)
    finish_run(run, spec, records)


def run_panels(run: SearchRun, spec: RunSpec, lock: PrerankLock) -> None:
    """Every F week's panel (a committed week is not computed again), then the tables.

    Raises:
        ValueError: If the run is not the lock's panels' run, the state not the lock's, or the
            locked configuration's columns not the lock's.
    """
    require_machine(run, run.settings.lightgbm.machine, "cpu")
    config = spec.config
    assert isinstance(config, LgbConfig)
    if spec.name != lock.panels_run:
        raise ValueError(f"the lock's panels are written by {lock.panels_run}, not {spec.name}")
    if run.paths.state_root != run.paths.other_state_root(lock.state):
        raise ValueError(f"the lock's model and panels are in {lock.state}")
    if tuple(run.prerank.columns.of_groups(config.groups)) != lock.columns:
        raise ValueError("the configuration's columns are not the lock's")
    records = run_targets(
        run, spec, lambda target, copies: panel_target(run, spec, lock, (target, copies))
    )
    finish_panels(run, spec, records)
