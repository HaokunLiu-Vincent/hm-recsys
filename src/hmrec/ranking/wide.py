"""The ranker's wide table of one panel week (v2-s4-m0, item 5; docs/proposal.md §5.10).

One CPU part job per week of F1-F4 and V1-V4 (scripts/v2_rank_wide.py). The rows are exactly
the pairs of the week's top-300 panel (F weeks: v2-s3-m2's m2-panels; V weeks: m0-panels of
stage 4), and every column is configs/v2/ranking_columns.yaml's, built at the week's anchor:

    prerank_table   the channel columns, the two dots and F1 from the week's pre-ranking table
                    (F weeks: stage 3's state; V weeks: stage 4's), the row of the pair
    panel           F2: the panel's score and rank
    v1_code         groups C, D and E and the four similarity features of v1 (hmrec.features,
                    by import), with v1's settings except the history of 50 purchases
    r1_code         pop_bucket_score: R1's S(g, i) table of the week (v1's locked R1, from
                    PopularityChannel.generate_with_bucket_scores, one computation)
    r8_code, r10_code   F3 (hmrec.ranking.f3)

The week's tables (v1's article, customer and customer-by-article tables, the histories, the
similarity vectors, R1's, R8's and R10's week) are built once; then each part of the panel (its
5,000 queries) is assembled, checked and written:

    rows       exactly the panel's pairs, sorted by (query_id, article_idx); no null value
    shared     the columns v1's code computes that the pre-ranking table also holds are equal
               (configs/v2/ranking.yaml: shared_with_prerank_table), value for value, except the
               float sums (float_sums: float64 sums or means of a multi-threaded group_by), which
               may differ by one float32 rounding (1e-6 relative); the not bit-equal values of
               each column are recorded
    R1         pop_bucket_score equals pop_score where R1 returns the pair (within 1e-5); the
               week's frozen R1 file has no fill-in row (pop_is_fallback = 1): its flag says
               nothing pop_rank does not (the user's decision 5 of 2026-12-07)
    R6         the week's article vectors have norm 1 (v1's check of the tt_sim features)
    F3         on the first part, every panel pair the channel's own output returns has the
               channel's score

The parts go to ranking/{week}/wide/ of stage 4's state (one per panel part, the record
written last) with the column statistics (wide_stats_{week}.csv). No label is read.

This module imports neither torch nor lightgbm.
"""

import time
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from hmrec.config import load_features_config
from hmrec.csv_records import append_row
from hmrec.data.histories import recent_purchase_histories
from hmrec.features.base import AGE_BUCKET, CUSTOMER_IDX, FoldData, HistoryArrays, history_rows
from hmrec.features.dense import (
    POP_BUCKET_SCORE,
    DenseSources,
    add_dense_features,
    add_history_similarity_features,
    similarity_vectors,
)
from hmrec.features.item import build_item_table
from hmrec.features.user import build_user_table
from hmrec.features.user_item import UserItemTables, add_user_item_features, build_user_item_tables
from hmrec.frozen_candidates.week import v1_channel, v1_inputs, v2_inputs
from hmrec.logging_utils import get_logger
from hmrec.memory import read_process_peak_memory
from hmrec.preranking.context import CATEGORY_CODES_KEY, PrerankRun, frozen_view
from hmrec.preranking.lookups import read_category_codes
from hmrec.preranking.sources import r5_factors, r6_vectors, week_queries
from hmrec.preranking.week import fold_data
from hmrec.r6_search.records import (
    commit_folder,
    output_is_done,
    output_record,
    part_table_file,
    verified_folder,
)
from hmrec.ranking.columns import KEYS, check_wide_frame
from hmrec.ranking.context import RankingRun, prerank_view
from hmrec.ranking.f3 import (
    R8_PAIR_SCORE,
    R10_PAIR_SCORE,
    R8Week,
    R10Week,
    channel_agreement,
    prepare_r8,
    prepare_r10,
    with_f3,
)
from hmrec.ranking.settings import FloatSums
from hmrec.ranking.steps import PANELS_RUN
from hmrec.ranking.trace import carried
from hmrec.recall.base import ARTICLE_IDX, QUERY_ID
from hmrec.recall.r1_popularity import IS_FALLBACK, PopularityChannel
from hmrec.recall_diagnosis.records import write_new_table
from hmrec.recall_v2.r8_category_pop import R8CategoryPopChannel
from hmrec.recall_v2.r10_transition import TransitionChannel
from hmrec.recall_v2.settings import R8Config, R10Config, parse_channel_config
from hmrec.union_search.parts import part_files, part_name
from hmrec.v2_runtime import RUNTIME_COLUMNS

LOGGER = get_logger("ranking.wide")

# The pre-ranking table's copy of a shared column, kept until it is compared. Not "__": v1's
# add_user_item_features drops every column whose name starts with "__".
PRE = "pre__"
DEPTH = "depth"
PANEL_SCORE, PANEL_RANK = "prerank_score", "prerank_rank"
WIDE, TABLE = "wide", "table"
R1 = "r1_popularity"
STATS_COLUMNS = (
    "week", "column", "group", "rows", "missing", "missing_rate", "min", "max", "mean",
)  # fmt: skip


@dataclass(frozen=True)
class WeekTables:
    """Everything the parts of a week are assembled from (built once per week).

    Attributes:
        queries: One row per query: query_id, customer_idx (int32).
        customers: One row per customer: customer_idx, age_bucket.
        item: v1's article table (group C), one row per article.
        user: v1's customer table (group D, its snapshot columns dropped later).
        user_item: v1's customer-by-article aggregates (group E).
        dense: v1's group-B sources: v2's R6 and R5 of the week, R1's S(g, i), the image and
            text history vectors, the histories of 50.
        r8: R8's week (F3).
        r10: R10's week (F3).
        inputs: The week's v2 inputs (R8 and R10 read them; the F3 check runs the channels).
    """

    queries: pl.DataFrame
    customers: pl.DataFrame
    item: pl.DataFrame
    user: pl.DataFrame
    user_item: UserItemTables
    dense: DenseSources
    r8: R8Week
    r10: R10Week
    inputs: Any


def load_embedding(
    vectors_file: Path, mask_file: Path, n_articles: int
) -> tuple[np.ndarray, np.ndarray]:
    """One embedding matrix float32 [n_articles, dim] and its mask bool [n_articles] (v1's read).

    Raises:
        ValueError: If the dtype or a shape is not as expected.
    """
    vectors = np.load(vectors_file, allow_pickle=False)
    mask = np.load(mask_file, allow_pickle=False)
    if vectors.dtype != np.float32 or vectors.shape[0] != n_articles or mask.shape != (n_articles,):
        raise ValueError(
            f"{vectors_file}: expected float32 [{n_articles}, dim] with a mask "
            f"[{n_articles}], got {vectors.dtype} {vectors.shape}, {mask.shape}"
        )
    return vectors, mask.astype(np.bool_)


def check_unit_norms(vectors: np.ndarray, tolerance: float, label: str) -> tuple[float, float]:
    """(the smallest, the largest) row norm; fail unless every row has norm 1 within tolerance.

    Raises:
        ValueError: If a row's norm is off 1 by more than the tolerance.
    """
    norms = np.linalg.norm(vectors, axis=1)
    if norms.size and float(np.abs(norms - 1.0).max()) > tolerance:
        raise ValueError(f"{label}: vectors are not L2-normalised ({norms.min()} .. {norms.max()})")
    return (float(norms.min()), float(norms.max())) if norms.size else (1.0, 1.0)


def selected_config(run: RankingRun, channel: str) -> R8Config | R10Config:
    """The channel's selected configuration (configs/v2/recall_selected.yaml), with its quota."""
    selected = yaml.safe_load(run.paths.recall_selected_file.read_text(encoding="utf-8"))
    config = parse_channel_config(channel, selected["channels"][channel]["config"],
                                  f"the selected {channel}")  # fmt: skip
    if not isinstance(config, R8Config | R10Config):
        raise TypeError(f"{channel} is not R8 or R10")
    return config


def r8_channel(run: RankingRun) -> R8CategoryPopChannel:
    """R8 with its selected configuration, built as part C built R7-R11."""
    config = selected_config(run, run.settings.wide.r8)
    if not isinstance(config, R8Config):
        raise TypeError(f"{run.settings.wide.r8} is not R8")
    return R8CategoryPopChannel(config, run.settings.query_chunk_size,
                                run.base.chunking.pair_chunk_size)  # fmt: skip


def r10_channel(run: RankingRun) -> TransitionChannel:
    """R10 with its selected configuration, built as part C built R7-R11."""
    config = selected_config(run, run.settings.wide.r10)
    if not isinstance(config, R10Config):
        raise TypeError(f"{run.settings.wide.r10} is not R10")
    return TransitionChannel(
        config,
        run.base.chunking.item_chunk_size,
        run.settings.query_chunk_size,
        run.base.chunking.pair_chunk_size,
    )


def history_arrays(data: FoldData, length: int) -> HistoryArrays:
    """The query customers' last `length` purchases before the anchor (R6's function)."""
    customers = data.query_customers
    history, mask = recent_purchase_histories(
        data.transactions, customers, data.anchor, data.day_zero, length,
        padding_idx=data.articles.height,
    )  # fmt: skip
    return HistoryArrays(customers, history, mask)


def r1_bucket_scores(run: RankingRun, view: PrerankRun, week: str) -> tuple[pl.DataFrame, int]:
    """R1's S(g, i) table of the week, and the fill-in rows of its candidates at its quota."""
    channel = v1_channel(frozen_view(view), R1)
    if not isinstance(channel, PopularityChannel):
        raise TypeError(f"{R1} must build a PopularityChannel")
    inputs = v1_inputs(frozen_view(view), run.manifest.get(week))
    candidates, table = channel.generate_with_bucket_scores(week_queries(view, week), inputs)
    return table, int(candidates[IS_FALLBACK].cast(pl.Int64).sum())


def frozen_fallback_rows(view: PrerankRun, week: str) -> int:
    """The rows of the week's frozen R1 file with pop_is_fallback = 1 (checked folder)."""
    folder = verified_folder(view.candidates.search_week_dir(week) / R1)
    return sum(int(pl.read_parquet(part, columns=[IS_FALLBACK])[IS_FALLBACK].cast(pl.Int64).sum())
               for part in part_files(folder))  # fmt: skip


def dense_sources(
    run: RankingRun, view: PrerankRun, data: FoldData, history: HistoryArrays, table: pl.DataFrame
) -> tuple[DenseSources, tuple[float, float]]:
    """v1's group-B sources of the week with v2's R6 and R5 and the history of 50."""
    paths, config = run.paths, run.settings.wide
    features = load_features_config(paths.project_root / config.v1_features)
    users_per_chunk = max(1, features.embedding_pair_chunk_size // config.history_length)
    arrays = (history.customer_idx, history.history, history.history_mask)
    n_articles = data.articles.height
    image = similarity_vectors(*arrays, *load_embedding(
        paths.image_embeddings_by_idx_file, paths.image_embedding_mask_file, n_articles),
        users_per_chunk)  # fmt: skip
    text = similarity_vectors(*arrays, *load_embedding(
        paths.text_embeddings_by_idx_file, paths.text_embedding_mask_file, n_articles),
        users_per_chunk)  # fmt: skip
    r6 = r6_vectors(view, data.fold)
    norms = check_unit_norms(r6.item_vectors, config.checks.unit_norm_tolerance,
                             f"{data.fold} v2's R6 article vectors")  # fmt: skip
    return DenseSources(
        twotower=r6, wals=r5_factors(view, data.fold), bucket_scores=table, image=image,
        text=text, history=history,
        history_similarity_top_k=features.history_similarity_top_k,
        pair_chunk_size=run.settings.pair_chunk_size,
        embedding_pair_chunk_size=features.embedding_pair_chunk_size,
    ), norms  # fmt: skip


def week_tables(run: RankingRun, week: str) -> tuple[WeekTables, dict[str, Any]]:
    """The week's tables (built once) and the facts the record keeps."""
    view = prerank_view(run)
    data = fold_data(view, week)
    features = replace(load_features_config(run.paths.project_root / run.settings.wide.v1_features),
                       history_length=run.settings.wide.history_length)  # fmt: skip
    codes = read_category_codes(run.paths.inputs_file(CATEGORY_CODES_KEY))
    history = history_arrays(data, features.history_length)
    table, regenerated_fallback = r1_bucket_scores(run, view, week)
    dense, norms = dense_sources(run, view, data, history, table)
    queries = data.queries.select(QUERY_ID, CUSTOMER_IDX)
    inputs = v2_inputs(frozen_view(view), run.manifest.get(week))
    tables = WeekTables(
        queries=queries, customers=data.customers.select(CUSTOMER_IDX, AGE_BUCKET),
        item=build_item_table(data, features, codes), user=build_user_table(data, features, codes),
        user_item=build_user_item_tables(data, features, history_rows(history)), dense=dense,
        r8=prepare_r8(queries, inputs, r8_channel(run).config),
        r10=prepare_r10(queries, inputs, r10_channel(run)), inputs=inputs,
    )  # fmt: skip
    facts = {"r6_norms": list(norms), "r1_fallback_rows_frozen": frozen_fallback_rows(view, week),
             "r1_fallback_rows_regenerated": regenerated_fallback,
             "history_length": features.history_length}  # fmt: skip
    if facts["r1_fallback_rows_frozen"] or regenerated_fallback:
        raise ValueError(f"{week}: R1 holds fill-in rows ({facts}); pop_is_fallback was dropped "
                         "because it holds none: v2-s4-m0 stops for the user")  # fmt: skip
    return tables, facts


# ---------------------------------------------------------------- one part


def panel_rows(path: Path) -> pl.DataFrame:
    """A panel part as F2's columns: query_id, article_idx, prerank_score, prerank_rank."""
    panel = pl.read_parquet(path)
    return panel.select(
        pl.col(QUERY_ID).cast(pl.Int32), pl.col(ARTICLE_IDX).cast(pl.Int32),
        pl.col("score").cast(pl.Float32).alias(PANEL_SCORE),
        pl.col("rank").cast(pl.Float32).alias(PANEL_RANK),
    ).sort(KEYS)  # fmt: skip


def prerank_rows(
    path: Path, panel: pl.DataFrame, names: tuple[tuple[str, ...], tuple[str, ...]]
) -> pl.DataFrame:
    """The panel's pairs with the pre-ranking table's columns (the shared ones prefixed pre__).

    Args:
        path: The week's table part of the same queries.
        panel: The panel part (panel_rows).
        names: (the columns the wide table takes from the table, the shared columns checked).

    Raises:
        ValueError: If a panel pair is not in the table part.
    """
    taken, shared = names
    columns = list(dict.fromkeys([*KEYS, DEPTH, *taken, *shared]))
    table = pl.read_parquet(path, columns=columns).join(panel.select(KEYS), on=KEYS, how="semi")
    table = table.rename({name: f"{PRE}{name}" for name in shared})
    rows = panel.join(table, on=KEYS, how="left", maintain_order="left")
    if rows[DEPTH].null_count() > 0:
        raise ValueError(f"{path.name}: a panel pair is not in the pre-ranking table")
    return rows.drop(DEPTH)


def differing_values(mine: pl.Series, theirs: pl.Series, tolerance: float) -> tuple[int, int]:
    """(values not bit-equal, values off by more than the relative tolerance); NaN equals NaN."""
    a, b = mine.to_numpy(), theirs.to_numpy()
    if not np.issubdtype(a.dtype, np.floating):
        wrong = int(np.count_nonzero(a != b))
        return wrong, wrong
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    both_nan = np.isnan(a64) & np.isnan(b64)
    same = (a64 == b64) | both_nan
    close = np.abs(a64 - b64) <= tolerance * np.maximum(1.0, np.abs(b64))
    return int(np.count_nonzero(~same)), int(np.count_nonzero(~(same | close)))


def check_shared(
    rows: pl.DataFrame, shared: tuple[str, ...], float_sums: FloatSums, label: str
) -> dict[str, int]:
    """Every shared column equals the pre-ranking table's.

    The float sums (configs/v2/ranking.yaml: float64 sums or means of a multi-threaded
    group_by, whose order is not fixed) may differ by one float32 rounding, at most their
    relative tolerance; every other shared column must be bit-equal (NaN equal to NaN).

    Returns:
        Column -> its values that are not bit-equal (recorded; 0 for most columns).

    Raises:
        ValueError: Naming the columns with a value off by more than allowed.
    """
    counts = {}
    for name in shared:
        tolerance = float_sums.relative_tolerance if name in float_sums.columns else 0.0
        mine = rows[name].cast(rows[f"{PRE}{name}"].dtype)
        counts[name] = differing_values(mine, rows[f"{PRE}{name}"], tolerance)
    wrong = {name: far for name, (_, far) in counts.items() if far}
    if wrong:
        raise ValueError(f"{label}: v1's code differs from the pre-ranking table on {wrong}")
    return {name: near for name, (near, _) in counts.items() if near}


def pop_bucket_difference(rows: pl.DataFrame, tolerance: float, label: str) -> float:
    """The largest |pop_bucket_score - pop_score| / max(1, |pop_score|) where R1 returns the pair.

    Raises:
        ValueError: If it is above the tolerance.
    """
    returned = rows.filter(pl.col("pop_rank").is_not_nan())
    if returned.height == 0:
        return 0.0
    mine = returned[POP_BUCKET_SCORE].to_numpy().astype(np.float64)
    theirs = returned["pop_score"].to_numpy().astype(np.float64)
    largest = float(np.max(np.abs(mine - theirs) / np.maximum(1.0, np.abs(theirs))))
    if not largest <= tolerance:
        raise ValueError(f"{label}: pop_bucket_score is off pop_score by {largest}")
    return largest


def assemble_part(
    run: RankingRun, tables: WeekTables, paths: tuple[Path, Path]
) -> tuple[pl.DataFrame, tuple[float, dict[str, int]]]:
    """One part of the wide table, checked; its pop_bucket difference and not bit-equal counts.

    Args:
        run: The run.
        tables: The week's tables.
        paths: (the panel part, the pre-ranking table part of the same queries).
    """
    panel_path, table_path = paths
    columns, checks = run.columns, run.settings.wide.checks
    taken = columns.of_source("prerank_table")
    shared = checks.shared_with_prerank_table
    rows = prerank_rows(table_path, panel_rows(panel_path), (taken, shared))
    rows = rows.join(tables.queries, on=QUERY_ID, how="left", maintain_order="left")
    rows = add_dense_features(rows, tables.dense, tables.customers)
    rows = add_history_similarity_features(rows, tables.dense)
    rows = rows.join(tables.item, on=ARTICLE_IDX, how="left", maintain_order="left")
    rows = rows.join(tables.user, on=CUSTOMER_IDX, how="left", maintain_order="left")
    rows = add_user_item_features(rows, tables.user_item)
    rows = with_f3(rows, tables.r8, tables.r10)
    not_bit_equal = check_shared(rows, shared, run.settings.float_sums, panel_path.name)
    largest = pop_bucket_difference(rows, checks.pop_bucket_relative_tolerance, panel_path.name)
    schema = columns.schema()
    wide = rows.select([pl.col(name).cast(dtype) for name, dtype in schema.items()]).sort(KEYS)
    check_wide_frame(wide, columns)
    return wide, (largest, not_bit_equal)


def f3_check(
    tables: WeekTables, wide: pl.DataFrame, channels: tuple[R8CategoryPopChannel, TransitionChannel]
) -> dict[str, int]:
    """The F3 pair scores of a part against each channel's own output for its queries.

    Raises:
        ValueError: If a pair the channel returns has another score.
    """
    queries = tables.queries.filter(pl.col(QUERY_ID).is_in(wide[QUERY_ID].unique().to_list()))
    found: dict[str, int] = {}
    for channel, column in zip(channels, (R8_PAIR_SCORE, R10_PAIR_SCORE), strict=True):
        own = pl.concat(list(channel.generate_batches(queries, tables.inputs)))
        returned, differs = channel_agreement(wide, wide[column].to_numpy(), own)
        if differs:
            raise ValueError(f"{column}: {differs} of {returned} pairs differ from the channel")
        found[column] = returned
    return found


# ---------------------------------------------------------------- the statistics


@dataclass
class ColumnStats:
    """One column's statistics over the week's parts (NaN counted as missing)."""

    rows: int = 0
    missing: int = 0
    low: float = float("inf")
    high: float = float("-inf")
    total: float = 0.0

    def add(self, values: np.ndarray) -> None:
        """Add one part's values."""
        numbers = values.astype(np.float64)
        present = numbers[~np.isnan(numbers)]
        self.rows += numbers.size
        self.missing += numbers.size - present.size
        if present.size:
            self.low = min(self.low, float(present.min()))
            self.high = max(self.high, float(present.max()))
            self.total += float(present.sum())


def stats_rows(run: RankingRun, week: str, stats: dict[str, ColumnStats]) -> list[dict[str, str]]:
    """The rows of wide_stats_{week}.csv, in column order."""
    groups = {spec.name: spec.group for spec in run.columns.specs}
    rows = []
    for name, stat in stats.items():
        present = stat.rows - stat.missing
        rows.append({
            "week": week, "column": name, "group": groups[name], "rows": str(stat.rows),
            "missing": str(stat.missing), "missing_rate": repr(stat.missing / max(stat.rows, 1)),
            "min": repr(stat.low) if present else "", "max": repr(stat.high) if present else "",
            "mean": repr(stat.total / present) if present else "",
        })  # fmt: skip
    return rows


def panel_folder(run: RankingRun, week: str) -> Path:
    """The week's committed panel: v2-s3-m2's for an F week, stage 4's for a V week."""
    if week in run.settings.f_weeks:
        return run.search_paths.prerank_search_dir(run.prerank_lock.panels_run, week)
    return run.paths.prerank_search_dir(PANELS_RUN, week)


def table_folder(run: RankingRun, week: str) -> Path:
    """The week's committed pre-ranking table: stage 3's for an F week, stage 4's for a V week."""
    state = run.prerank_paths if week in run.settings.f_weeks else run.paths
    return state.prerank_output_dir(week, TABLE)


def write_parts(
    run: RankingRun, week: str, tables: WeekTables, staged: Path, folders: tuple[Path, Path]
) -> dict[str, Any]:
    """Assemble, check and write every part; the facts of the parts and the statistics."""
    panels, table_parts = part_files(folders[0]), part_files(folders[1])
    if len(panels) != len(table_parts):
        raise ValueError(
            f"{week}: {len(panels)} panel parts against {len(table_parts)} table parts"
        )
    stats: dict[str, ColumnStats] = {name: ColumnStats() for name in run.columns.names[2:]}
    rows, largest, agreement = 0, 0.0, {}
    not_bit_equal: dict[str, int] = {}
    channels = (r8_channel(run), r10_channel(run))
    for chunk, paths in enumerate(zip(panels, table_parts, strict=True)):
        wide, (difference, near) = assemble_part(run, tables, paths)
        for name, count in near.items():
            not_bit_equal[name] = not_bit_equal.get(name, 0) + count
        if chunk < run.settings.wide.checks.f3_check_parts:
            agreement = f3_check(tables, wide, channels)
        wide.write_parquet(staged / part_name(chunk))
        for name, stat in stats.items():
            stat.add(wide[name].to_numpy())
        rows, largest = rows + wide.height, max(largest, difference)
        LOGGER.info("%s %s: %d rows", week, part_name(chunk), wide.height)
    return {"rows": rows, "parts": len(panels), "pop_bucket_largest_difference": largest,
            "shared_not_bit_equal": not_bit_equal,
            "f3_pairs_checked": agreement, "stats": stats_rows(run, week, stats)}  # fmt: skip


def commit_wide(run: RankingRun, week: str, staged: Path, facts: dict[str, Any]) -> Path:
    """Commit the staged parts to ranking/{week}/wide/ with the record written last."""
    target = run.paths.ranking_output_dir(week, WIDE)
    commit_folder(staged, target, {**facts, "fold": week, "run_id": run.run_id,
                                   "columns": list(run.columns.names)})  # fmt: skip
    return target


GENERATION_COLUMNS = (
    "run_id", "week", "rows", "queries", "parts", "tables_seconds", "parts_seconds", "bytes",
    "process_max_rss_gb", "detail", *RUNTIME_COLUMNS, "git_commit", "finished_at_utc",
)  # fmt: skip


def write_stats(run: RankingRun, week: str, rows: list[dict[str, str]]) -> None:
    """wide_stats_{week}.csv, once (a job started again after the commit writes it then)."""
    path = part_table_file(run.paths, "wide_stats", week)
    if not path.exists():
        write_new_table(path, STATS_COLUMNS, rows)


def run_wide(run: RankingRun, week: str) -> None:
    """The week's wide table (see the module docstring), unless it is committed.

    Raises:
        ValueError: If the week is not a panel week, or a check fails.
    """
    if week not in run.settings.panel_weeks:
        raise ValueError(f"{week} is not a panel week of v2-s4-m0")
    target = run.paths.ranking_output_dir(week, WIDE)
    if output_is_done(target):
        LOGGER.info("%s: the wide table is committed; its statistics are written if missing", week)
        write_stats(run, week, output_record(target)["stats"])
        return
    folders = (verified_folder(panel_folder(run, week)), verified_folder(table_folder(run, week)))
    started = time.perf_counter()
    tables, facts = week_tables(run, week)
    tables_seconds = time.perf_counter() - started
    staged = run.paths.ranking_staging_dir(run.run_id) / WIDE
    staged.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    parts = write_parts(run, week, tables, staged, folders)
    parts_seconds = time.perf_counter() - started
    commit_wide(run, week, staged, {**facts, **parts, **carried(folders[1]),
                                    "tables_seconds": tables_seconds,
                                    "parts_seconds": parts_seconds})  # fmt: skip
    write_stats(run, week, parts["stats"])
    size = sum(path.stat().st_size for path in part_files(target))
    detail = (
        f"R6 norms {facts['r6_norms']}; pop_bucket {parts['pop_bucket_largest_difference']:.3g}; "
        f"F3 {parts['f3_pairs_checked']}"
    )
    append_row(part_table_file(run.paths, "wide_generation", week), GENERATION_COLUMNS, {
        "run_id": run.run_id, "week": week, "rows": str(parts["rows"]),
        "queries": str(tables.queries.height), "parts": str(parts["parts"]),
        "tables_seconds": repr(tables_seconds), "parts_seconds": repr(parts_seconds),
        "bytes": str(size), "process_max_rss_gb":
            repr(read_process_peak_memory().process_max_rss_gb),
        "detail": detail, **run.runtime.columns(), "git_commit": run.stamp.git_commit,
        "finished_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
    })  # fmt: skip
