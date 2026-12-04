"""v2's R6 at 1,000 for D1-D4 (v2-s2-m3, part A's first job; torch on the CPU).

docs/proposal.md §5.6. One CPU job (scripts/v2_union_r6_deep.py) on the stage-2 state:
per D week, v2's R6 vectors of the week (search/{fold}/r6v2_vectors/, checked by their record)
are scored over A(a) by the torch path on the CPU (hmrec.gpu_compute.scoring, as every v2 file
of R6) to the depth of the union's R6 channel (1,000), and written under a name of their own
(search/{fold}/r6_twotower.v2_1000.parquet, its record last). The file at 700 stays as it is.

Its first 700 rows are compared with the file at 700 (r6_twotower.v2): a near-tie at the
700th place can keep another last article (docs/proposal.md §4); the differing queries and
rows are reported. Reads no label. Writes only its files and union_r6_deep.csv.

Torch side; no lightgbm.
"""

import time
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import torch

from hmrec.config import load_catalog_config
from hmrec.csv_records import append_row
from hmrec.gpu_compute.scoring import candidates_from_vectors_torch
from hmrec.logging_utils import get_logger
from hmrec.memory import read_process_peak_memory
from hmrec.r6_search.records import verified_folder
from hmrec.recall.base import write_candidates
from hmrec.recall.build import twotower_chunks
from hmrec.recall.inputs import build_recall_inputs, load_shared_tables
from hmrec.recall.twotower.infer import TWOTOWER_SPEC
from hmrec.recall_diagnosis.records import move_into_place, read_week_queries
from hmrec.recall_search.records import file_hashes, verified_output, write_record
from hmrec.union_search.context import UnionRun
from hmrec.v2_runtime import RUNTIME_COLUMNS
from hmrec.vectors import load_vectors

LOGGER = get_logger("union_search.r6_deep")
R6 = "r6_twotower"
TWOTOWER_SOURCE = "twotower"
R6_DEEP_TABLE = "union_r6_deep"
R6_DEEP_COLUMNS = (
    "run_id", "fold", "file", "queries", "rows", "rows_per_query", "compared_rank",
    "queries_differing", "rows_differing", "seconds", "process_max_rss_gb", *RUNTIME_COLUMNS,
    "git_commit", "finished_at_utc",
)  # fmt: skip
PAIR_RANK = ["query_id", "article_idx", "rank"]


def r6_channel_file(run: UnionRun) -> tuple[str, int]:
    """(the deep file's name, its depth): the union's R6 channel."""
    for item in run.settings.channels:
        if item.channel == R6:
            return item.name, item.max_cutoff
    raise ValueError("the union has no R6 channel")


def prefix_differences(deep: Path, shallow: Path, depth: int) -> tuple[int, int]:
    """(queries, rows) whose first `depth` rows differ between the two files."""
    first = pl.scan_parquet(deep).select(PAIR_RANK).filter(pl.col("rank") <= depth)
    second = pl.scan_parquet(shallow).select(PAIR_RANK).filter(pl.col("rank") <= depth)
    only_first = first.join(second, on=PAIR_RANK, how="anti")
    only_second = second.join(first, on=PAIR_RANK, how="anti")
    differing = pl.concat([only_first, only_second]).collect()
    return int(differing["query_id"].n_unique()), int(differing.height)


def write_search_file(run: UnionRun, fold: str, name: str, staged: Path) -> None:
    """Move one staged parquet into search/{fold}/{name}.parquet and write its record last."""
    target = run.stage2.search_output_file(fold, name)
    move_into_place(staged, target)
    write_record(run.stage2.search_record_file(fold, name), {"files": file_hashes(target)})


def r6_deep_week(run: UnionRun, fold: str) -> dict[str, str] | None:
    """v2's R6 at the union's depth for one week; its row, or None if it exists already."""
    name, depth = r6_channel_file(run)
    if run.stage2.search_record_file(fold, name).exists():
        LOGGER.info("%s: %s exists; skipped", fold, name)
        return None
    started = time.perf_counter()
    folder = verified_folder(run.stage2.search_week_dir(fold) / run.settings.r6_vectors)
    vectors = load_vectors(folder, TWOTOWER_SOURCE, fold)
    queries = read_week_queries(run.stage2, fold)
    inputs = build_recall_inputs(
        load_shared_tables(run.paths, run.preprocess),
        run.manifest.get(fold),
        run.preprocess,
        load_catalog_config(run.paths.catalog_config_file),
    )
    chunks = twotower_chunks(run.base)
    candidates = candidates_from_vectors_torch(
        queries, vectors, inputs.active_pool, depth, chunks.score_queries, chunks.pairs,
        TWOTOWER_SPEC, torch.device("cpu"),
    )  # fmt: skip
    staged = run.stage2.search_staging_dir(run.run_id) / fold / f"{name}.parquet"
    write_candidates(candidates, TWOTOWER_SPEC, depth, staged, overwrite=False)
    write_search_file(run, fold, name, staged)
    shallow = verified_output(run.stage2, fold, run.settings.r6_shallow_file)
    deep = verified_output(run.stage2, fold, name)
    differing = prefix_differences(deep, shallow, run.settings.r6_shallow_max)
    n_queries = int(candidates["query_id"].n_unique())
    row = {
        "run_id": run.run_id, "fold": fold, "file": name, "queries": str(n_queries),
        "rows": str(candidates.height),
        "rows_per_query": repr(candidates.height / max(n_queries, 1)),
        "compared_rank": str(run.settings.r6_shallow_max), "queries_differing": str(differing[0]),
        "rows_differing": str(differing[1]), "seconds": repr(time.perf_counter() - started),
        "process_max_rss_gb": repr(read_process_peak_memory().process_max_rss_gb),
        **run.runtime.columns(), "git_commit": run.stamp.git_commit,
        "finished_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
    }  # fmt: skip
    append_row(run.stage2.diagnosis_table_file(R6_DEEP_TABLE), R6_DEEP_COLUMNS, row)
    return row
