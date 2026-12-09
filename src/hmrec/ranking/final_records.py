"""The tables of v2-s4-m3 and the book its walk and report read (docs/proposal.md §5.13).

m3 writes into its own state (states/s4m3-final) three kinds of tables, each once, a part's parts
row last:

    search_*_{part}       the LightGBM parts: m1's tables (hmrec.ranking.search_records), written by
                          m1's code (the same records, in another state)
    dcn_search_*_{part}   the DCNv2 parts: phase B's tables (hmrec.ranking.dcn_search_records),
                          written by phase B's code
    final_*_{part}        m3's own parts (arms, lock-lgb, lock-dcn, lock-blend):
        final_sums        run, target, point, slice, queries, ap_sum (m1's columns)
        final_overlap     order, target, queries, overlap_sum, identical_queries: the number of
                          articles an order's Top-12 shares with S2-f1's at 600 trees, per query,
                          summed over the week's queries, and the queries with the same twelve
        final_checks      the checks the job made
        final_models      each kept folder's files with their sha256
        final_timing      the seconds and the computed cost of each step of a lock part
        final_parts       the part, its runs and targets, the machine, the device, the commit

A part is finished once its parts row exists, whichever of the three tables holds it.

This module imports neither torch nor lightgbm.
"""

from pathlib import Path

from hmrec.ranking.dcn_search_records import SearchBook, load_search_book
from hmrec.ranking.search_records import CHECK_COLUMNS, SUM_COLUMNS, sum_rows, table_file

__all__ = ["CHECK_COLUMNS", "SUM_COLUMNS", "sum_rows", "table_file"]

SUMS, OVERLAP, CHECKS, MODELS, TIMING, PARTS = (
    "final_sums", "final_overlap", "final_checks", "final_models", "final_timing",
    "final_parts",
)  # fmt: skip
PART_TABLES = ("search_parts", "dcn_search_parts", PARTS)
OVERLAP_COLUMNS = ("order", "target", "queries", "overlap_sum", "identical_queries")
MODEL_COLUMNS = ("run", "target", "folder", "file", "sha256", "bytes")
TIMING_COLUMNS = ("part", "target", "step", "seconds", "rows", "process_max_rss_gb",
                  "machine_type", "device", "num_threads", "usd_per_hour", "cost_usd",
                  "git_commit", "finished_at_utc")  # fmt: skip
PART_COLUMNS = (
    "part", "runs", "targets", "configs", "machine_type", "device", "num_threads",
    "image_digest", "git_commit", "finished_at_utc",
)  # fmt: skip


def finished_parts(results: Path) -> set[str]:
    """m3's parts whose parts row exists (in any of the three kinds of tables)."""
    done: set[str] = set()
    for table in PART_TABLES:
        prefix = f"{table}_"
        done |= {path.stem[len(prefix) :] for path in results.glob(f"{prefix}*.csv")}
    return done


def load_final_book(m2_results: Path, m3_results: Path) -> SearchBook:
    """Phase A's and B's tables (m2's state) with m3's DCNv2 tables (m3's state), in one book.

    The run names do not overlap: m3's DCNv2 runs are C-id-seed{n} and C-attention-seed{n}.
    m3's own parts are not phase B's parts: book.search_parts holds m2's only.

    Raises:
        ValueError: If a run of m3 is also a run of m2.
    """
    book = load_search_book(m2_results)
    added = load_search_book(m3_results)
    shared = {key[0] for key in added.sums} & {key[0] for key in book.sums}
    if shared:
        raise ValueError(f"m3's runs {sorted(shared)} are also m2's")
    book.sums.update(added.sums)
    book.timing.update(added.timing)
    book.ids.update(added.ids)
    book.history += added.history
    book.search_overlap.update(added.search_overlap)
    return book
