"""The writer of the two submission files of the Kaggle week (v2-s5-m2; docs/proposal.md §5.15).

From the Top-12 of every K shard (final_test/top12-{order}/{shard}/ of m2's state, written by
m0's write_week), for the two orders of the user's decision 1 of 2026-12-14:

    blend      submission_v2_blend.csv      the locked ranker; its Private score is v2's number
    lightgbm   submission_v2_lightgbm.csv   the LightGBM arm alone; a comparison only

A file is the competition's format: the header "customer_id,prediction", then one row per
customer of sample_submission.csv in its order (the customer id map's customer_idx order, checked
in phase 1), the prediction being the 12 article ids, ranks 1 to 12, separated by one space, each
the 10-character id with its leading zero (the article id map). The files go to
{m2's state}/submission/, never into the repository (they are downloaded only to a folder outside
the repository, by infra/operate.sh v2-download-submission, to be submitted); each is written to
the staging area and moved into place once.

If any customer has fewer than 12 predictions, m2 stops and reports the count: how to fill is the
user's decision. The checks of the files are a separate reader's (hmrec.kaggle.file_check).

This module imports neither torch nor lightgbm.
"""

from pathlib import Path

import numpy as np
import polars as pl

from hmrec.data.id_maps import ARTICLE_ID, CUSTOMER_ID, read_id_map
from hmrec.kaggle.context import KaggleRun
from hmrec.kaggle.weeks import customer_of
from hmrec.r6_search.records import verified_folder
from hmrec.recall_diagnosis.records import move_into_place
from hmrec.union_search.parts import part_files

HEADER = ("customer_id", "prediction")
QUERY, ARTICLE, RANK = "query_id", "article_idx", "rank"


def order_rows(run: KaggleRun, order: str) -> pl.DataFrame:
    """The Top-12 rows of an order over every K shard: customer_idx, article_idx, rank."""
    frames = []
    for shard in run.settings.shard_names():
        folder = verified_folder(run.paths.final_test_dir(f"top12-{order}", shard))
        frame = pl.concat(
            [pl.read_parquet(path, columns=[QUERY, ARTICLE, RANK]) for path in part_files(folder)]
        )
        customers = customer_of(run.settings, shard, frame[QUERY].to_numpy())
        frames.append(frame.with_columns(pl.Series("customer_idx", customers)).drop(QUERY))
    return pl.concat(frames)


def top_array(rows: pl.DataFrame, customers: int, k: int) -> np.ndarray:
    """int32 [customers, k]: row r holds customer r's articles of ranks 1..k.

    Raises:
        ValueError: If a customer has fewer than k distinct articles, a rank repeats, or a
            customer outside 0..customers-1 appears (the count is in the message).
    """
    counts = rows.group_by("customer_idx").agg(
        pl.len().alias("rows"),
        pl.col(ARTICLE).n_unique().alias("distinct"),
        pl.col(RANK).n_unique().alias("ranks"),
    )
    short = counts.filter(
        (pl.col("rows") != k) | (pl.col("distinct") != k) | (pl.col("ranks") != k)
    ).height
    missing = customers - counts.height
    largest = int(rows["customer_idx"].to_numpy().max()) if rows.height else -1
    if short or missing or largest >= customers:
        raise ValueError(
            f"{short + missing} customers do not have {k} distinct predictions "
            f"({missing} have none): how to fill is the user's decision"
        )
    ordered = rows.sort(["customer_idx", RANK])
    return ordered[ARTICLE].to_numpy().astype(np.int32).reshape(customers, k)


def prediction_strings(array: np.ndarray, article_ids: np.ndarray) -> pl.Series:
    """One string per customer: its article ids in rank order, separated by one space."""
    columns = {
        f"a{position}": article_ids[array[:, position]] for position in range(array.shape[1])
    }
    frame = pl.DataFrame(columns)
    return frame.select(pl.concat_str(list(columns), separator=" ").alias("prediction"))[
        "prediction"
    ]


def ids_in_order(path: Path, id_column: str, idx_column: str) -> np.ndarray:
    """The id map's ids indexed by their idx (row i holds the id of idx i).

    Raises:
        ValueError: If the idx are not 0..n-1.
    """
    frame = read_id_map(path, id_column, idx_column).sort(idx_column)
    if not np.array_equal(frame[idx_column].to_numpy(), np.arange(frame.height)):
        raise ValueError(f"{path.name}: the idx are not 0..{frame.height - 1}")
    return frame[id_column].to_numpy()


def write_csv(
    path: Path, customer_ids: np.ndarray, articles: tuple[np.ndarray, np.ndarray]
) -> None:
    """The file's bytes: the header, then row r = customer r's id and its predictions.

    Args:
        path: The file to write (a staging file; it must not exist).
        customer_ids: The customer ids by customer_idx, [customers].
        articles: (the Top-12 array int32 [customers, 12], the article ids by article_idx).
    """
    array, article_ids = articles
    if path.exists():
        raise FileExistsError(f"{path} exists; a file is written once")
    frame = pl.DataFrame(
        {HEADER[0]: customer_ids, HEADER[1]: prediction_strings(array, article_ids)}
    )
    frame.write_csv(path, include_header=True, quote_style="never")


def write_file(run: KaggleRun, order: str, array: np.ndarray) -> Path:
    """The order's file, written to the staging area and moved into the submission folder."""
    name = run.settings.submissions[order]
    target = run.paths.kaggle_submission_dir(run.settings.submission_folder) / name
    if target.exists():
        return target
    customers = ids_in_order(run.paths.customer_id_map_file, CUSTOMER_ID, "customer_idx")
    articles = ids_in_order(run.paths.article_id_map_file, ARTICLE_ID, "article_idx")
    staging = run.paths.kaggle_staging_dir(run.run_id)
    staging.mkdir(parents=True, exist_ok=True)
    write_csv(staging / name, customers, (array, articles))
    move_into_place(staging / name, target)
    return target
