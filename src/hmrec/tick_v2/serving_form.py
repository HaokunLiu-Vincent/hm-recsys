"""o8-publish's serving form of a full-customer release (docs/mlops_v2.md §8.1, §11; v2-s6-m2).

The service of v2 answers from a release's serving form (hmrec.serving_set): the Top-12 of the
served order for every customer of the release, by the dataset's ORIGINAL ids, and the fallback
list for an unknown customer. o8-publish writes it once into releases/<id>/serving/ of the
pipeline state, beside the manifest, which names it by that folder and the sha256 of its record.
The service mounts the pipeline state only, so the form lies there and not in the work state.

    the Top-12        the served order's rows of every shard (the blend's, or a degraded
                      release's LightGBM order), customer_idx = query_id - the week's base; ranks
                      1..12 in order
    the ids           the processed customer and article id maps (read through the processed
                      tables' check), as v1's serving form maps them (hmrec.weekly.serving_build)
    the fallback      the first 12 articles of R1's list for the "age missing" bucket of the
                      release's week, read from the tick's own R1 candidates (a query whose
                      customer has no age), as v1 did; its file is named by its key below the
                      bucket and its sha256
    the record        the release's anchor and week; prediction_sha256 is the sha256 of the
                      served Top-12 files' sha256 (one line per file, in shard order), so the form
                      belongs to exactly those files; ranker_sha256 is S2-f1's model sha256 for
                      the LightGBM order, or the sha256 of S2-f1's and C's for the blend

This is v1's builder written again for a release of shards (the tick may not import v1's
pipeline); it computes no value: every number is a row of the served Top-12 or of R1's list.
This module imports neither torch nor lightgbm.
"""

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from hmrec.data.metadata import scan_processed_parquet
from hmrec.r6_search.records import verified_folder
from hmrec.ranking.columns import ARTICLE_IDX, QUERY_ID
from hmrec.serving_set import Fallback, ServingDescription, ServingRecord, write_serving_set
from hmrec.tick_v2.records import bucket_key
from hmrec.tick_v2.settings import file_sha256
from hmrec.tick_v2.view import TickView
from hmrec.union_search.parts import part_files

CUSTOMER_IDX, CUSTOMER_ID, ARTICLE_ID = "customer_idx", "customer_id", "article_id"
AGE_BUCKET, RANK = "age_bucket", "rank"
R1_FOLDER = "r1_popularity"


@dataclass(frozen=True)
class FormInputs:
    """What the serving form is built from.

    Attributes:
        shards: Every shard of the release, in order.
        served_folders: The served order's Top-12 folder of each shard, in the same order.
        query_base: The query_id of customer_idx 0 in the shards.
        ranker_sha256: S2-f1's model sha256, or the blend's (see the module docstring).
        built_by: The run that builds it.
        git_commit: The commit of the code.
    """

    shards: Sequence[str]
    served_folders: Sequence[Path]
    query_base: int
    ranker_sha256: str
    built_by: str
    git_commit: str


def blend_sha256(lightgbm_sha256: str, dcn_sha256: str) -> str:
    """The blend's ranker sha256: the sha256 of the two lines "s2f1=<sha>" and "c=<sha>"."""
    text = f"s2f1={lightgbm_sha256}\nc={dcn_sha256}\n"
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def prediction_sha256(folders: Sequence[Path]) -> str:
    """The sha256 of the served files' sha256, one line per file, in shard and part order."""
    lines = [file_sha256(path) for folder in folders for path in part_files(folder)]
    return hashlib.sha256(("\n".join(lines) + "\n").encode("ascii")).hexdigest()


def served_predictions(folders: Sequence[Path], query_base: int) -> pl.DataFrame:
    """Every customer's served Top-12: customer_idx, rank, article_idx, sorted (customer, rank)."""
    frames = [
        pl.read_parquet(path, columns=[QUERY_ID, ARTICLE_IDX, RANK])
        for folder in folders
        for path in part_files(verified_folder(folder))
    ]
    rows = pl.concat(frames)
    customer = (pl.col(QUERY_ID).cast(pl.Int64) - query_base).cast(pl.Int32).alias(CUSTOMER_IDX)
    return rows.select(customer, pl.col(RANK), pl.col(ARTICLE_IDX).cast(pl.Int32)).sort(
        CUSTOMER_IDX, RANK
    )


def ids_as_bytes(ids: pl.Series, what: str) -> np.ndarray:
    """A column of text ids as a numpy array of bytes (one fixed width), as v1 stores them.

    Raises:
        ValueError: If an id is missing or is not ASCII text.
    """
    if ids.null_count() > 0:
        raise ValueError(f"{ids.null_count()} {what} ids are missing in the id map")
    try:
        return np.array(ids.to_list(), dtype=np.bytes_)
    except UnicodeEncodeError as error:
        raise ValueError(f"a {what} id is not ASCII text: {error}") from error


def serving_arrays(
    predictions: pl.DataFrame, maps: tuple[pl.DataFrame, pl.DataFrame], top_k: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The three arrays of a serving set from the served Top-12 (v1's serving_arrays).

    Args:
        predictions: customer_idx, rank, article_idx; sorted, top_k rows per customer.
        maps: (customer_idx -> customer_id, article_idx -> article_id).
        top_k: Articles per customer.

    Returns:
        customer ids, bytes [n] sorted ascending; positions (= article_idx), int32 [n, top_k],
        row i for customer i; article ids, bytes [n_articles], position = article_idx.

    Raises:
        ValueError: If the rows are not top_k per customer at ranks 1..top_k in order, or a map
            does not cover them.
    """
    customer_map, article_map = maps
    if predictions.height == 0 or predictions.height % top_k != 0:
        raise ValueError(f"{predictions.height} prediction rows are not {top_k} per customer")
    n_customers = predictions.height // top_k
    ranks = predictions[RANK].to_numpy().reshape(n_customers, top_k)
    customers = predictions[CUSTOMER_IDX].to_numpy().reshape(n_customers, top_k)
    if not bool(np.all(ranks == np.arange(1, top_k + 1))):
        raise ValueError(f"the rows are not ranks 1..{top_k} for every customer")
    if not bool(np.all(customers == customers[:, :1])):
        raise ValueError(f"a customer does not have {top_k} rows in a row")
    top = predictions[ARTICLE_IDX].to_numpy().reshape(n_customers, top_k)
    keys = pl.DataFrame({CUSTOMER_IDX: customers[:, 0]}, schema={CUSTOMER_IDX: pl.Int32})
    # A left join keeps the rows' order, so row i of the ids belongs to row i of the Top-12.
    with_ids = keys.join(
        customer_map.select(CUSTOMER_IDX, CUSTOMER_ID), on=CUSTOMER_IDX, how="left"
    )
    customer_ids = ids_as_bytes(with_ids[CUSTOMER_ID], "customer")
    articles = article_map.sort(ARTICLE_IDX)
    if articles[ARTICLE_IDX].to_list() != list(range(articles.height)):
        raise ValueError("the article id map does not hold the indexes 0 .. n_articles - 1")
    order = np.argsort(customer_ids, kind="stable")
    positions = np.ascontiguousarray(top[order], dtype=np.int32)
    return customer_ids[order], positions, ids_as_bytes(articles[ARTICLE_ID], "article")


def fallback_articles(view: TickView, shards: Sequence[str], top_k: int) -> tuple[list[int], Path]:
    """The first top_k of R1's list for the "age missing" bucket, and the R1 part it came from.

    Raises:
        ValueError: If no shard holds a query whose customer has no age, or the bucket's queries
            do not share one list.
    """
    paths, preprocess = view.paths, view.m0.stage3.preprocess
    bucket = preprocess.unknown_age_bucket
    table = scan_processed_parquet(paths.customers_file, paths.processed_metadata_file, preprocess)
    without_age = table.filter(pl.col(AGE_BUCKET) == bucket).select(CUSTOMER_IDX).collect()
    for shard in shards:
        for path in part_files(verified_folder(paths.search_week_dir(shard) / R1_FOLDER)):
            rows = pl.read_parquet(path, columns=[QUERY_ID, RANK, ARTICLE_IDX])
            queries = read_part_queries(view, shard, rows)
            bucket_queries = queries.join(without_age, on=CUSTOMER_IDX, how="semi")
            if bucket_queries.height:
                return bucket_list(rows.filter(pl.col(RANK) <= top_k), bucket_queries, top_k), path
    raise ValueError(f"no query of the release has a customer in the age bucket {bucket!r}")


def read_part_queries(view: TickView, shard: str, rows: pl.DataFrame) -> pl.DataFrame:
    """The queries of an R1 part with their customer_idx (the shard's query list)."""
    from hmrec.recall_diagnosis.records import read_week_queries  # noqa: PLC0415

    queries = read_week_queries(view.paths, shard).select(QUERY_ID, CUSTOMER_IDX)
    return queries.join(rows.select(QUERY_ID).unique(), on=QUERY_ID, how="semi")


def bucket_list(rows: pl.DataFrame, bucket_queries: pl.DataFrame, top_k: int) -> list[int]:
    """The top_k articles the bucket's queries share in R1 (v1's bucket_list_of_queries).

    Raises:
        ValueError: If a rank 1..top_k is missing, or two of the queries differ at a rank.
    """
    kept = rows.join(bucket_queries.select(QUERY_ID), on=QUERY_ID, how="semi")
    per_rank = (
        kept.group_by(RANK)
        .agg(
            pl.col(ARTICLE_IDX).n_unique().alias("n_articles"),
            pl.col(ARTICLE_IDX).first(),
            pl.len().alias("n_queries"),
        )
        .sort(RANK)
    )
    if per_rank[RANK].to_list() != list(range(1, top_k + 1)):
        raise ValueError(f"the bucket's R1 rows do not hold the ranks 1..{top_k}")
    if per_rank["n_articles"].max() != 1 or per_rank["n_queries"].n_unique() != 1:
        raise ValueError("the bucket's queries hold different R1 articles at one rank")
    return [int(value) for value in per_rank[ARTICLE_IDX].to_list()]


def write_form(
    view: TickView, inputs: FormInputs, release: tuple[str, str], folder: Path
) -> ServingRecord:
    """Build the release's serving form and write it once into `folder` (record last).

    Args:
        view: The tick's view (its work state holds the shards).
        inputs: What the form is built from.
        release: (the release's state, as the record's mode; the release id, for messages).
        folder: releases/<id>/serving/ of the pipeline state.

    Raises:
        FileExistsError: If the folder holds a record (a serving form is never replaced).
        ValueError: If a check of the rows, the maps or the fallback fails.
    """
    paths, preprocess = view.paths, view.m0.stage3.preprocess
    metadata, k = paths.processed_metadata_file, view.settings.top_k
    customer_map = scan_processed_parquet(paths.customer_id_map_file, metadata, preprocess)
    article_map = scan_processed_parquet(paths.article_id_map_file, metadata, preprocess)
    predictions = served_predictions(inputs.served_folders, inputs.query_base)
    arrays = serving_arrays(predictions, (customer_map.collect(), article_map.collect()), k)
    articles, source = fallback_articles(view, inputs.shards, k)
    article_ids = arrays[2]
    fallback = Fallback(
        preprocess.unknown_age_bucket,
        tuple(article_ids[index].decode("ascii") for index in articles),
        bucket_key(source, paths.state_root.parent.parent),
        file_sha256(source),
    )
    state, _ = release
    description = ServingDescription(
        anchor=view.tick.anchor.isoformat(),
        week=view.tick.week,
        mode=state,
        prediction_sha256=prediction_sha256(inputs.served_folders),
        ranker_sha256=inputs.ranker_sha256,
        fallback=fallback,
        built_by=inputs.built_by,
        git_commit=inputs.git_commit,
    )
    return write_serving_set(folder, description, *arrays)
