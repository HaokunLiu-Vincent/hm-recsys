"""The inputs of R7-R11 for one D week (v2-s2-m0; docs/proposal.md §5.3).

v1's hmrec.recall.inputs reads two article columns (article_idx, product_code); R8 and R11
also need the taxonomy. This module reads the processed tables with those columns, adds
department_no from the departments table, and builds the week's RecallInputs. v1's module
is not edited.

The departments table (article_idx -> department_no) is an input that v2 adds: the processed
articles of v1 have no department, and the raw catalog is not in the cloud inputs. It is
built on this machine from data/raw/articles.csv and data/processed/article_id_map.parquet
(build_departments), uploaded to its own folder of the inputs, and checked by sha256 against
configs/v2/article_departments_manifest.json before a job reads it (hmrec.local_inputs).

Customer fields: the age bucket only (the user's instruction of 2026-12-03).

This module imports neither torch nor lightgbm.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from hmrec.config import ActivePoolConfig, CatalogConfig, PreprocessConfig
from hmrec.data.catalog import build_active_pool
from hmrec.data.folds import Fold
from hmrec.data.id_maps import ARTICLE_IDX, CUSTOMER_IDX
from hmrec.data.metadata import scan_processed_parquet
from hmrec.data_manifest import FileEntry, compare_object_listing
from hmrec.paths import ARTICLE_DEPARTMENTS_KEY, ProjectPaths
from hmrec.recall.base import RecallInputs
from hmrec.recall.r1_popularity import AGE_BUCKET

DEPARTMENT = "department_no"
ARTICLE_ID = "article_id"
# The article columns R7-R11 read: R7 and R9 none beyond the index, R8 the taxonomy,
# R11 the index group.
TAXONOMY_COLUMNS = ("product_code", "product_type_no", "index_group_no")
# "At least one sale in 28 days": the wider pool of R6 (the user's decision 3).
SOLD_WINDOW_DAYS = 28
# The departments table's folder below the inputs root (its key is ARTICLE_DEPARTMENTS_KEY).
DEPARTMENTS_FOLDER = ARTICLE_DEPARTMENTS_KEY.split("/", 1)[0]


@dataclass(frozen=True)
class V2Tables:
    """The processed tables every week reads.

    Attributes:
        transactions: Lazy scan, one row per purchase line (int16 t_dat_day, price,
            sales_channel_id).
        customers: One row per customer: customer_idx (int32), age_bucket (str).
        articles: One row per article: article_idx (int32), product_code, product_type_no,
            index_group_no and department_no.
    """

    transactions: pl.LazyFrame
    customers: pl.DataFrame
    articles: pl.DataFrame


def build_departments(raw_articles: pl.LazyFrame, id_map: pl.DataFrame) -> pl.DataFrame:
    """article_idx -> department_no from the raw catalog, joined by the ten-character article_id.

    Args:
        raw_articles: data/raw/articles.csv with article_id read as a string (leading zeros).
        id_map: data/processed/article_id_map.parquet: article_idx (int32), article_id (str).

    Returns:
        One row per article_idx of the map, ascending: article_idx (int32), department_no (int16).

    Raises:
        ValueError: If an article of the map has no department.
    """
    departments = raw_articles.select(ARTICLE_ID, pl.col(DEPARTMENT).cast(pl.Int16)).collect()
    table = (
        id_map.join(departments, on=ARTICLE_ID, how="left", validate="1:1")
        .select(pl.col(ARTICLE_IDX).cast(pl.Int32), DEPARTMENT)
        .sort(ARTICLE_IDX)
    )
    if table[DEPARTMENT].has_nulls():
        raise ValueError("an article of the id map has no department in the raw catalog")
    return table


def read_departments(path: Path, n_articles: int) -> pl.DataFrame:
    """The departments table: exactly one row per article_idx 0 .. n_articles - 1.

    Raises:
        ValueError: If the table does not cover the catalog once, or has a null.
    """
    table = pl.read_parquet(path).select(ARTICLE_IDX, DEPARTMENT).sort(ARTICLE_IDX)
    expected = pl.Series(ARTICLE_IDX, range(n_articles), dtype=pl.Int32)
    if not table[ARTICLE_IDX].cast(pl.Int32).equals(expected) or table[DEPARTMENT].has_nulls():
        raise ValueError(f"{path} must hold one department for each of the {n_articles} articles")
    return table.with_columns(pl.col(ARTICLE_IDX).cast(pl.Int32))


def load_v2_tables(
    paths: ProjectPaths, preprocess: PreprocessConfig, departments_file: Path
) -> V2Tables:
    """Scan the transactions and read customers and articles (after the metadata check)."""
    metadata = paths.processed_metadata_file
    transactions = scan_processed_parquet(paths.transactions_file, metadata, preprocess)
    customers = (
        scan_processed_parquet(paths.customers_file, metadata, preprocess)
        .select(CUSTOMER_IDX, AGE_BUCKET)
        .collect()
    )
    articles = (
        scan_processed_parquet(paths.articles_file, metadata, preprocess)
        .select(ARTICLE_IDX, *TAXONOMY_COLUMNS)
        .collect()
        .sort(ARTICLE_IDX)
    )
    departments = read_departments(departments_file, articles.height)
    articles = articles.join(departments, on=ARTICLE_IDX, how="left", validate="1:1")
    return V2Tables(transactions, customers, articles)


def week_inputs(
    tables: V2Tables, fold: Fold, preprocess: PreprocessConfig, catalog: CatalogConfig
) -> RecallInputs:
    """The inputs as of the week's anchor, with v1's active pool A(a) (configs/catalog.yaml)."""
    active_pool = build_active_pool(
        tables.transactions, fold.anchor, preprocess.day_zero, catalog.active_pool
    )
    return RecallInputs(
        fold.anchor,
        preprocess.day_zero,
        tables.transactions,
        tables.customers,
        tables.articles,
        active_pool,
    )


def sold_pool(inputs: RecallInputs) -> pl.DataFrame:
    """The articles with at least one sale in [a - 28, a): R6's wider pool.

    Returns:
        article_idx (int32) and purchase_line_count, ascending (build_active_pool's form).
    """
    rule = ActivePoolConfig(window_days=SOLD_WINDOW_DAYS, min_purchase_lines=1)
    return build_active_pool(inputs.transactions, inputs.anchor, inputs.day_zero, rule)


def departments_listing_problems(
    entries: Sequence[FileEntry], listing: Sequence[tuple[str, int, str]], inputs_prefix: str
) -> list[str]:
    """Compare the bucket's listing of the departments folder with the manifest (size, md5).

    Args:
        entries: configs/v2/article_departments_manifest.json.
        listing: (object name, size, md5 in base64 or hex) as the bucket lists them.
        inputs_prefix: The inputs folder of the bucket, e.g. "inputs".

    Raises:
        ValueError: If an object is not below {inputs_prefix}/<the departments folder>/.
    """
    prefix = f"{inputs_prefix.rstrip('/')}/"
    folder = f"{prefix}{DEPARTMENTS_FOLDER}/"
    objects: dict[str, tuple[int, str]] = {}
    for name, size, md5 in listing:
        if not name.startswith(folder):
            raise ValueError(f"object {name!r} is not below {folder}")
        objects[name.removeprefix(prefix)] = (size, md5)
    return compare_object_listing(entries, objects)
