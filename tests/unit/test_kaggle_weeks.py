"""The views of the fold manifest and the query lists of every customer (hmrec.kaggle.weeks).

- K follows T4 in K's view; a K shard follows T4 in its own view; a rehearsal shard has T4's
  anchor and follows T3 (it replaces T4); configs/fold_manifest.yaml itself is unchanged;
- a query list holds every given customer once: query_id = base + customer_idx, in
  customer_idx order, with the dtypes of a week's query list; a repeated customer is refused.
"""

from datetime import date

import numpy as np
import polars as pl
import pytest

from hmrec.data.folds import Fold, load_fold_manifest
from hmrec.data.queries import QUERIES_SCHEMA
from hmrec.kaggle.settings import load_kaggle_settings
from hmrec.kaggle.weeks import (
    after,
    customer_of,
    k_manifest,
    query_base,
    query_list,
    shard_manifest,
)
from hmrec.paths import get_paths

PATHS = get_paths()
SETTINGS = load_kaggle_settings(PATHS.kaggle_config_file, PATHS.project_root)
MANIFEST = load_fold_manifest(PATHS.fold_manifest_file)


def test_k_follows_t4_and_the_manifest_is_unchanged() -> None:
    view = k_manifest(SETTINGS, MANIFEST)
    assert view.names[-2:] == ("T4", "K") and view.get("K").anchor == date(2020, 9, 23)
    assert view.get("K").phase == "K"
    assert "K" not in MANIFEST.names and len(view.folds) == len(MANIFEST.folds) + 1


def test_a_shard_is_a_week_after_t4_and_a_rehearsal_shard_replaces_t4() -> None:
    k07 = shard_manifest(SETTINGS, MANIFEST, "K07")
    assert k07.names[-2:] == ("T4", "K07") and k07.get("K07").anchor == date(2020, 9, 23)
    r01 = shard_manifest(SETTINGS, MANIFEST, "R01")
    assert r01.names[-2:] == ("T3", "R01")
    assert r01.get("R01").anchor == MANIFEST.get("T4").anchor and r01.get("R01").phase == "R"
    with pytest.raises(ValueError, match="does not follow"):
        after(MANIFEST, "T4", Fold("X", "K", date(2020, 9, 20), date(2020, 9, 26)))


def test_a_query_list_holds_every_customer_by_its_idx() -> None:
    fold = Fold("K03", "K", date(2020, 9, 23), date(2020, 9, 29))
    customers = np.array([12, 10, 11], dtype=np.int32)
    queries = query_list(customers, fold, 160_000_000)
    assert queries.schema == QUERIES_SCHEMA
    assert queries["query_id"].to_list() == [160_000_010, 160_000_011, 160_000_012]
    assert queries["customer_idx"].to_list() == [10, 11, 12]
    assert queries["fold"].unique().to_list() == ["K03"]
    ids = queries["query_id"].to_numpy()
    assert customer_of(SETTINGS, "K03", ids).tolist() == [10, 11, 12]
    assert query_base(SETTINGS, "R01") == 170_000_000 and query_base(SETTINGS, "K01") == 160_000_000
    with pytest.raises(ValueError, match="repeats"):
        query_list(np.array([1, 1], dtype=np.int32), fold, 0)
    assert isinstance(queries, pl.DataFrame)
