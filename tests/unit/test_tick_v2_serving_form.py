"""o8-publish's serving form of a full-customer release (v2-s6-m2; docs/mlops_v2.md §8.1, §11).

A made-up release of two shards (query base 170,000,000; top_k = 2; articles 0000000100 ... 105):

    customer_idx  customer_id   age bucket    served Top-2 (article_idx)   shard
    0             customer-c    A             1, 2                          S01
    1             customer-a    AGE_UNKNOWN   3, 4                          S01
    2             customer-e    A             5, 0                          S01
    3             customer-b    A             2, 3                          S02
    4             customer-d    AGE_UNKNOWN   4, 5                          S02

R1's lists: bucket A [1, 2, 3], "age missing" [4, 2, 0]. So, by hand: the form's customers sorted
by id are a, b, c, d, e (rows of customers 1, 3, 0, 4, 2), and the fallback is the first two of
the "age missing" list, articles 4 and 2 (0000000104, 0000000102), read from S01's R1 part (the
first shard that holds such a customer). The processed inputs, the query lists (o1-base's writer),
the committed folders (commit_folder) and the form (write_serving_set) are all real writers'. The
last test runs o8-publish's step (publish_full.serving_form): built once into releases/<id>/serving
of the pipeline state and loaded with the service's loader before the manifest is written.
"""

import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import polars as pl
import pytest
from tick_v2_example import (
    ARTICLE_IDS,
    PREPROCESS,
    T4,
    commit,
    state_paths,
    top_frame,
    write_processed,
    write_queries,
)

from hmrec.paths import RecallDiagnosisPaths
from hmrec.serving_release import ReleaseError, ReleaseInfo, load_checked_serving
from hmrec.serving_set import SERVING_RECORD_FILE, read_serving_record
from hmrec.tick_v2.layout import PipelineState
from hmrec.tick_v2.publish_full import ReleaseRef, serving_form
from hmrec.tick_v2.serving_form import (
    FormInputs,
    blend_sha256,
    bucket_list,
    fallback_articles,
    prediction_sha256,
    served_predictions,
    serving_arrays,
    write_form,
)
from hmrec.tick_v2.settings import file_sha256
from hmrec.tick_v2.view import TickView

BASE, TOP_K = 170_000_000, 2
WORK = "s6m2-pipeline-20200916-a1"
CUSTOMERS = {0: ("customer-c", "A"), 1: ("customer-a", "AGE_UNKNOWN"), 2: ("customer-e", "A"),
             3: ("customer-b", "A"), 4: ("customer-d", "AGE_UNKNOWN")}  # fmt: skip
LISTS = {0: (1, 2), 1: (3, 4), 2: (5, 0), 3: (2, 3), 4: (4, 5)}
SHARDS = {"S01": (0, 1, 2), "S02": (3, 4)}
R1 = {"A": (1, 2, 3), "AGE_UNKNOWN": (4, 2, 0)}


def article_map() -> pl.DataFrame:
    """article_idx 0..5 -> 0000000100 ... 0000000105."""
    return pl.DataFrame({"article_idx": pl.Series(range(6), dtype=pl.Int32),
                         "article_id": list(ARTICLE_IDS)})  # fmt: skip


def customer_map() -> pl.DataFrame:
    """customer_idx -> customer_id of the table above."""
    return pl.DataFrame({"customer_idx": pl.Series(list(CUSTOMERS), dtype=pl.Int32),
                         "customer_id": [entry[0] for entry in CUSTOMERS.values()]})  # fmt: skip


def r1_frame(customers: tuple[int, ...]) -> pl.DataFrame:
    """R1's rows of the customers: their bucket's list at ranks 1..3."""
    rows = [(BASE + c, rank, article) for c in customers
            for rank, article in enumerate(R1[CUSTOMERS[c][1]], start=1)]  # fmt: skip
    return pl.DataFrame({
        "query_id": pl.Series([row[0] for row in rows], dtype=pl.Int32),
        "rank": pl.Series([row[1] for row in rows], dtype=pl.Int32),
        "article_idx": pl.Series([row[2] for row in rows], dtype=pl.Int32),
    })  # fmt: skip


def release_state(tmp_path: Path, shards: dict[str, tuple[int, ...]] = SHARDS) -> tuple[
    TickView, list[Path]
]:  # fmt: skip
    """The work state of the release (see the module docstring); the view and the Top-2 folders.

    The view holds what write_form reads: the paths, the preprocess config, top_k, the tick.
    """
    paths = state_paths(tmp_path, WORK)
    write_processed(paths, CUSTOMERS)
    folders = []
    for shard, customers in shards.items():
        write_queries(paths, shard, customers, BASE)
        commit(paths.search_week_dir(shard) / "r1_popularity",
               {"part-00000.parquet": r1_frame(customers)}, {"fold": shard})  # fmt: skip
        lists = {customer: LISTS[customer] for customer in customers}
        top12 = {"part-00000.parquet": top_frame(lists, BASE)}
        folders.append(commit(paths.final_test_dir("top12-blend", shard), top12, {"week": shard}))
    view = SimpleNamespace(
        paths=paths, m0=SimpleNamespace(stage3=SimpleNamespace(preprocess=PREPROCESS)),
        settings=SimpleNamespace(top_k=TOP_K), tick=SimpleNamespace(anchor=T4, week="T4"),
    )  # fmt: skip
    return cast(TickView, view), folders


def test_the_ranker_and_prediction_sha256() -> None:
    lightgbm, dcn = "a" * 64, "b" * 64
    expected = hashlib.sha256(f"s2f1={lightgbm}\nc={dcn}\n".encode("ascii")).hexdigest()
    assert blend_sha256(lightgbm, dcn) == expected
    assert blend_sha256(dcn, lightgbm) != expected


def test_the_prediction_sha256_is_of_the_files_sha256_in_shard_order(tmp_path: Path) -> None:
    _, folders = release_state(tmp_path)
    first, second = (file_sha256(folder / "part-00000.parquet") for folder in folders)
    expected = hashlib.sha256(f"{first}\n{second}\n".encode("ascii")).hexdigest()
    assert prediction_sha256(folders) == expected
    assert prediction_sha256(folders[::-1]) != expected


def test_the_served_rows_become_customers_rows_in_id_order(tmp_path: Path) -> None:
    _, folders = release_state(tmp_path)
    predictions = served_predictions(folders, BASE)
    assert predictions["customer_idx"].to_list() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    assert predictions["customer_idx"].dtype == pl.Int32
    customer_ids, top, article_ids = serving_arrays(predictions, (customer_map(), article_map()),
                                                    TOP_K)  # fmt: skip
    assert customer_ids.tolist() == [b"customer-a", b"customer-b", b"customer-c", b"customer-d",
                                     b"customer-e"]  # fmt: skip
    assert top.dtype == np.int32 and top.tolist() == [[3, 4], [2, 3], [1, 2], [4, 5], [5, 0]]
    assert article_ids.tolist() == [article.encode("ascii") for article in ARTICLE_IDS]


def test_rows_that_are_not_a_whole_top_k_are_refused() -> None:
    def frame(customers: list[int], ranks: list[int]) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "customer_idx": pl.Series(customers, dtype=pl.Int32),
                "rank": pl.Series(ranks, dtype=pl.Int32),
                "article_idx": pl.Series([0] * len(ranks), dtype=pl.Int32),
            }
        )

    maps = (customer_map(), article_map())
    with pytest.raises(ValueError, match="not 2 per customer"):
        serving_arrays(frame([0, 0, 1], [1, 2, 1]), maps, TOP_K)
    with pytest.raises(ValueError, match="not ranks 1..2"):
        serving_arrays(frame([0, 0], [2, 1]), maps, TOP_K)
    with pytest.raises(ValueError, match="does not have 2 rows in a row"):
        serving_arrays(frame([0, 1], [1, 2]), maps, TOP_K)
    with pytest.raises(ValueError, match="customer ids are missing"):
        serving_arrays(frame([7, 7], [1, 2]), maps, TOP_K)
    with pytest.raises(ValueError, match="0 .. n_articles - 1"):
        serving_arrays(frame([0, 0], [1, 2]), (customer_map(), article_map().slice(1)), TOP_K)


def test_the_bucket_list_is_shared_by_the_buckets_queries() -> None:
    rows = r1_frame((0, 1, 4))
    queries = pl.DataFrame({"query_id": pl.Series([BASE + 1, BASE + 4], dtype=pl.Int32)})
    assert bucket_list(rows.filter(pl.col("rank") <= 2), queries, 2) == [4, 2]
    assert bucket_list(rows, queries, 3) == [4, 2, 0]
    other = rows.with_columns(
        pl.when((pl.col("query_id") == BASE + 4) & (pl.col("rank") == 2))
        .then(pl.lit(5, dtype=pl.Int32))
        .otherwise(pl.col("article_idx"))
        .alias("article_idx")
    )
    with pytest.raises(ValueError, match="different R1 articles at one rank"):
        bucket_list(other, queries, 3)
    with pytest.raises(ValueError, match="do not hold the ranks 1..3"):
        bucket_list(rows.filter(pl.col("rank") != 2), queries, 3)


def test_the_form_is_written_once_and_loads_with_the_services_loader(tmp_path: Path) -> None:
    view, folders = release_state(tmp_path)
    ranker = blend_sha256("a" * 64, "b" * 64)
    inputs = FormInputs(("S01", "S02"), folders, BASE, ranker, "run-9", "c" * 40)
    folder = tmp_path / "bucket" / "states" / "s6m2-pipeline" / "releases" / "2020-09-16-a1"
    record = write_form(view, inputs, ("published", "2020-09-16-a1"), folder / "serving")
    description = record.description
    assert (description.anchor, description.week, description.mode) == ("2020-09-16", "T4",
                                                                         "published")  # fmt: skip
    assert (description.prediction_sha256, description.ranker_sha256) == (
        prediction_sha256(folders), ranker)  # fmt: skip
    assert (description.built_by, description.git_commit) == ("run-9", "c" * 40)
    assert (record.n_customers, record.top_k, record.n_articles) == (5, 2, 6)
    assert record.model_version == ranker[:12]
    r1_part = view.paths.search_week_dir("S01") / "r1_popularity" / "part-00000.parquet"
    fallback = description.fallback
    assert fallback.age_bucket == "AGE_UNKNOWN"
    assert fallback.article_ids == ("0000000104", "0000000102")
    assert fallback.source == f"states/{WORK}/search/S01/r1_popularity/part-00000.parquet"
    assert fallback.source_sha256 == file_sha256(r1_part)
    assert read_serving_record(folder / "serving") == record
    sha = file_sha256(folder / "serving" / SERVING_RECORD_FILE)
    info = ReleaseInfo("2020-09-16-a1", "2020-09-16", "published", "blend", "")
    serving = load_checked_serving(info, folder / "serving", sha)
    assert serving.recommend("customer-d") == (("0000000104", "0000000105"), "ranker")
    assert serving.recommend("customer-x") == (("0000000104", "0000000102"), "fallback")
    with pytest.raises(ReleaseError, match="the serving form is of 2020-09-16"):
        load_checked_serving(ReleaseInfo("2020-09-23-a1", "2020-09-23", "published", "blend", ""),
                             folder / "serving", sha)  # fmt: skip
    with pytest.raises(FileExistsError, match="never replaced"):
        write_form(view, inputs, ("published", "2020-09-16-a1"), folder / "serving")


def test_a_release_without_an_age_missing_customer_has_no_fallback(tmp_path: Path) -> None:
    view, _ = release_state(tmp_path, {"S01": (0, 2), "S02": (3,)})
    with pytest.raises(ValueError, match="no query of the release has a customer"):
        fallback_articles(view, ("S01", "S02"), TOP_K)


def test_the_fallback_comes_from_the_first_shard_that_holds_one(tmp_path: Path) -> None:
    view, _ = release_state(tmp_path, {"S01": (0, 2), "S02": (3, 4)})
    articles, source = fallback_articles(view, ("S01", "S02"), TOP_K)
    paths = cast(RecallDiagnosisPaths, view.paths)
    assert articles == [4, 2]
    assert source == paths.search_week_dir("S02") / "r1_popularity" / "part-00000.parquet"


def test_o8_publish_builds_the_form_once_and_loads_it_before_the_manifest(tmp_path: Path) -> None:
    view, _ = release_state(tmp_path)
    paths = cast(RecallDiagnosisPaths, view.paths)
    lgb = commit(paths.final_test_dir("lgb_model", "T4"), {"model.txt": b"trees"}, {})
    dcn = commit(paths.final_test_dir("dcn_model", "T4"), {"model.pt": b"weights"}, {})
    state = PipelineState(paths.state_root.parent / "s6m2-pipeline")
    ref = ReleaseRef(state, "2020-09-16-a1", "published", "blend", BASE)
    check, field = serving_form(view, ref, ("S01", "S02"), ("run-9", "c" * 40))
    folder = state.release_dir("2020-09-16-a1") / "serving"
    assert check.passed and check.detail.startswith("5 customers; fallback")
    assert field == {"folder": "releases/2020-09-16-a1/serving",
                     "record_sha256": file_sha256(folder / SERVING_RECORD_FILE)}  # fmt: skip
    ranker = blend_sha256(file_sha256(lgb / "model.txt"), file_sha256(dcn / "model.pt"))
    assert read_serving_record(folder).description.ranker_sha256 == ranker
    files = {path: path.read_bytes() for path in folder.iterdir()}
    assert serving_form(view, ref, ("S01", "S02"), ("run-10", "d" * 40)) == (check, field)
    assert {path: path.read_bytes() for path in folder.iterdir()} == files  # not built again
    # A degraded release serves the LightGBM arm alone; one that serves the blend is refused.
    wrong = ReleaseRef(state, "2020-09-16-a2", "degraded", "blend", BASE)
    refused, none = serving_form(view, wrong, ("S01", "S02"), ("run-9", "c" * 40))
    assert not refused.passed and "(degraded) serves 'blend'" in refused.detail and none is None
