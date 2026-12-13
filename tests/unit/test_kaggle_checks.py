"""The R5 check, the verdict with invented scores, and the walk of m2, on hand-made inputs.

The modules: hmrec.kaggle.r5_check, hmrec.kaggle.verdict, hmrec.kaggle.plan.

The R5 check passes when every customer with factors has rows and every sampled stored score is
the dot product of the factors within tol; it fails on a missing customer or a moved score. The
verdict reads d = first / second - 1 against +-0.01 (the user's decision 2 of 2026-12-14) and the
advisor's ranges; the scores here are invented and stand for no result.
"""

import numpy as np
import polars as pl
import pytest

from hmrec.kaggle.plan import resolve
from hmrec.kaggle.r5_check import compare_rows
from hmrec.kaggle.settings import Tolerance, load_kaggle_settings
from hmrec.kaggle.verdict import Scores, against_range, reading, relative, verdict_rows
from hmrec.paths import get_paths
from hmrec.vectors import UserItemVectors

PATHS = get_paths()
SETTINGS = load_kaggle_settings(PATHS.kaggle_config_file, PATHS.project_root)
TOL = Tolerance(1.0e-6, 1.0)


def fit() -> UserItemVectors:
    users = np.array([[1.0, 0.5], [0.25, 2.0], [0.0, 1.0]], dtype=np.float32)
    items = np.array([[0.5, 0.5], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    return UserItemVectors(np.array([2, 5, 7], dtype=np.int32), users,
                           np.array([0, 1, 2], dtype=np.int32), items)  # fmt: skip


def rows_of(vectors: UserItemVectors, customers: list[int]) -> pl.DataFrame:
    frame = []
    for customer in customers:
        user = vectors.user_vectors[list(vectors.user_customer_idx).index(customer)]
        for article, item in zip(vectors.item_article_idx, vectors.item_vectors, strict=True):
            frame.append((customer, int(article), float(np.dot(user, item))))
    return pl.DataFrame(frame, schema={"customer_idx": pl.Int32, "article_idx": pl.Int32,
                                       "score": pl.Float32}, orient="row")  # fmt: skip


def test_the_r5_check_passes_and_fails_where_it_should() -> None:
    vectors = fit()
    shard = np.arange(0, 6, dtype=np.int32)  # customers 2 and 5 have factors in the shard
    found = compare_rows(rows_of(vectors, [2, 5]), vectors, shard, (4, 42, TOL))
    assert found.passed and found.with_factors == 2 and found.sampled == 4
    missing = compare_rows(rows_of(vectors, [2]), vectors, shard, (4, 42, TOL))
    assert not missing.passed and missing.missing == 1
    moved = rows_of(vectors, [2, 5]).with_columns(pl.col("score") + 1e-3)
    assert not compare_rows(moved, vectors, shard, (6, 42, TOL)).passed


def test_the_verdict_reads_invented_scores_by_the_rule() -> None:
    verdict = SETTINGS.verdict
    assert relative(0.0396, 0.036) == pytest.approx(0.1)
    assert reading(0.01, verdict) == "above on the Kaggle week"
    assert reading(-0.01, verdict) == "below on the Kaggle week"
    assert reading(0.0099, verdict) == "cannot be told apart on this week"
    assert [against_range(d, 0.03, 0.07) for d in (0.02, 0.05, 0.08)] == [
        "below",
        "inside",
        "above",
    ]
    rows = verdict_rows(Scores(0.0360, 0.0380, 0.0355, 0.0377), verdict)
    by_pair = {row["pair"]: row for row in rows}
    blend_v1 = by_pair["blend_over_v1"]
    assert float(blend_v1["d"]) == pytest.approx(0.038 / 0.036 - 1)
    assert blend_v1["reading"] == "above on the Kaggle week" and blend_v1["prediction"] == "inside"
    blend_lgb = by_pair["blend_over_lightgbm"]
    assert blend_lgb["reading"] == "cannot be told apart on this week"
    assert blend_lgb["prediction"] == "inside"
    with pytest.raises(ValueError, match="MAP@12"):
        verdict_rows(Scores(0.036, 1.5, 0.035, 0.037), verdict)


def test_the_walk_starts_with_the_rehearsal_and_holds_the_shards_after_k01() -> None:
    first = resolve(SETTINGS, set())
    assert first.runnable == ("r-base",)
    done = {"r-base", "r-shard-R01", "r-shard-R02", "r-dcn-R01", "r-dcn-R02"}
    assert resolve(SETTINGS, done).runnable == ("r-compare",)
    trained = done | {"r-compare", "k-base", "chain-r6", "chain-r12", "samples-T4", "prerank-K",
                      "lgb-K", "dcn-K"}  # fmt: skip
    assert resolve(SETTINGS, trained).runnable == ("shard-K01",)
    k01 = trained | {"shard-K01", "dcn-K01"}
    assert set(resolve(SETTINGS, k01).runnable) == {f"shard-K{index:02d}" for index in range(2, 19)}
