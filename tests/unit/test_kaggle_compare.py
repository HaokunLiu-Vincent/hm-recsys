"""The rehearsal's rule (hmrec.kaggle.compare; the user's rule of 2026-12-14), on hand-made lists.

tol = 1e-6 x max(1, |m0's value|). Float noise within tol passes; a near-tie may swap two ranks
or one pair at a full list's cut; anything else is structural and fails. The Top-12s pass at 99%
of the buyers; a buyer with bit-equal inputs must have bit-equal LightGBM scores; DCNv2 is held to
1e-5 x max(1, |m0's|) on bit-equal rows only.
"""

import numpy as np
import polars as pl

from hmrec.kaggle.compare import (
    bit_equal_buyers,
    bit_equal_check,
    bit_equal_rows,
    channel_check,
    dcn_check,
    top12_check,
    vector_check,
    within_tol,
)
from hmrec.kaggle.settings import Tolerance

TOL = Tolerance(1.0e-6, 1.0)


def channel(rows: list[tuple[int, int, float, int]]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={
            "customer_idx": pl.Int32,
            "article_idx": pl.Int32,
            "score": pl.Float32,
            "rank": pl.Int32,
        },
        orient="row",
    )


OLD = channel(
    [
        (1, 10, 0.9, 1),
        (1, 11, 0.8, 2),
        (1, 12, 0.7, 3),
        (2, 10, 0.6, 1),
        (2, 13, 0.5, 2),
        (2, 14, 0.4, 3),
    ]
)


def test_within_tol_is_relative_with_a_floor_and_nan_matches_only_nan() -> None:
    old = np.array([0.5, 0.5, 1000.0, np.nan, 1.0])
    new = np.array([0.5 + 5e-7, 0.5 + 2e-6, 1000.0 + 5e-4, np.nan, np.nan])
    assert within_tol(new, old, TOL).tolist() == [True, False, True, True, False]


def test_identical_lists_and_float_noise_pass() -> None:
    same = channel_check("c", (OLD, OLD), 3, TOL)
    assert same["passed"] == "True" and same["bit_equal_share"] == "1.000000"
    noisy = OLD.with_columns((pl.col("score").cast(pl.Float64) + 1e-7).cast(pl.Float32))
    found = channel_check("c", (OLD, noisy), 3, TOL)
    assert found["passed"] == "True" and found["outside_tol"] == "0"


def test_a_near_tie_may_swap_two_ranks_but_a_far_swap_fails() -> None:
    tied = channel([(1, 10, 0.9, 1), (1, 11, 0.8, 2), (1, 12, 0.8, 3)])
    swapped = channel([(1, 10, 0.9, 1), (1, 12, 0.8, 2), (1, 11, 0.8, 3)])
    assert channel_check("c", (tied, swapped), 3, TOL)["passed"] == "True"
    far = channel([(1, 11, 0.9, 1), (1, 10, 0.8, 2), (1, 12, 0.7, 3)])
    found = channel_check("c", (OLD.filter(pl.col("customer_idx") == 1), far), 3, TOL)
    assert found["passed"] == "False"


def test_one_pair_at_a_full_lists_cut_is_explained_and_a_middle_one_is_not() -> None:
    at_cut = OLD.with_columns(
        pl.when((pl.col("customer_idx") == 1) & (pl.col("article_idx") == 12))
        .then(99)
        .otherwise(pl.col("article_idx"))
        .alias("article_idx")
    )
    found = channel_check("c", (OLD, at_cut), 3, TOL)
    assert found["passed"] == "True" and found["buyers_with_difference"] == "1"
    in_the_middle = OLD.with_columns(
        pl.when(pl.col("article_idx") == 11)
        .then(98)
        .otherwise(pl.col("article_idx"))
        .alias("article_idx")
    )
    assert channel_check("c", (OLD, in_the_middle), 3, TOL)["passed"] == "False"
    short = OLD.filter(~((pl.col("customer_idx") == 1) & (pl.col("article_idx") == 12)))
    assert channel_check("c", (OLD, short), 3, TOL)["passed"] == "False"


def test_vectors_within_tol_pass_and_a_shifted_vector_fails() -> None:
    index = np.array([3, 1, 2], dtype=np.int32)
    values = np.arange(12, dtype=np.float32).reshape(3, 4) / 10
    customers = np.array([1, 2], dtype=np.int32)
    noisy = values + np.float32(1e-7)
    assert vector_check("v", (index, values), (index, noisy), customers, TOL)["passed"] == "True"
    shifted = values.copy()
    shifted[1, 0] += 0.01
    assert vector_check("v", (index, values), (index, shifted), customers, TOL)["passed"] == "False"


def tops(lists: dict[int, list[int]]) -> pl.DataFrame:
    rows = [
        (customer, article, rank + 1)
        for customer, items in lists.items()
        for rank, article in enumerate(items)
    ]
    return pl.DataFrame(
        rows,
        schema={"customer_idx": pl.Int32, "article_idx": pl.Int32, "rank": pl.Int32},
        orient="row",
    )


def test_the_top12s_pass_at_99_percent_of_the_buyers() -> None:
    base = {customer: list(range(customer, customer + 12)) for customer in range(100)}
    one = {**base, 0: [*base[0][1:], 500]}
    assert top12_check("t", (tops(base), tops(one)), 0.99)["passed"] == "True"
    two = {**one, 1: list(reversed(base[1]))}
    found = top12_check("t", (tops(base), tops(two)), 0.99)
    assert found["passed"] == "False" and found["same"] == "98"


def test_bit_equal_inputs_must_give_bit_equal_lightgbm_and_dcnv2_within_its_tolerance() -> None:
    wide = pl.DataFrame(
        {"customer_idx": [1, 1, 2], "article_idx": [10, 11, 10], "f": [0.5, 0.25, 0.125]}
    )
    noisy = wide.with_columns(
        pl.when(pl.col("customer_idx") == 2).then(0.125 + 1e-9).otherwise(pl.col("f")).alias("f")
    )
    rows = bit_equal_rows((wide, noisy), ["f"])
    pairs_same = pl.DataFrame({"customer_idx": [1, 2], "same": [True, True]})
    buyers = bit_equal_buyers(rows, pairs_same)
    assert buyers.to_list() == [1]
    scores = wide.select("customer_idx", "article_idx", pl.Series("score", [2.0, 1.0, 3.0]))
    lists = tops({1: [10, 11], 2: [10]})
    assert bit_equal_check(buyers, (scores, scores), (lists, lists))["passed"] == "True"
    moved = scores.with_columns(
        pl.when(pl.col("article_idx") == 11)
        .then(1.0 + 1e-12)
        .otherwise(pl.col("score"))
        .alias("score")
    )
    assert bit_equal_check(buyers, (scores, moved), (lists, lists))["passed"] == "False"
    dcn_new = scores.with_columns(pl.col("score") + 5e-6)
    assert dcn_check(rows, (scores, dcn_new), 1.0e-5)["passed"] == "True"
    far = scores.with_columns(
        pl.when(pl.col("customer_idx") == 1)
        .then(pl.col("score") + 1e-3)
        .otherwise(pl.col("score"))
        .alias("score")
    )
    assert dcn_check(rows, (scores, far), 1.0e-5)["passed"] == "False"
    only_unequal = scores.with_columns(
        pl.when(pl.col("customer_idx") == 2)
        .then(pl.col("score") + 1e-3)
        .otherwise(pl.col("score"))
        .alias("score")
    )
    assert dcn_check(rows, (scores, only_unequal), 1.0e-5)["passed"] == "True"
