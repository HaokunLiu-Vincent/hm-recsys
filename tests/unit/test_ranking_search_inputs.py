"""Tests for hmrec.ranking.search_inputs: the readings of m0's samples and S2b's z-scores.

The z-scores by hand; the training index and values on the tiny fake m0 state
(ranking_search_fake), checked against the samples read directly.
"""

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from ranking_search_fake import build_fake_m0, fake_search_run

from hmrec.ranking.columns import QUERY_ID
from hmrec.ranking.search_inputs import (
    features_of,
    part_values,
    read_index,
    week_parts,
    with_zscores,
)


def test_zscores_by_hand_nan_stays_and_equal_values_give_zero() -> None:
    nan = float("nan")
    frame = pl.DataFrame({
        QUERY_ID: [1, 1, 1, 1, 2, 2, 2, 3, 3],
        "x": [1.0, 2.0, 3.0, nan, 5.0, 5.0, nan, nan, nan],
    }, schema={QUERY_ID: pl.Int32, "x": pl.Float32})  # fmt: skip
    z = with_zscores(frame, ["x"], "__zq")["x__zq"].to_list()
    # query 1: mean 2, population std sqrt(2/3); query 2: all equal -> 0; query 3: all NaN.
    std = math.sqrt(2.0 / 3.0)
    assert z[:3] == pytest.approx([-1 / std, 0.0, 1 / std], rel=1e-6)
    assert math.isnan(z[3]) and z[4:6] == [0.0, 0.0] and math.isnan(z[6])
    assert math.isnan(z[7]) and math.isnan(z[8])
    assert with_zscores(frame, ["x"], "__zq")["x__zq"].dtype == pl.Float32


def test_the_features_of_a_configuration(tmp_path: Path) -> None:
    run = fake_search_run(tmp_path)
    reference = run.settings.lightgbm.reference
    plain = features_of(run.m0.columns, reference, run.settings)
    assert len(plain.names) == 64 and plain.zscored == ()
    zscored = features_of(run.m0.columns, replace(reference, zscore=True), run.settings)
    assert zscored.zscored == ("pop_score", "rep_score", "sib_score", "pop_bucket_score",
                               "tt_dot", "wals_dot")  # fmt: skip
    assert zscored.names[-1] == "wals_dot__zq" and len(zscored.names) == 70
    every = replace(reference, zscore=True, groups=("f0", "f1", "f2", "f3"))
    assert len(features_of(run.m0.columns, every, run.settings).zscored) == 12


def test_the_two_readings_of_the_samples(tmp_path: Path) -> None:
    run = fake_search_run(tmp_path)
    build_fake_m0(run, tmp_path)
    weeks = run.settings.targets["V1"]
    samples = pl.concat([pl.read_parquet(sample) for week in weeks
                         for _, sample in week_parts(run.m0, week)])  # fmt: skip
    with_positive = samples.filter(pl.col("query_positives") > 0)
    whole = read_index(run.m0, weeks, None)
    assert whole.rows == with_positive.height
    assert np.array_equal(whole.labels, with_positive["label"].to_numpy().astype(np.float32))
    one = read_index(run.m0, weeks, 1)
    # one negative per positive: every positive and min(negatives, positives) negatives a query
    per_query = with_positive.group_by(QUERY_ID).agg(
        pl.col("label").sum().alias("p"), (pl.col("label") == 0).sum().alias("n")
    )
    expected = per_query.select(pl.col("p") + pl.min_horizontal("n", "p")).to_series().sum()
    assert one.rows == expected
    assert int(one.groups().sum()) == one.rows


def test_part_values_take_the_zscores_over_the_whole_panel(tmp_path: Path) -> None:
    run = fake_search_run(tmp_path)
    build_fake_m0(run, tmp_path)
    config = replace(run.settings.lightgbm.reference, zscore=True, negatives=1)
    features = features_of(run.m0.columns, config, run.settings)
    index = read_index(run.m0, run.settings.targets["V1"], 1)
    part = index.parts[0]
    values = part_values(part, features, 1)
    assert values.shape == (part.rows, len(features.names)) and values.dtype == np.float32
    wide = pl.read_parquet(part.wide)
    full = with_zscores(wide, features.zscored, features.suffix)
    keep = (
        pl.read_parquet(part.sample)
        .select(
            (pl.col("query_positives") > 0)
            & (pl.col("negative_order").cast(pl.Int64) < pl.col("query_positives").cast(pl.Int64))
        )
        .to_series()
    )
    expected = full.filter(keep).select(features.names).cast(pl.Float32).to_numpy()
    assert np.array_equal(values, expected, equal_nan=True)
