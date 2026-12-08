"""Tests for hmrec.ranking.search_measure: the order, AP@12 by hand, the pre-ranker's check."""

from pathlib import Path

import numpy as np
import polars as pl
import pytest
from ranking_search_fake import build_fake_m0, fake_search_run

from hmrec.ranking.columns import ARTICLE_IDX, QUERY_ID
from hmrec.ranking.search_inputs import features_of, read_target_part, target_parts
from hmrec.ranking.search_measure import (
    PRERANK,
    Sums,
    add_prerank,
    add_sums,
    check_all_queries,
    order_by_score,
    part_labels,
    prerank_check,
    week_labels,
)

LABEL_SCHEMA = {QUERY_ID: pl.Int32, "fold": pl.Utf8, ARTICLE_IDX: pl.Int32}


def test_ties_go_to_the_smaller_article() -> None:
    keys = pl.DataFrame({QUERY_ID: [1, 1, 1, 2], ARTICLE_IDX: [5, 3, 9, 4]},
                        schema={QUERY_ID: pl.Int32, ARTICLE_IDX: pl.Int32})  # fmt: skip
    top = order_by_score(keys, np.array([0.5, 0.5, 0.9, -1.0]), 2)
    assert top.rows() == [(1, 9, 1), (1, 3, 2), (2, 4, 1)]


def test_ap_at_12_by_hand_with_a_label_outside_the_panel() -> None:
    keys = pl.DataFrame({QUERY_ID: [1, 1, 1], ARTICLE_IDX: [1, 2, 3]},
                        schema={QUERY_ID: pl.Int32, ARTICLE_IDX: pl.Int32})  # fmt: skip
    labels = {"all": pl.DataFrame({QUERY_ID: [1, 1], "fold": ["V1", "V1"],
                                   ARTICLE_IDX: [2, 99]}, schema=LABEL_SCHEMA)}  # fmt: skip
    sums: Sums = {}
    # article 2 ranked first: AP@12 = (1 / 1) / min(12, |G| = 2) = 0.5
    add_sums(sums, 100, order_by_score(keys, np.array([0.1, 0.9, 0.2]), 12), labels, 12)
    # article 2 ranked third: AP@12 = (1 / 3) / 2
    add_sums(sums, 200, order_by_score(keys, np.array([0.9, 0.1, 0.2]), 12), labels, 12)
    assert sums[(100, "all")] == [1.0, 0.5]
    assert sums[(200, "all")] == pytest.approx([1.0, 1 / 6])


def test_the_prerank_check_against_m0s_record(tmp_path: Path) -> None:
    run = fake_search_run(tmp_path)
    answers = build_fake_m0(run, tmp_path)
    labels = week_labels(answers["V2"], "V2", run.settings.measure.slices)
    features = features_of(run.m0.columns, run.settings.lightgbm.reference, run.settings)
    sums: Sums = {}
    for path in target_parts(run.m0, "V2"):
        keys, _ = read_target_part(path, features)
        add_prerank(sums, keys, part_labels(labels, keys), run.settings.measure.k)
    check_all_queries(sums, labels, PRERANK)
    record = run.m0.paths.state_root / "results" / "baselines_labels.csv"
    assert "equals m0's record" in prerank_check(sums, record, "V2", 1e-9)
    sums[(PRERANK, "all")][1] *= 1.001
    with pytest.raises(ValueError, match="m0's record"):
        prerank_check(sums, record, "V2", 1e-9)
