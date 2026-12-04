"""The settings of the union search, and the week's pairs from files (v2-s2-m3)."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from hmrec.paths import get_paths
from hmrec.recall_search.measure import week_labels
from hmrec.union_search.allocate import channel_bands
from hmrec.union_search.pairs import build_week_pairs, load_week_pairs, save_week_pairs
from hmrec.union_search.settings import check_settings, load_union_settings

SETTINGS = load_union_settings(get_paths().union_search_config_file)


def test_the_committed_settings() -> None:
    assert SETTINGS.channel_names == (
        "r1_popularity", "r2_repurchase", "r3_sibling", "r4_itemcf", "r5_wals", "r6_twotower",
        "r7_coldstart", "r8_category_pop", "r9_content_active", "r10_transition",
        "r11_trending", "r12_sequential",
    )  # fmt: skip
    assert SETTINGS.max_cutoffs() == {
        "r1_popularity": 300, "r2_repurchase": 100, "r3_sibling": 100, "r4_itemcf": 400,
        "r5_wals": 400, "r6_twotower": 1000, "r7_coldstart": 200, "r8_category_pop": 300,
        "r9_content_active": 200, "r10_transition": 300, "r11_trending": 150,
        "r12_sequential": 400,
    }  # fmt: skip
    start = SETTINGS.start_quotas(SETTINGS.channel_names)
    assert {name: quota for name, quota in start.items() if quota} == {
        "r2_repurchase": 100,
        "r3_sibling": 100,
    }
    assert SETTINGS.budgets == (800, 1000, 1200, 1500) and SETTINGS.step == 50
    assert SETTINGS.slice_channels == {"r7_coldstart": "new_article", "r11_trending": "no_history"}
    bands = channel_bands(SETTINGS)
    # 73 steps from the start to every maximum; the signature fits 36 bits.
    assert int(bands.max_bands[~bands.whole].sum()) == 73 and int(bands.bits.sum()) == 36


def test_settings_that_contradict_each_other_are_refused() -> None:
    with pytest.raises(ValueError, match="multiple"):
        check_settings(replace(SETTINGS, step=70))
    with pytest.raises(ValueError, match="unknown"):
        check_settings(replace(SETTINGS, inclusion_candidates=("r13_new",)))
    with pytest.raises(ValueError, match="ascending"):
        check_settings(replace(SETTINGS, budgets=(1000, 800)))


def write_file(path: Path, rows: list[tuple[int, int, int]]) -> Path:
    """A candidates file of (query_id, article_idx, rank) rows."""
    pl.DataFrame(
        rows, schema={"query_id": pl.Int32, "article_idx": pl.Int32, "rank": pl.Int16}, orient="row"
    ).write_parquet(path)
    return path


def test_pairs_from_files_with_their_labels(tmp_path: Path) -> None:
    first = write_file(tmp_path / "a.parquet", [(7, 5, 1), (7, 2, 2), (7, 9, 3), (8, 2, 1)])
    second = write_file(tmp_path / "b.parquet", [(8, 3, 1), (7, 2, 1), (8, 2, 2)])
    queries = pl.DataFrame({"query_id": [7, 8]}, schema={"query_id": pl.Int32})
    labels = pl.DataFrame(
        {"query_id": [7, 7, 8], "article_idx": [2, 4, 3]},
        schema={"query_id": pl.Int32, "article_idx": pl.Int32},
    )
    articles = labels.with_columns(pl.lit("old").alias("article_slice"))
    users = queries.with_columns(pl.lit("active").alias("user_slice"))
    week = week_labels(queries, labels, articles, users)
    # Cutoff 2 for a: its rank 3 (article 9) is not read; chunks of one query.
    pairs = build_week_pairs("D1", {"a": first, "b": second}, {"a": 2, "b": 2}, week, 1)
    assert pairs.offsets.tolist() == [0, 2, 4]
    assert pairs.articles.tolist() == [2, 5, 2, 3]
    assert pairs.ranks.tolist() == [[2, 1], [1, 0], [1, 2], [0, 1]]
    # Labels (7, 2), (7, 4) - returned by no channel - and (8, 3).
    assert pairs.label_pair.tolist() == [0, 4, 3]
    assert pairs.is_label.tolist() == [True, False, False, True]
    assert pairs.n_labels.tolist() == [2, 1]
    save_week_pairs(pairs, tmp_path / "saved")
    loaded = load_week_pairs(tmp_path / "saved", "D1")
    assert loaded.channels == ("a", "b") and np.array_equal(loaded.ranks, pairs.ranks)
    stray = write_file(tmp_path / "c.parquet", [(9, 1, 1)])
    with pytest.raises(ValueError, match="not queries of the week"):
        build_week_pairs("D1", {"c": stray}, {"c": 2}, week, 1)
