"""The measurements of a week from small files, and the search settings (hmrec.recall_search).

The files are written by hand: two queries (10, 11); every count is in the comments.
"""

from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml

from hmrec.locks import ALL_CHANNELS
from hmrec.recall_search.measure import WeekLabels, measure_week, pair_keys
from hmrec.recall_search.settings import (
    ABLATION_ROLE,
    DEFAULT_ROLE,
    load_search_settings,
    parse_search_settings,
    search_configurations,
    week_steps,
)

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs" / "v2" / "recall_search.yaml"


def _file(path: Path, rows: list[tuple[int, int, int]]) -> Path:
    pl.DataFrame(
        rows, schema={"query_id": pl.Int32, "article_idx": pl.Int32, "rank": pl.Int32}, orient="row"
    ).write_parquet(path)
    return path


def _labels() -> WeekLabels:
    pairs = [(10, 1), (10, 2), (11, 5)]
    query = np.array([pair[0] for pair in pairs], dtype=np.int32)
    return WeekLabels(
        query_ids=np.array([10, 11], dtype=np.int32),
        label_query=query,
        label_keys=pair_keys(query, np.array([pair[1] for pair in pairs])),
        label_rows=np.array([0, 0, 1], dtype=np.int64),
        new_article=np.array([False, False, True]),
        no_history=np.array([False, True]),
    )


def test_base_hits_ranks_and_rows_outside_the_base(tmp_path: Path) -> None:
    # The base: R1 holds (10,1) at rank 2 (its quota 1 keeps only rank 1, article 9);
    # R6 holds (10,2) at rank 1; the other v1 files are empty.
    base = {channel: _file(tmp_path / f"{channel}.parquet", []) for channel in ALL_CHANNELS}
    base["r1_popularity"] = _file(tmp_path / "r1.parquet", [(10, 9, 1), (10, 1, 2)])
    base["r6_twotower"] = _file(tmp_path / "r6.parquet", [(10, 2, 1)])
    quotas: dict[str, int] = dict.fromkeys(ALL_CHANNELS, 1)
    files = {
        "r7_coldstart.x": _file(tmp_path / "x.parquet", [(10, 2, 1), (10, 7, 2), (11, 5, 1)]),
        "r6_twotower.sold28": _file(tmp_path / "r6s.parquet", [(10, 2, 1), (11, 6, 1)]),
    }
    measures = measure_week(
        _labels(), base, quotas, files, "r6_twotower", {"r6_twotower.sold28"}, chunk_size=1
    )
    # (10,1) is rank 2 of R1, beyond its quota 1: not a base hit. (10,2) is R6's.
    assert measures.base_hit.tolist() == [False, True, False]
    assert measures.base5_hit.tolist() == [False, False, False]
    x = measures.files["r7_coldstart.x"]
    assert x.label_rank.tolist() == [0, 1, 1]
    # q10: 2 rows, of which (10,7) is outside the base {(10,9), (10,2)}; q11: 1 row, outside.
    assert x.rows_per_query.tolist() == [2, 1] and x.unique_per_query.tolist() == [1, 1]
    # R6's pool variant is measured against the five others: (10,2) is outside them.
    r6 = measures.files["r6_twotower.sold28"]
    assert r6.label_rank.tolist() == [0, 1, 0] and r6.unique_per_query.tolist() == [1, 1]


def test_the_repository_settings_and_their_configurations() -> None:
    settings = load_search_settings(CONFIG)
    assert settings.folds == ("D1", "D2", "D3", "D4")
    assert settings.reference_quotas == {
        "r1_popularity": 200, "r2_repurchase": 100, "r3_sibling": 100,
        "r4_itemcf": 300, "r5_wals": 300, "r6_twotower": 500,
    }  # fmt: skip
    assert settings.ladder("r11_trending") == (50, 100, 150)
    assert settings.ladder("r6_twotower")[-1] == 700
    configurations = search_configurations(settings)
    counts: dict[str, int] = {}
    for configuration in configurations:
        counts[configuration.channel] = counts.get(configuration.channel, 0) + 1
    # R7 9 + 2 ablations, R8 9 + 1, R9 4 + 2, R10 9, R11 9, R6 2 pools.
    assert counts == {
        "r7_coldstart": 11, "r8_category_pop": 10, "r9_content_active": 6,
        "r10_transition": 9, "r11_trending": 9, "r6_twotower": 2,
    }  # fmt: skip
    first = [c for c in configurations if c.role == DEFAULT_ROLE]
    assert [c.name for c in first] == [
        "r7_coldstart.content.fresh28",
        "r8_category_pop.product_type.d180",
        "r9_content_active.balanced.tau30",
        "r10_transition.directed.d90",
        "r11_trending.momentum_3d.index_age_global",
        "r6_twotower.active",
    ]
    ablations = [c.name for c in configurations if c.role == ABLATION_ROLE]
    assert "r8_category_pop.hierarchical_no_price" in ablations and len(ablations) == 5
    steps = week_steps(settings)
    assert steps[:2] == ["r6_vectors", "r1_popularity"] and len(steps) == 2 + 47


def test_the_settings_refuse_a_week_a_decay_and_a_default_that_is_not_first() -> None:
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="D weeks only"):
        parse_search_settings({**raw, "folds": ["D1", "V1"]})
    bad = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    bad["grids"]["r8_category_pop"]["window"]["d90"]["history_tau_days"] = 45.0
    with pytest.raises(ValueError, match="history_days / 3"):
        parse_search_settings(bad)
    swapped = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    pools = swapped["grids"]["r7_coldstart"]["pool"]
    swapped["grids"]["r7_coldstart"]["pool"] = {"fresh14": pools["fresh14"], **pools}
    with pytest.raises(ValueError, match="first option of every axis must be the default"):
        parse_search_settings(swapped)
    unknown = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    unknown["slices"]["channel_slices"]["r9_content_active"] = "zero_prior_sale"
    with pytest.raises(ValueError, match="channel_slices"):
        parse_search_settings(unknown)
