"""The shared pieces of R7-R11 (hmrec.recall_v2; v2-s2-m0).

Histories with days, the content decay and ranking, the inputs (departments, the wider
pool) and the settings.

Every number is small enough to check by hand; the expected values say how.
"""

import math
from dataclasses import fields
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from conftest import FIXTURE_DAY_ZERO, make_recall_inputs, make_transactions
from hmrec.recall.base import OutputSpec
from hmrec.recall_v2.content import normalized_history, rank_score_panel
from hmrec.recall_v2.histories import recent_purchase_history_days
from hmrec.recall_v2.inputs import build_departments, read_departments, sold_pool
from hmrec.recall_v2.settings import (
    R7Config,
    R8Config,
    parse_channel_config,
)

ANCHOR = date(2020, 2, 10)  # day 40 of the fixture


def test_histories_with_days_are_newest_first_and_ignore_lines_from_the_anchor() -> None:
    # Customer 0: article 3 on day 10, articles 1 and 2 on day 30 (ascending within a
    # day), and a repeat of article 1 on day 30 (one purchase per day). Day 40 is the
    # anchor and must not appear.
    rows = [(0, 3, 10), (0, 2, 30), (0, 1, 30), (0, 1, 30), (0, 5, 40), (1, 4, 41)]
    transactions = make_transactions(rows).lazy()
    customers = np.array([0, 1, 0], dtype=np.int32)
    articles, days, filled = recent_purchase_history_days(
        transactions, customers, ANCHOR, FIXTURE_DAY_ZERO, 4, 9
    )
    assert articles[0].tolist() == [1, 2, 3, 9]
    assert days[0].tolist() == [30, 30, 10, -1]
    assert filled[0].tolist() == [True, True, True, False]
    # Customer 1 bought only after the anchor: an empty history.
    assert not filled[1].any() and articles[1].tolist() == [9, 9, 9, 9]
    # A repeated customer gets the same history in each of its rows.
    assert articles[2].tolist() == articles[0].tolist()


def test_the_decay_does_not_depend_on_the_calendar_origin() -> None:
    vectors = torch.tensor([[[1.0, 0], [0, 1.0], [0, 0]]])
    usable = torch.tensor([[True, True, False]])
    recent, _ = normalized_history(vectors, torch.tensor([[51, 21, -1]]), usable, 30.0)
    old, present = normalized_history(vectors, torch.tensor([[-12000, -12030, -1]]), usable, 30.0)
    assert present.item()
    assert torch.equal(old, recent)
    # Weights 1 and exp(-30/30): the unit vector [1, e^-1] / sqrt(1 + e^-2).
    norm = math.sqrt(1 + math.exp(-2))
    assert recent[0].tolist() == pytest.approx([1 / norm, math.exp(-1) / norm])


def test_a_score_panel_keeps_the_first_equal_articles_at_the_cutoff() -> None:
    spec = OutputSpec(channel="panel")
    scores = torch.tensor([[0.5, 0.9, 0.5, 0.5], [0.1, 0.2, 0.3, 0.4]])
    articles = np.array([2, 5, 7, 9], dtype=np.int32)
    eligible = torch.tensor([[True], [False]])
    table = rank_score_panel(scores, np.array([10, 11]), articles, 2, spec, eligible)
    # Query 10: 0.9 (article 5), then the first of three ties at 0.5 (article 2).
    # Query 11 is not eligible: no rows.
    assert table["query_id"].to_list() == [10, 10]
    assert table["article_idx"].to_list() == [5, 2]
    with pytest.raises(ValueError, match="not finite"):
        rank_score_panel(torch.tensor([[float("nan")]]), np.array([1]), np.array([0]), 1, spec)


def test_the_departments_table_covers_the_catalog_once() -> None:
    raw = pl.DataFrame({"article_id": ["0100", "0200", "0300"], "department_no": [7, 8, 7]}).lazy()
    id_map = pl.DataFrame(
        {"article_idx": [1, 0, 2], "article_id": ["0200", "0100", "0300"]},
        schema={"article_idx": pl.Int32, "article_id": pl.String},
    )
    table = build_departments(raw, id_map)
    assert table.rows() == [(0, 7), (1, 8), (2, 7)]
    assert table.schema == pl.Schema({"article_idx": pl.Int32, "department_no": pl.Int16})
    missing = pl.DataFrame({"article_id": ["0100"], "department_no": [7]}).lazy()
    with pytest.raises(ValueError, match="no department"):
        build_departments(missing, id_map)


def test_reading_the_departments_table_refuses_a_gap(tmp_path: Path) -> None:
    path = tmp_path / "departments.parquet"
    pl.DataFrame(
        {"article_idx": [0, 1, 2], "department_no": [7, 8, 7]},
        schema={"article_idx": pl.Int32, "department_no": pl.Int16},
    ).write_parquet(path)
    assert read_departments(path, 3)["department_no"].to_list() == [7, 8, 7]
    with pytest.raises(ValueError, match="one department for each"):
        read_departments(path, 4)


def test_the_wider_pool_is_one_sale_in_28_days() -> None:
    # Anchor day 40: the window is [12, 40). Article 0 sold once on day 12, article 1 on
    # day 11, article 2 on the anchor day (poison), article 3 three times on day 39.
    rows = [(0, 0, 12), (0, 1, 11), (0, 2, 40), (1, 3, 39), (1, 3, 39), (2, 3, 39)]
    pool = sold_pool(make_recall_inputs(rows, 40))
    assert pool["article_idx"].to_list() == [0, 3]


def test_the_settings_check_types_choices_and_rules() -> None:
    raw7 = {
        "pool": "fresh",
        "w_new_days": 28,
        "relaxed_window_days": 28,
        "scorer": "content",
        "history_length": 20,
        "decay_tau_days": 30,
        "image_weight": 0.5,
        "text_weight": 0.5,
        "no_history_window_days": 7,
        "no_history_tau_days": 3,
        "quota": 200,
    }
    config = parse_channel_config("r7_coldstart", raw7, "r7")
    assert isinstance(config, R7Config) and config.decay_tau_days == 30.0
    with pytest.raises(ValueError, match="sum to 1"):
        parse_channel_config("r7_coldstart", {**raw7, "image_weight": 0.7}, "r7")
    with pytest.raises(ValueError, match="pool"):
        parse_channel_config("r7_coldstart", {**raw7, "pool": "unsold_sibling"}, "r7")
    with pytest.raises(ValueError, match="w_new_days"):
        parse_channel_config("r7_coldstart", {**raw7, "w_new_days": 14.5}, "r7")
    raw8 = {field.name: None for field in fields(R8Config)} | {
        "taxonomy": "product_type",
        "price_kernel": True,
        "history_days": 180,
        "history_tau_days": 60,
        "pop_days": 7,
        "pop_tau_days": 3,
        "index_group_weight": 0.5,
        "price_log_sigma": 0.5,
        "quota": 300,
    }
    with pytest.raises(ValueError, match="price kernel belongs to the hierarchical"):
        parse_channel_config("r8_category_pop", raw8, "r8")
    with pytest.raises(ValueError, match="unknown channel"):
        parse_channel_config("r12_sequential", raw8, "r12")
