"""Pooling the week rows of the search of R12 and its selected entry (v2-s2-m2).

Each row holds one week's sums (hmrec.r6_search.select.sums_fields) and the two counts of
the R6 share; the values here are made by hand on a ladder of two quotas.
"""

import math

import pytest

from hmrec.paths import get_paths
from hmrec.r12_search.select import R12Values, pooled_values
from hmrec.r12_search.settings import load_r12_search_settings
from hmrec.r12_search.stages import r12_entry


def row(fold: str, statistic: float, queries: int, hits: tuple[int, int]) -> dict[str, str]:
    """A measure row of one week with v(q) summing to statistic x queries."""
    return {
        "fold": fold, "source": "base", "option": "x", "epoch": "1", "queries": str(queries),
        "statistic": repr(statistic), "v_sum": repr(statistic * queries), "alone": "0.5 1.0",
        "added": "0.1 0.2", "new_hits": "1.0 2.0", "new_labels": "4",
        "no_history_sum": "0.0", "no_history_queries": "0", "rows": "10.0", "unique": "4.0",
        "hits_at_max": str(hits[0]), "hits_at_max_in_r6": str(hits[1]),
    }  # fmt: skip


def test_pooling_by_query_and_the_r6_share_by_label() -> None:
    measures = {
        ("D1", "base", "x", 1): row("D1", 0.2, 10, (8, 6)),
        ("D2", "base", "x", 1): row("D2", 0.1, 30, (2, 0)),
    }
    values = pooled_values(measures, list(measures), 2, "x@1")
    assert isinstance(values, R12Values)
    # Pooled by query: (0.2 x 10 + 0.1 x 30) / 40 = 0.125; the weeks keep their own values.
    assert values.values.pooled == pytest.approx(0.125)
    assert values.values.weekly == (0.2, 0.1)
    # Pooled by label: (6 + 0) / (8 + 2).
    assert (values.hits, values.hits_in_r6, values.r6_share) == (10, 6, 0.6)
    assert pooled_values(measures, [*measures, ("D3", "base", "x", 1)], 2, "x@1") is None
    empty = R12Values(values.values, 0, 0)
    assert math.isnan(empty.r6_share)


def test_the_entry_of_recall_selected_names_the_chain_and_its_files() -> None:
    settings = load_r12_search_settings(get_paths().r12_search_config_file)
    entry = r12_entry(settings, [{"chosen": "gru4rec_mm_h50@3"}], [{"chosen": "lr3e-4_e1"}])
    assert entry["base"] == "gru4rec_mm_h50@3" and entry["update"] == "lr3e-4_e1"
    assert entry["config"] == {
        "architecture": "gru4rec_mm", "history_length": 50, "base_epoch": 3, "base_seed": 42,
        "update_learning_rate": 0.0003, "update_epochs": 1, "update_replay": 0.5,
        "update_seed": 42, "max_cutoff": 400,
    }  # fmt: skip
    assert "r12_sequential.parquet" in entry["files"] and "v2-s2-m3" in entry["status"]
    with pytest.raises(ValueError, match="not a training"):
        r12_entry(settings, [{"chosen": "sasrec_id_h20_seed43x@5"}], [{"chosen": "lr1e-4_e2"}])
