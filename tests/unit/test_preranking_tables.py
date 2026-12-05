"""hmrec.preranking.tables: pooling the week jobs' sums on the laptop (v2-s3-m0).

- Recall@K, the union recall and the retention are pooled by query over the weeks; the
  new-article values by label; the gates compare a slice's retention with 0.8 x the overall
  one at the cut only.
- The RRF check compares the D weeks' pooled RRF Recall@300 with the committed lock's value of
  each depth, within the settings' relative tolerance.
- v1's union recall of the F weeks is read from v1's own record, never computed.
"""

from pathlib import Path

import pytest

from hmrec.frozen_candidates.lock import load_recall_lock
from hmrec.preranking.measure import SUM_COLUMNS
from hmrec.preranking.settings import load_prerank_settings
from hmrec.preranking.tables import (
    baseline_rows,
    lock_rrf_values,
    miss_table,
    rrf_check_rows,
    v1_union_rows,
)

REPO = Path(__file__).resolve().parents[2]
SETTINGS = load_prerank_settings(REPO / "configs" / "v2" / "preranking.yaml")
LOCK_FILE = REPO / "configs" / "v2" / "recall.lock.yaml"


def sums(week: str, order: str, depth: int, k: int, values: dict[str, float]) -> dict[str, str]:
    """A row of baseline_sums with the given values (the others 0, 10 queries, 20 labels)."""
    row = {column: "0" for column in SUM_COLUMNS}
    row.update({"week": week, "order": order, "depth": str(depth), "k": str(k), "queries": "10"})
    row.update({"labels": "20", "new_labels": "4", "nohist_queries": "2"})
    row.update({name: repr(value) for name, value in values.items()})
    return row


def test_pooled_values_retention_and_gates() -> None:
    values = {"recall_sum": 3.0, "union_recall_sum": 6.0, "new_hits": 1, "new_union_hits": 2,
              "nohist_recall_sum": 0.2, "nohist_union_sum": 1.0}  # fmt: skip
    rows = [sums("F1", "rrf", 1500, 300, values), sums("F2", "rrf", 1500, 300, values)]
    out = baseline_rows(rows, SETTINGS)
    pooled = next(r for r in out if r["week"] == "pooled")
    assert float(pooled["recall"]) == pytest.approx(0.3) and float(pooled["retention"]) == 0.5
    assert float(pooled["new_retention"]) == 0.5 and pooled["new_gate"] == "pass"
    assert (
        float(pooled["nohist_retention"]) == pytest.approx(0.2) and pooled["nohist_gate"] == "fail"
    )
    other_k = baseline_rows([sums("F1", "r6", 800, 100, values)], SETTINGS)
    assert other_k[0]["new_gate"] == ""


def test_the_rrf_check_against_the_committed_lock() -> None:
    lock = load_recall_lock(LOCK_FILE)
    expected = lock_rrf_values(LOCK_FILE)
    assert expected == {800: 0.27458100830667753, 1000: 0.26959046590223945,
                        1200: 0.262836317423871, 1500: 0.25246322507703073}  # fmt: skip
    queries = 10.0
    rows = [sums(week, "rrf", budget, 300, {"recall_sum": value * queries})
            for week in SETTINGS.d_weeks for budget, value in expected.items()]  # fmt: skip
    check = rrf_check_rows(rows, lock, LOCK_FILE, SETTINGS)
    assert [row["status"] for row in check] == ["ok"] * 4
    rows[0]["recall_sum"] = repr(float(rows[0]["recall_sum"]) * 1.001)
    assert rrf_check_rows(rows, lock, LOCK_FILE, SETTINGS)[0]["status"] == "differs"


def test_v1s_union_recall_is_read_from_its_record() -> None:
    rows = v1_union_rows(REPO, ["F1", "F2", "F3", "F4"])
    assert [row["week"] for row in rows] == ["F1", "F2", "F3", "F4"]
    assert rows[0]["union_recall"] == "0.25608700891043973" and rows[0]["queries"] == "85648"
    assert rows[0]["source"].startswith("results/m6_candidates.csv")


def test_misses_pooled_shares_and_rates() -> None:
    counts = [("D1", "new_article", 10, 4), ("D1", "established_article", 30, 6),
              ("D2", "new_article", 10, 10)]  # fmt: skip
    rows = [
        {"week": week, "dimension": "article_slice", "category": category,
         "n_labels": str(labels), "n_missed": str(missed)}
        for week, category, labels, missed in counts
    ]  # fmt: skip
    out = {(r["category"], r["week"]): r for r in miss_table(rows, ["D1", "D2"])}
    assert float(out[("new_article", "D1")]["share_of_misses"]) == 0.4
    assert float(out[("new_article", "pooled")]["miss_rate"]) == 0.7
    assert out[("new_article", "pooled")]["n_missed"] == "14"
