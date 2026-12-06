"""hmrec.preranking.lgb_timing: the LightGBM arm's unit times (v2-s3-m0; LightGBM side).

A run on synthetic rows: the plan's default parameters reach LightGBM, the model is trained
and the target's table scored part by part, and one timing row is recorded; no recall is
computed. This process never imports torch (tests/conftest.py checks it).
"""

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

from hmrec.preranking import lgb_timing
from hmrec.preranking.columns import load_table_columns
from hmrec.preranking.context import PrerankRun
from hmrec.preranking.lgb_timing import lgb_params, run_lgb_timing
from hmrec.preranking.settings import load_prerank_settings
from hmrec.preranking.training_rows import TrainingRows

REPO = Path(__file__).resolve().parents[2]
SETTINGS = load_prerank_settings(REPO / "configs" / "v2" / "preranking.yaml")
COLUMNS = load_table_columns(REPO / "configs" / "v2" / "preranking_columns.yaml")
BASE = SimpleNamespace(num_threads=1, memory=SimpleNamespace(limit_gb=12.0))


def fake_run() -> PrerankRun:
    """The parts of a run the timing reads (the I/O is replaced in the test)."""
    runtime = SimpleNamespace(device="cpu", columns=dict, device_columns=dict)
    run = SimpleNamespace(settings=SETTINGS, columns=COLUMNS, runtime=runtime,
                          base=BASE, run_id="test",
                          stamp=SimpleNamespace(git_commit="c" * 40))  # fmt: skip
    return cast(PrerankRun, run)


def test_the_plans_default_parameters() -> None:
    params = lgb_params(fake_run())
    assert params == {"objective": "binary", "num_leaves": 63, "learning_rate": 0.1,
                      "seed": 42, "num_threads": 1, "verbose": -1}  # fmt: skip


def test_a_run_trains_scores_and_records(monkeypatch: pytest.MonkeyPatch) -> None:
    names = COLUMNS.of_groups(["base"])
    generator = np.random.default_rng(0)
    values = generator.normal(size=(400, len(names))).astype(np.float32)
    for name in SETTINGS.timing.lightgbm.categorical:
        values[:, names.index(name)] = generator.integers(0, 4, size=400)
    labels = (values[:, 0] > 0.5).astype(np.int8)
    rows = TrainingRows(names, {"D1": (0, 400)}, np.repeat(np.arange(80), 5).astype(np.int32),
                        labels, values)  # fmt: skip
    recorded: list[dict[str, str]] = []
    monkeypatch.setattr(lgb_timing, "read_training_rows", lambda *args: rows)
    monkeypatch.setattr(lgb_timing, "table_parts", lambda *args: iter([values[:150], values[150:]]))
    monkeypatch.setattr(lgb_timing, "record_timing", lambda run, arm, row: recorded.append(row))
    steps: list[dict[str, str]] = []
    monkeypatch.setattr(lgb_timing, "record_memory", lambda run, arm, rows: steps.extend(rows))
    row = run_lgb_timing(fake_run())
    assert recorded == [row]
    assert [step["step"] for step in steps] == ["read_samples", "dataset", "train", "score"]
    assert steps[0]["rows"] == "400" and float(steps[0]["array_gb"]) > 0
    assert all(float(step["sampled_peak_rss_gb"]) > 0 for step in steps)
    assert (row["train_rows"], row["train_queries"], row["score_rows"]) == ("400", "80", "400")
    assert row["library"].startswith("lightgbm ") and float(row["train_seconds"]) > 0
    assert "torch" not in sys.modules
