"""hmrec.preranking.cold_mlp and cold_timing: the COLD-MLP arm (v2-s3-m0; torch side).

- The model's widths are the reference's: values and flags, three 8-dimensional embeddings,
  the gate at a quarter of the width, residual layers of 128 and 64, one logit per row.
- The loss is (1 - w) BCE + w softmax cross-entropy per query, computed by hand here.
- The inputs: z-scores clipped to [-10, 10], missing values 0 with a flag, unknown codes row 0.
- The batches hold whole queries.
- A CPU run on synthetic rows records its times and computes no recall.
"""

import math
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
import torch
from torch import nn

from hmrec.features.categories import CategoryCodes
from hmrec.preranking import cold_timing
from hmrec.preranking.cold_mlp import ColdMlp, ranking_loss
from hmrec.preranking.cold_timing import (
    Inputs,
    finite_moments,
    query_batches,
    run_cold_timing,
    transform,
)
from hmrec.preranking.columns import load_table_columns
from hmrec.preranking.context import PrerankRun
from hmrec.preranking.settings import load_prerank_settings
from hmrec.preranking.training_rows import TrainingRows

REPO = Path(__file__).resolve().parents[2]
SETTINGS = load_prerank_settings(REPO / "configs" / "v2" / "preranking.yaml")
COLUMNS = load_table_columns(REPO / "configs" / "v2" / "preranking_columns.yaml")
BASE = SimpleNamespace(num_threads=1, memory=SimpleNamespace(limit_gb=12.0))
COLD = SETTINGS.timing.cold_mlp


def test_the_model_widths_and_output() -> None:
    model = ColdMlp(2 * 27, (5, 6, 7), COLD)
    width = 54 + 3 * 8
    assert model.gate[0].in_features == width and model.gate[0].out_features == width // 4
    linear = [
        module.out_features for module in model.hidden.modules() if isinstance(module, nn.Linear)
    ]
    assert linear == [128, 128, 64, 64]  # each layer's Linear and its projected input
    logits = model(torch.zeros(4, 54), torch.zeros(4, 3, dtype=torch.int64))
    assert logits.shape == (4,) and logits.dtype == torch.float32


def test_the_loss_by_hand() -> None:
    logits = torch.tensor([0.0, 1.0, 2.0, -1.0])
    labels = torch.tensor([1.0, 0.0, 1.0, 1.0])
    sizes = np.array([3, 1])
    bce = (
        sum(
            math.log1p(math.exp(-x)) if y == 1 else math.log1p(math.exp(x))
            for x, y in zip(logits.tolist(), labels.tolist(), strict=True)
        )
        / 4
    )
    first = math.log(math.exp(0) + math.exp(1) + math.exp(2)) - (0 + 2) / 2
    second = math.log(math.exp(-1)) - (-1)
    expected = 0.7 * bce + 0.3 * (first + second) / 2
    assert ranking_loss(logits, labels, sizes, 0.3).item() == pytest.approx(expected, rel=1e-6)


def test_the_inputs_clip_flag_and_map_unknown_codes() -> None:
    inputs = Inputs(np.array([0, 1]), np.array([2]), np.array([0.0, 1.0]), np.array([1.0, 0.5]),
                    (3,), 10.0)  # fmt: skip
    block = np.array([[100.0, 2.0, 2.0], [np.nan, 1.0, 7.0]], dtype=np.float32)
    numeric, codes = transform(block, inputs)
    assert numeric.tolist() == [[10.0, 2.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]
    assert codes.tolist() == [[2], [0]]


def test_finite_moments_skip_missing_values() -> None:
    values = np.array([[1.0, np.nan, 5.0], [3.0, np.nan, 5.0]], dtype=np.float32)
    means, scales = finite_moments(values, 1)
    assert means.tolist() == [2.0, 0.0, 5.0] and scales.tolist() == [1.0, 1.0, 1.0]


def test_the_batches_hold_whole_queries() -> None:
    query_ids = np.array([1, 1, 1, 2, 2, 3, 4, 4, 4, 4, 4], dtype=np.int32)
    batches = query_batches(query_ids, 0, query_ids.size, 5)
    assert [(a, b, s.tolist()) for a, b, s in batches] == [
        (0, 5, [3, 2]),
        (5, 6, [1]),
        (6, 11, [5]),
    ]


def fake_run(tmp_path: Path) -> PrerankRun:
    """The parts of a run the timing reads (the I/O is replaced in the test)."""
    runtime = SimpleNamespace(device="cpu", columns=dict, device_columns=dict)
    paths = SimpleNamespace(inputs_file=lambda key: tmp_path / key)
    run = SimpleNamespace(settings=SETTINGS, columns=COLUMNS, runtime=runtime, paths=paths,
                          base=BASE, run_id="test",
                          stamp=SimpleNamespace(git_commit="c" * 40))  # fmt: skip
    return cast(PrerankRun, run)


def test_a_cpu_run_records_its_times(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    names = COLUMNS.of_groups(["base"])
    generator = np.random.default_rng(0)
    values = generator.normal(size=(60, len(names))).astype(np.float32)
    for name in ("product_type_no", "section_no", "colour_group_code"):
        values[:, names.index(name)] = 1.0
    query_ids = np.repeat(np.arange(12), 5).astype(np.int32)
    labels = np.tile(np.array([1, 0, 0, 0, 0], np.int8), 12)
    rows = TrainingRows(names, {"D1": (0, 30), "D2": (30, 60)}, query_ids, labels, values)
    recorded: list[dict[str, str]] = []
    codes = CategoryCodes(
        {name: (1, 2) for name in ("product_type_no", "section_no", "colour_group_code")}
    )
    monkeypatch.setattr(cold_timing, "read_training_rows", lambda *args: rows)
    monkeypatch.setattr(cold_timing, "read_category_codes", lambda path: codes)
    monkeypatch.setattr(cold_timing, "record_timing", lambda run, arm, row: recorded.append(row))
    steps: list[dict[str, str]] = []
    monkeypatch.setattr(cold_timing, "record_memory", lambda run, arm, rows: steps.extend(rows))
    row = run_cold_timing(fake_run(tmp_path), "cold_mlp_cpu")
    assert [step["step"] for step in steps] == ["read_samples", "inputs", "train"]
    assert steps[0]["rows"] == "60" and float(steps[0]["array_gb"]) > 0
    assert recorded == [row] and row["epochs"] == "1" and row["train_rows"] == "60"
    assert row["train_queries"] == "12" and row["score_rows"] == "0"
    with pytest.raises(ValueError, match="runs on cuda"):
        run_cold_timing(fake_run(tmp_path), "cold_mlp_gpu")


def test_the_loss_refuses_groups_that_do_not_fit() -> None:
    with pytest.raises(ValueError, match="invalid"):
        ranking_loss(torch.zeros(3), torch.ones(3), np.array([2]), 0.3)
