"""hmrec.preranking.cold_search and cold_check: C0 equals m0's code (v2-s3-m1; torch side).

On the small state (preranking_search_fake) and the CPU, with small batches (64 rows) and small
moment blocks (50 rows, so blocks cross the files):

- the streamed moments equal m0's finite_moments, and the prepared inputs equal m0's transform;
- training with the prepared inputs and batches gives m0's mean loss per epoch and m0's weights,
  bit for bit, and the one-pass scoring gives m0's scores;
- the loss with gathers made ahead equals m0's loss;
- a run, its final scoring, and the time-only inputs check on the small state.
"""

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from preranking_search_fake import NAMES, WEEKS, fake_search_run

from hmrec.preranking import cold_check, cold_search, cold_timing
from hmrec.preranking.cold_check import default_config, inputs_check
from hmrec.preranking.cold_mlp import LinearModel, bucket_gathers, ranking_loss, ranking_loss_from
from hmrec.preranking.cold_search import (
    SnapshotScorer,
    eval_models,
    final_target,
    fit_layout,
    neural_settings,
    neural_target,
    prepare,
    train_epochs,
    week_batches,
)
from hmrec.preranking.cold_timing import Clock, fit_inputs, transform
from hmrec.preranking.search_context import SearchRun
from hmrec.preranking.search_job import (
    LocalCopies,
    TargetClock,
    committed_target,
    finish_run,
    local_copies,
    read_table_part,
    run_targets,
    table_parts,
    training_index,
)
from hmrec.preranking.search_plan import COLD_MLP, FinalConfig, NeuralConfig, RunSpec
from hmrec.preranking.search_records import load_finished
from hmrec.preranking.settings import ColdMlpSettings
from hmrec.preranking.training_rows import read_training_rows

CPU = torch.device("cpu")
CONFIG = NeuralConfig(COLD_MLP, 0.002, (16, 8), 0.3, 2, 42, 160, ("base",), 1500)


def small(run: SearchRun, config: NeuralConfig) -> ColdMlpSettings:
    """m0's settings with small batches and blocks (several per file)."""
    return replace(neural_settings(run, config), batch_rows=64, read_block_rows=50,
                   score_batch_rows=100)  # fmt: skip


def test_the_new_loop_gives_m0s_losses_weights_and_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, _ = fake_search_run(tmp_path)
    settings = small(run, CONFIG)
    rows = read_training_rows(run.prerank, WEEKS, NAMES, CONFIG.negatives)
    old_inputs = fit_inputs(run.prerank, rows, settings)
    m0_losses: list[float] = []
    original = cold_timing.train_epoch

    def recorded(*args: Any, **kwargs: Any) -> float:
        loss = original(*args, **kwargs)
        m0_losses.append(loss)
        return loss

    monkeypatch.setattr(cold_timing, "train_epoch", recorded)
    old_model = cold_timing.train_model(rows, old_inputs, (CPU, settings), settings.epochs, Clock())

    with local_copies() as copies:
        index = training_index(run, "F1", (CONFIG.negatives, CONFIG.depth), copies)
        inputs = fit_layout(run, index, NAMES, settings)
        prepared = prepare(index, NAMES, inputs, settings.read_block_rows)
    assert np.array_equal(inputs.means, old_inputs.means)
    assert np.array_equal(inputs.scales, old_inputs.scales)
    numeric, codes = transform(rows.values, old_inputs)
    width = inputs.value_columns.size
    assert np.array_equal(prepared.standard, numeric[:, :width])
    assert np.array_equal(prepared.flags.astype(np.float32), numeric[:, width:])
    assert np.array_equal(prepared.codes.astype(np.int64), codes)
    trained = train_epochs(COLD_MLP, (prepared, week_batches(index, 64), inputs), settings, CPU)
    assert trained.losses == m0_losses
    old_state = old_model.state_dict()
    for key, value in trained.snapshots[-1].items():
        assert torch.equal(value, old_state[key]), key

    ((_, model),) = eval_models(COLD_MLP, inputs, settings, {2: trained.snapshots[-1]}, CPU)
    scorer = SnapshotScorer([(2, model)], (inputs, CPU, 100), ([1500], [300]), keep=False)
    old_model.eval()
    copies = LocalCopies()
    for path in table_parts(run, "F1", copies):
        _, values = read_table_part(path, NAMES)
        mine = scorer.logits(values, TargetClock())[0]
        with torch.inference_mode():
            blocks = [old_model(*(torch.from_numpy(a) for a in transform(values[s : s + 100],
                                                                          old_inputs)))
                      for s in range(0, values.shape[0], 100)]  # fmt: skip
        assert np.array_equal(mine, torch.cat(blocks).numpy())


def test_the_loss_with_gathers_made_ahead_is_m0s() -> None:
    rng = np.random.default_rng(3)
    sizes = np.array([3, 1, 7, 2, 9, 4], np.int64)
    logits = torch.from_numpy(rng.normal(size=int(sizes.sum())).astype(np.float32))
    labels = torch.zeros_like(logits)
    labels[torch.from_numpy(np.cumsum(sizes) - sizes)] = 1.0
    gathers = [torch.from_numpy(g) for g in bucket_gathers(sizes)]
    for weight in (0.0, 0.3, 1.0):
        expected = ranking_loss(logits, labels, sizes, weight)
        assert torch.equal(ranking_loss_from(logits, labels, (sizes.size, gathers), weight),
                           expected)  # fmt: skip


def test_the_linear_model_is_linear() -> None:
    model = LinearModel(4, (3, 5))
    numeric = torch.randn(6, 4)
    codes = torch.zeros(6, 2, dtype=torch.int64)  # row 0: no bias (padding)
    expected = model.linear(numeric).squeeze(-1)
    assert torch.allclose(model(numeric, codes), expected)
    assert torch.allclose(
        model(2 * numeric, codes) - model.linear.bias, 2 * (expected - model.linear.bias)
    )


def test_a_run_and_its_final_scoring_on_the_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, labels = fake_search_run(tmp_path)
    monkeypatch.setattr(cold_search, "answers_labels", lambda *_: labels)
    monkeypatch.setattr(cold_search, "neural_settings", lambda run_, config: small(run_, config))
    spec = RunSpec("C1-test", "C1", CONFIG)
    finish_run(run, spec, run_targets(run, spec, lambda t, c: neural_target(run, spec, t, c)))
    results = run.paths.state_root / "results"
    values, done = load_finished(results, ["F1"])
    assert [point for point, _ in values["C1-test"].curve(1500, 300)] == [1, 2]
    final = RunSpec("final-cold_mlp", "final", FinalConfig(COLD_MLP, "C1-test", 2))
    records = run_targets(run, final, lambda t, c: final_target(run, final, spec, (t, c)))
    finish_run(run, final, records)
    values, _ = load_finished(results, ["F1"])
    assert (
        values["final-cold_mlp"].at(2, 1500, 300).pooled
        == values["C1-test"].at(2, 1500, 300).pooled
    )


def test_the_inputs_check_holds_on_the_small_state(tmp_path: Path) -> None:
    run, _ = fake_search_run(tmp_path)
    *_, seconds = inputs_check(run, replace(default_config(run), negatives=40), [])
    assert seconds >= 0
    text = (run.paths.state_root / "results" / "inputs_check_cold_mlp.csv").read_text()
    assert ",True," in text.splitlines()[1]


def test_the_time_only_run_on_the_small_state_on_the_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, _ = fake_search_run(tmp_path)
    monkeypatch.setattr(cold_check, "check_device", lambda *_: None)  # the T4's check
    monkeypatch.setattr(cold_check, "neural_settings", lambda run_, config: small(run_, config))
    timing = cold_check.run_cold_check(run)
    phases = [(row["phase"], row["model"]) for row in timing["phases"]]
    assert phases == [("prepare", "cold_mlp"), ("train", "cold_mlp"), ("score_read", "cold_mlp"),
                      ("score_transform", "cold_mlp"),
                      ("score_forward_all_epochs", "cold_mlp"), ("train", "linear")]  # fmt: skip
    assert len(timing["losses"]) == run.settings.cold_mlp.defaults.epochs
    with pytest.raises(ValueError, match="has run already"):
        cold_check.run_cold_check(run)


def test_c1_as_one_job_per_week_gives_each_seed_its_own_runs_numbers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, labels = fake_search_run(tmp_path)
    monkeypatch.setattr(cold_search, "answers_labels", lambda *_: labels)
    monkeypatch.setattr(cold_search, "neural_settings", lambda run_, config: small(run_, config))
    monkeypatch.setattr(cold_search, "check_device", lambda *_: None)  # the T4's check
    specs = [RunSpec(f"C1-seed{seed}", "C1", replace(CONFIG, seed=seed)) for seed in (42, 43)]
    cold_search.run_neural_group(run, specs, ("C1-F1", "F1"))
    results = run.paths.state_root / "results"
    values, done = load_finished(results, ["F1"])
    assert done == {"C1-seed42", "C1-seed43"}  # F1 is the fake's only target: both finished
    alone = RunSpec("alone-seed43", "C1", replace(CONFIG, seed=43))
    finish_run(run, alone, run_targets(run, alone, lambda t, c: neural_target(run, alone, t, c)))
    values, _ = load_finished(results, ["F1"])
    for epoch in (1, 2):
        assert values["C1-seed43"].at(epoch, 1500, 300).pooled == values["alone-seed43"].at(
            epoch, 1500, 300).pooled  # fmt: skip
    records = [committed_target(run, spec, "F1") for spec in specs]
    assert all(record is not None for record in records)
    assert records[0]["losses"] != records[1]["losses"]  # type: ignore[index]  # not None above
    cold_search.run_neural_group(run, specs, ("C1-F1", "F1"))  # again: nothing to do
