"""R12's repeats on the torch side: the update, its refusal, the tensors, V4's steps (part C3)."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from r12_repeats_example import SETTINGS, repeat_run
from tick_v2_example import commit

from hmrec.csv_records import append_rows, read_rows
from hmrec.frozen_candidates.chains import CHAIN_COLUMNS, FINE_TUNE_KEYS
from hmrec.kept_weeks import repeats_chain, repeats_torch
from hmrec.kept_weeks.repeats_context import RepeatRun
from hmrec.kept_weeks.repeats_job import TENSOR_COLUMNS, UPDATE_COLUMNS, update_row

REFUSAL = ("index_add_cuda_ does not have a deterministic implementation, but you set "
           "'torch.use_deterministic_algorithms(True)'.")  # fmt: skip
SAME = {"parent_sha256": "p", "n_new": "4", "n_replay": "4", "steps": "2"}


def chain_row(run: RepeatRun, state_root: Path, **fields: str) -> None:
    """The row part C's chain code writes for the update on V3."""
    row = {**dict.fromkeys(CHAIN_COLUMNS, ""), "chain": "r12", "trained_week": "V3",
           **SAME, "seconds": "20.5", "model_sha256": "m", **fields}  # fmt: skip
    append_rows(state_root / "results" / "chain_r12.csv", CHAIN_COLUMNS, [row])


def checkpoint(run: RepeatRun, variant: str, value: float) -> None:
    """A variant's committed checkpoint of two tensors, with its fit's record."""
    folder = repeats_chain.checkpoint_folder(run, variant)
    folder.parent.mkdir(parents=True, exist_ok=True)
    file = folder.parent / "V3.pt"
    state = {"a": torch.tensor([1.0, value]), "b": torch.tensor([3])}
    torch.save({"state_dict": state, "metadata": {}}, file)
    content = file.read_bytes()
    file.unlink()
    fit = dict(zip(FINE_TUNE_KEYS, (1, 2, 18.25, 6.5, "none"), strict=True))
    commit(folder, {"V3.pt": content}, {"predicts": "V4", "fine_tune": fit})


def test_an_update_records_its_two_clocks_and_its_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = repeat_run(tmp_path)
    chain_row(run, run.views["today1"].state("ranking").state_root)

    def make(made: RepeatRun, variant: str) -> None:
        checkpoint(made, variant, 2.0)
        chain_row(made, made.views[variant].paths.state_root)

    monkeypatch.setattr(repeats_chain, "make_update", make)
    repeats_chain.run_update(run, "today1")
    row = update_row(run, "today1")
    assert tuple(row) == UPDATE_COLUMNS
    assert (row["outcome"], row["seconds"], row["fit_seconds"]) == ("trained", "20.5", "18.25")
    assert (row["mean_train_loss"], row["runtime"], row["update"]) == ("6.5", "none", "as_today")


def test_an_update_on_other_rows_is_not_the_kept_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = repeat_run(tmp_path)
    chain_row(run, run.views["today1"].state("ranking").state_root)
    chain_row(run, run.views["today1"].paths.state_root, n_new="5")
    checkpoint(run, "today1", 2.0)
    monkeypatch.setattr(repeats_chain, "make_update", lambda *_: pytest.fail("it is committed"))
    with pytest.raises(ValueError, match="n_new is 5, the kept update's 4"):
        repeats_chain.run_update(run, "today1")


def test_a_refusal_of_torch_is_the_result_of_a_deterministic_update_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = repeat_run(tmp_path)

    def refuse(*_: object) -> None:
        raise RuntimeError(REFUSAL)

    monkeypatch.setattr(repeats_chain, "make_update", refuse)
    repeats_chain.run_update(run, "det1")
    row = update_row(run, "det1")
    assert (row["outcome"], row["message"]) == ("refused", REFUSAL)
    # The same error of an update made as today, or another error, is an error of the job.
    with pytest.raises(RuntimeError, match="deterministic implementation"):
        repeats_chain.run_update(run, "today1")

    def fail(*_: object) -> None:
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(repeats_chain, "make_update", fail)
    with pytest.raises(RuntimeError, match="out of memory"):
        repeats_chain.run_update(run, "det2")


def test_every_pair_of_checkpoints_is_compared_tensor_by_tensor(tmp_path: Path) -> None:
    run = repeat_run(tmp_path)
    made = {"kept": 2.0, "today1": 2.5, "today2": 2.25, "today3": 2.0, "det1": 2.75, "det2": 2.75}
    for name, value in made.items():
        checkpoint(run, name, value)
        if name != "kept":
            row = {**dict.fromkeys(UPDATE_COLUMNS, ""), "variant": name, "outcome": "trained"}
            append_rows(run.table_file(f"update_{name}"), UPDATE_COLUMNS, [row])
    repeats_chain.run_tensors(run, "updates")
    rows = read_rows(run.table_file("tensors"), TENSOR_COLUMNS)
    found = {(row["first"], row["second"]): (row["equal"], row["largest_difference"])
             for row in rows}  # fmt: skip
    assert len(found) == 15  # every pair of the six checkpoints
    assert found["det1", "det2"] == ("2", "0.0")
    assert found["today1", "today2"] == ("1", "0.25")
    assert found["kept", "today3"] == ("2", "0.0")


def test_the_steps_use_the_records_models_and_the_variants_view(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = repeat_run(tmp_path)
    view = run.views["det1"]
    calls: list[tuple[object, ...]] = []

    def note(name: str) -> object:
        return lambda *arguments: calls.append((name, *arguments))

    monkeypatch.setattr(repeats_torch, "run_week_step", note("week"))
    monkeypatch.setattr(repeats_torch, "saved_model_scores", note("scores"))
    monkeypatch.setattr(repeats_torch, "write_week", note("top12"))
    monkeypatch.setattr(repeats_torch, "run_wide", note("wide"))
    monkeypatch.setattr(repeats_torch, "week_view", lambda *_: ("ranking", None))
    monkeypatch.setattr(repeats_torch, "verified_folder", lambda folder: folder)
    monkeypatch.setattr(repeats_torch, "torch", SimpleNamespace(set_num_threads=lambda _: None))
    for step in ("r12_vectors", "table", "wide", "dcn_scores", "top12"):
        repeats_torch.run_torch_step(run, "det1", step)
    model = run.record_folder(SETTINGS.record.dcnv2_model)
    assert calls == [("week", view, "V4", "r12_vectors"), ("week", view, "V4", "table"),
                     ("wide", "ranking", "V4"), ("scores", view, model, "V4"),
                     ("top12", view, "V4")]  # fmt: skip
    with pytest.raises(ValueError, match="not a torch step"):
        repeats_torch.run_torch_step(run, "det1", "panel")
