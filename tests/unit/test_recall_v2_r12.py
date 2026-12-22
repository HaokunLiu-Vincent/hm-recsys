"""R12 on six articles and three customers (hmrec.recall_v2.sequential; v2-s2-m2).

The first five tests are ported from the reference repository (hm_recsys_v2, commit 1de8da3,
tests/unit/test_r12_sequential.py) with its data and expected values; its MPS parity test
became a CUDA one (skipped without a CUDA device). The candidates are made with the torch
path on the CPU (hmrec.gpu_compute.scoring), as the search makes them.

The purchase lines are (customer_idx, article_idx, t_dat_day); the anchor is day 10 and
the target window of the base examples is 5 days: days 5..9.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
import yaml

from conftest import (
    FIXTURE_DAY_ZERO,
    TINY_N_ARTICLES,
    make_queries,
    make_recall_inputs,
    make_tiny_articles,
    make_tiny_embeddings,
)
from hmrec.config import MemoryConfig
from hmrec.data.day_index import day_index_to_date
from hmrec.data.folds import Fold
from hmrec.gpu_compute.scoring import candidates_from_vectors_torch
from hmrec.locks import file_sha256
from hmrec.paths import get_paths
from hmrec.recall.base import RecallInputs, validate_candidates
from hmrec.recall.twotower.data import (
    DeviceItemFeatures,
    build_item_feature_arrays,
    items_to_device,
)
from hmrec.recall.twotower.model import ItemTower
from hmrec.recall_v2.sequential.chain import fit_update, update_rows, update_runtime
from hmrec.recall_v2.sequential.data import build_sequence_samples, chronological_histories
from hmrec.recall_v2.sequential.infer import (
    R12_SPEC,
    load_sequence_vectors,
    save_sequence_vectors,
    week_vectors,
)
from hmrec.recall_v2.sequential.model import IdItemTower, SequentialModel, model_identity
from hmrec.recall_v2.sequential.settings import (
    ARCHITECTURES,
    R12Config,
    parse_r12_config,
    with_base,
    with_update,
)
from hmrec.recall_v2.sequential.train import (
    fit_sequences,
    load_sequence_checkpoint,
    save_sequence_checkpoint,
)
from hmrec.vectors import UserItemVectors, dot_pairs

PAD = TINY_N_ARTICLES
REFERENCE = parse_r12_config(
    yaml.safe_load(get_paths().r12_search_config_file.read_text(encoding="utf-8"))["reference"],
    "reference",
)
LINES = [(0, 4, 1), (1, 0, 2), (0, 1, 5), (0, 2, 5), (0, 2, 5), (1, 3, 6), (0, 3, 9), (1, 1, 9)]
POISON = [(0, 5, 10), (1, 2, 12), (2, 0, 10)]
QUERIES = make_queries([(11, 0), (12, 1), (13, 2)])
MEMORY = MemoryConfig(limit_gb=16.0, sample_interval_seconds=0.02)
CPU = torch.device("cpu")


def tiny_config(architecture: str) -> R12Config:
    """The reference's settings with tiny widths, history 3 and batches of 6."""
    model = replace(
        REFERENCE.model,
        output_dim=16,
        num_heads=2,
        ffn_dim=24,
        article_embedding_dim=4,
        product_code_embedding_dim=3,
        category_embedding_dim=2,
        image_projection_dim=4,
        text_projection_dim=4,
    )
    return replace(
        REFERENCE,
        architecture=architecture,
        history_length=3,
        model=model,
        training=replace(REFERENCE.training, batch_size=6),
    )


def setup(architecture: str, device: str = "cpu") -> tuple[SequentialModel, DeviceItemFeatures]:
    """A new tiny model (eval mode) and the six articles' table on the device."""
    items = build_item_feature_arrays(make_tiny_embeddings(), make_tiny_articles(), 4, 3)
    model = SequentialModel(tiny_config(architecture), PAD, 4, 3, items.codes).to(device).eval()
    return model, items_to_device(items, torch.device(device))


def inputs_of(lines: list[tuple[int, int, int]]) -> RecallInputs:
    """The inputs at anchor day 10 with A(a) = {0, 1, 3, 4}."""
    return make_recall_inputs(lines, anchor_day=10, active_pool=[0, 1, 3, 4])


def samples_of(inputs: RecallInputs):  # noqa: ANN201  (SequenceSamples)
    """The examples of days 5..9 with histories of at most 3."""
    return build_sequence_samples(inputs.transactions, inputs.anchor, inputs.day_zero, 5, 3, PAD)


def candidates(
    queries: pl.DataFrame, inputs: RecallInputs, vectors: UserItemVectors
) -> pl.DataFrame:
    """The top 3 of A(a) per query, by the torch path on the CPU."""
    return candidates_from_vectors_torch(
        queries, vectors, inputs.active_pool, 3, 2, 4, R12_SPEC, CPU
    )


def test_causal_targets_same_day_dedup_prior_context_log_q_and_inference_order() -> None:
    inputs = inputs_of(LINES)
    samples = samples_of(inputs)
    assert list(zip(samples.t_dat_day, samples.customer_idx, samples.article_idx, strict=True)) == [
        (5, 0, 1),
        (5, 0, 2),
        (6, 1, 3),
        (9, 0, 3),
        (9, 1, 1),
    ]
    sequences, mask = samples.histories(np.arange(5))
    # On day 5 both targets see only day 1, which is before the target window. On day 9
    # the two articles of day 5 come in descending article_idx.
    assert sequences.tolist() == [
        [4, PAD, PAD],
        [4, PAD, PAD],
        [0, PAD, PAD],
        [4, 2, 1],
        [0, 3, PAD],
    ]
    assert sequences.dtype == np.int32 and mask.dtype == np.bool_
    assert np.array_equal(mask, sequences != PAD)
    assert samples.group_id[0] == samples.group_id[1]
    # Targets 1, 2, 3, 3, 1: Q = 2/5, 1/5, 2/5 for articles 1, 2, 3.
    assert samples.log_q.tolist() == pytest.approx([0, np.log(0.4), np.log(0.2), np.log(0.4), 0, 0])
    history, valid = chronological_histories(
        inputs.transactions, np.arange(3, dtype=np.int32), inputs.anchor, inputs.day_zero, 3, PAD
    )
    assert history.tolist() == [[2, 1, 3], [0, 3, 1], [PAD, PAD, PAD]]
    assert np.array_equal(valid, history != PAD)
    for rows in ([], [(0, 1, 9), (0, 2, 9)]):
        empty = samples_of(inputs_of(rows))
        assert empty.n_samples == 0 and empty.histories(np.empty(0, np.int32))[0].shape == (0, 3)


def test_tied_active_items_and_empty_queries() -> None:
    model, features = setup("sasrec_id")
    inputs = inputs_of(LINES)
    vectors = week_vectors(model, features, QUERIES, inputs, 2)
    # Every article gets the same vector: the ties are broken by article_idx, and the
    # article outside A(a) (2, 5) is never a candidate.
    tied = replace(vectors, item_vectors=np.tile(vectors.user_vectors[0], (PAD, 1)))
    table = candidates(QUERIES, inputs, tied)
    assert table["article_idx"].to_list() == [0, 1, 3, 0, 1, 3]
    assert table["rank"].to_list() == [1, 2, 3, 1, 2, 3]
    for queries in (make_queries([(13, 2)]), make_queries([])):
        result = candidates(queries, inputs, week_vectors(model, features, queries, inputs, 2))
        assert result.equals(R12_SPEC.schema.to_frame())


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_padding_alignment_order_and_causality(architecture: str) -> None:
    model, _ = setup(architecture)
    values = torch.randn(1, 3, model.output_dim)
    right = torch.tensor([[True, True, False]])
    with torch.no_grad():
        result = model.encode_sequence(values, right)
        left_padded = model.encode_sequence(values.roll(1, dims=1), right.roll(1, dims=1))
        torch.testing.assert_close(result, left_padded, rtol=0, atol=0)
        assert not torch.allclose(result, model.encode_sequence(values[:, [1, 0, 2]], right))
        empty = model.encode_sequence(values, torch.zeros_like(right))
        assert torch.equal(empty, torch.zeros_like(result))
        torch.testing.assert_close(result.norm(dim=1), torch.ones(1))
        # The first position's output of every SASRec layer does not see later inputs.
        if model.layers:
            early: list[torch.Tensor] = []
            handle = model.layers[-1].register_forward_hook(
                lambda _module, _inputs, output: early.append(output[:, 0].clone())
            )
            try:
                model.encode_sequence(values, right)
                changed = values.clone()
                changed[:, 1] += torch.randn_like(changed[:, 1])
                model.encode_sequence(changed, right)
            finally:
                handle.remove()
            torch.testing.assert_close(early[0], early[1], rtol=0, atol=0)


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_cpu_poison_data_training_and_recall_bit_identical(architecture: str) -> None:
    observations = []
    for lines in (LINES, LINES + POISON):
        model, features = setup(architecture)
        inputs = inputs_of(lines)
        samples = samples_of(inputs)
        schedule = (model.config.training, 2, 0.001, 0)
        results = fit_sequences(
            model, features, samples, np.arange(samples.n_samples), schedule, MEMORY
        )
        vectors = week_vectors(model, features, QUERIES, inputs, 2)
        table = candidates(QUERIES, inputs, vectors)
        validate_candidates(table, R12_SPEC, 3)
        assert vectors.user_customer_idx.tolist() == [0, 1]
        assert vectors.item_article_idx.tolist() == list(range(PAD))
        assert set(table["query_id"]) == {11, 12}
        scored = table.join(
            QUERIES.select("query_id", "customer_idx"), on="query_id", maintain_order="left"
        )
        expected = dot_pairs(
            vectors, scored["customer_idx"].to_numpy(), scored["article_idx"].to_numpy(), 2
        )
        np.testing.assert_array_equal(table["score"].to_numpy(), expected)
        losses = [result.mean_loss for result in results]
        observations.append((samples, model.state_dict(), losses, vectors, table))

    clean, dirty = observations
    for name in ("customer_idx", "article_idx", "t_dat_day", "group_id", "log_q"):
        np.testing.assert_array_equal(getattr(clean[0], name), getattr(dirty[0], name))
    for name in ("event_articles", "start", "end"):
        np.testing.assert_array_equal(getattr(clean[0], name), getattr(dirty[0], name))
    for key, weight in clean[1].items():
        assert torch.equal(weight, dirty[1][key]), key
    assert clean[2] == dirty[2] and np.isfinite(clean[2]).all()
    np.testing.assert_array_equal(clean[3].user_vectors, dirty[3].user_vectors)
    np.testing.assert_array_equal(clean[3].item_vectors, dirty[3].item_vectors)
    assert clean[4].equals(dirty[4])


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_item_modalities_mask_bias_and_id_only_path(architecture: str) -> None:
    model, features = setup(architecture)
    items = torch.arange(PAD)
    original = model.item_tower(items, features)
    changed = replace(features, image=features.image.clone(), text=features.text.clone())
    changed.image[2] += 90  # article 2 has no image: its masked projection stays 0
    assert torch.equal(model.item_tower(items, changed), original)
    changed.text[0] += 90
    updated = model.item_tower(items, changed)
    assert torch.equal(updated, original) == (architecture == "sasrec_id")
    torch.testing.assert_close(original.norm(dim=1), torch.ones(PAD))
    # The content architectures use v1's R6 item tower as it is; sasrec_id has no
    # content projection at all.
    if architecture == "sasrec_id":
        assert isinstance(model.item_tower, IdItemTower)
        names = [name for name, _ in model.item_tower.named_parameters()]
        assert not any("projection" in name for name in names)
    else:
        assert isinstance(model.item_tower, ItemTower)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_cuda_scores_and_ranks_match_the_cpu(architecture: str) -> None:
    inputs = inputs_of(LINES)
    cpu_model, cpu_features = setup(architecture)
    cuda_model, cuda_features = setup(architecture, "cuda")
    cuda_model.load_state_dict(cpu_model.state_dict())
    reference = candidates(
        QUERIES, inputs, week_vectors(cpu_model, cpu_features, QUERIES, inputs, 2)
    )
    actual = candidates(
        QUERIES, inputs, week_vectors(cuda_model, cuda_features, QUERIES, inputs, 2)
    )
    assert reference.drop("score").equals(actual.drop("score"))
    np.testing.assert_allclose(reference["score"].to_numpy(), actual["score"].to_numpy(), rtol=1e-3)


# ---------------------------------------------------------------- v2's additions


def week_fold(anchor_day: int) -> Fold:
    """A 7-day week starting at anchor_day (FIXTURE_DAY_ZERO is day 0)."""
    return Fold(
        name="D1",
        phase="D",
        anchor=day_index_to_date(anchor_day, FIXTURE_DAY_ZERO),
        label_end=day_index_to_date(anchor_day + 6, FIXTURE_DAY_ZERO),
    )


WEEK_LINES = [*LINES, (0, 5, 10), (1, 4, 11), (0, 0, 12), (1, 2, 16)]
AFTER_THE_WEEK = [(0, 1, 17), (1, 5, 17), (2, 3, 20)]


def test_update_rows_take_the_whole_week_and_a_seeded_replay() -> None:
    inputs = make_recall_inputs(WEEK_LINES, anchor_day=17)
    samples = build_sequence_samples(
        inputs.transactions, inputs.anchor, inputs.day_zero, 35, 3, PAD
    )
    # Week days 10..16: (0,5,10), (1,4,11), (0,0,12), (1,2,16) all have an earlier purchase.
    first = update_rows(samples, 10, 0.5, 42)
    assert (first.n_new, first.n_replay) == (4, 4)
    assert np.array_equal(first.rows[:4], np.flatnonzero(samples.t_dat_day >= 10))
    assert (samples.t_dat_day[first.rows[4:]] < 10).all()
    assert np.array_equal(first.rows, update_rows(samples, 10, 0.5, 42).rows)
    assert update_rows(samples, 10, 0.0, 42).n_replay == 0
    with pytest.raises(ValueError, match="replay rows"):
        update_rows(samples, 10, 0.75, 42)  # 12 replay rows; the window holds 5


def test_an_update_reads_nothing_after_its_week() -> None:
    weights = []
    rows = []
    for lines in (WEEK_LINES, WEEK_LINES + AFTER_THE_WEEK):
        model, features = setup("gru4rec_mm")
        inputs = make_recall_inputs(lines, anchor_day=17)
        config = with_update(model.config, 0.0003, 1, 43)
        results, week_rows = fit_update(
            model, features, inputs.transactions, config, week_fold(10), FIXTURE_DAY_ZERO, MEMORY
        )
        assert len(results) == 1 and results[0].steps == 2  # 8 rows, batches of 6
        weights.append(model.state_dict())
        rows.append(week_rows.rows)
    np.testing.assert_array_equal(rows[0], rows[1])
    for key, weight in weights[0].items():
        assert torch.equal(weight, weights[1][key]), key


@pytest.mark.parametrize(
    ("asked", "platform", "setting"),
    [(False, "linux", "none"), (True, "linux", "deterministic"), (True, "darwin", "none")],
)
def test_an_update_is_deterministic_only_when_asked_and_on_linux(
    asked: bool, platform: str, setting: str
) -> None:
    # v2-s6-m3, part C2: R6's setting, off unless the caller turns it on; the laptop never has it.
    with update_runtime(asked, platform) as in_force:
        assert in_force == setting
        assert torch.are_deterministic_algorithms_enabled() == (setting == "deterministic")
    assert not torch.are_deterministic_algorithms_enabled()


def test_the_deterministic_setting_changes_no_weight_on_the_cpu() -> None:
    # The setting chooses algorithms, not seeds, rows or hyperparameters. On the CPU both are
    # reproducible, so the two updates are equal bit for bit.
    weights = []
    for asked in (False, True):
        model, features = setup("gru4rec_mm")
        inputs = make_recall_inputs(WEEK_LINES, anchor_day=17)
        config = with_update(model.config, 0.0003, 1, 43)
        with update_runtime(asked, "linux"):
            fit_update(model, features, inputs.transactions, config, week_fold(10),
                       FIXTURE_DAY_ZERO, MEMORY)  # fmt: skip
        weights.append(model.state_dict())
    for key, weight in weights[0].items():
        assert torch.equal(weight, weights[1][key]), key


def test_checkpoints_load_only_with_their_sha256_and_identity(tmp_path: Path) -> None:
    model, _ = setup("sasrec_mm")
    codes = build_item_feature_arrays(make_tiny_embeddings(), make_tiny_articles(), 4, 3).codes
    identity = model_identity(model.config, PAD, codes)
    path = tmp_path / "epoch_1.pt"
    save_sequence_checkpoint(model, path, {"model_identity": identity, "epoch": 1})
    with pytest.raises(FileExistsError):
        save_sequence_checkpoint(model, path, {"model_identity": identity})
    other, _ = setup("sasrec_mm")
    with torch.no_grad():
        for parameter in other.parameters():
            parameter.add_(1.0)
    with pytest.raises(ValueError, match="sha256"):
        load_sequence_checkpoint(other, path, "0" * 64, identity)
    with pytest.raises(ValueError, match="differs"):
        load_sequence_checkpoint(other, path, file_sha256(path), {**identity, "history_length": 50})
    metadata = load_sequence_checkpoint(other, path, file_sha256(path), identity)
    assert metadata["epoch"] == 1 and not other.training
    for key, weight in model.state_dict().items():
        assert torch.equal(weight, other.state_dict()[key]), key


def test_vectors_round_trip_and_refuse_another_week(tmp_path: Path) -> None:
    model, features = setup("sasrec_id")
    vectors = week_vectors(model, features, QUERIES, inputs_of(LINES), 2)
    save_sequence_vectors(vectors, tmp_path / "v", "D1")
    loaded = load_sequence_vectors(tmp_path / "v", "D1")
    np.testing.assert_array_equal(loaded.user_vectors, vectors.user_vectors)
    np.testing.assert_array_equal(loaded.item_vectors, vectors.item_vectors)
    with pytest.raises(ValueError, match="vectors of D1"):
        load_sequence_vectors(tmp_path / "v", "D2")
    with pytest.raises(FileExistsError):
        save_sequence_vectors(vectors, tmp_path / "v", "D1")


def test_the_reference_settings_and_their_changes() -> None:
    assert (REFERENCE.architecture, REFERENCE.history_length) == ("sasrec_id", 20)
    assert (REFERENCE.training.epochs, REFERENCE.training.batch_size) == (5, 1024)
    assert (REFERENCE.chain.e_update, REFERENCE.chain.replay) == (2, 0.5)
    option = with_base(REFERENCE, "gru4rec_mm", 50, 43)
    assert (option.architecture, option.history_length, option.training.seed) == (
        "gru4rec_mm",
        50,
        43,
    )
    assert option.model == REFERENCE.model and option.chain == REFERENCE.chain
    update = with_update(option, 0.0003, 1, 44)
    assert (update.training.fine_tune_learning_rate, update.chain.e_update) == (0.0003, 1)
    assert update.chain.seed == 44 and update.training.seed == 43
    with pytest.raises(ValueError, match="architecture"):
        with_base(REFERENCE, "bert4rec", 20, 42)
    raw = yaml.safe_load(get_paths().r12_search_config_file.read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="multiple of num_heads"):
        parse_r12_config(
            {**raw["reference"], "model": {**raw["reference"]["model"], "num_heads": 3}}, "x"
        )
    with pytest.raises(ValueError):
        parse_r12_config({**raw["reference"], "quota": 400}, "x")
