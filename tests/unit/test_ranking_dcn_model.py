"""Tests for DCNv2, its data order and its training (hmrec.ranking.dcn_model, dcn_order, dcn_train).

The model's parameters are counted by hand; a cross layer is computed again by hand; the batches
are checked row by row; the training's rates are the cosine's; its loss is stage 3's ranking loss.
"""

import numpy as np
import pytest
import torch
from torch.nn import functional

from hmrec.preranking.cold_mlp import bucket_gathers, ranking_loss, ranking_loss_from
from hmrec.preranking.cold_search import Prepared
from hmrec.ranking.dcn_model import CrossLayer, Dcnv2, parameter_count
from hmrec.ranking.dcn_order import epoch_batches, queries_of
from hmrec.ranking.dcn_settings import DcnModel, DcnTraining
from hmrec.ranking.dcn_train import ModelShape, cosine_rates, train_seed

SMALL = DcnModel(cross_layers=2, cross_rank=3, deep_dims=(5, 4), dropout=0.0)


def test_the_parameter_count_by_hand() -> None:
    # V = 4 numeric columns (8 inputs with flags), two code tables of 3 and 5 rows, width 2:
    # width = 8 + 2 x 2 = 12.
    model = Dcnv2(4, (3, 5), 2, SMALL)
    embeddings = (3 + 5) * 2
    cross = 2 * (12 * 3 + 3 * 12 + 12 + 2 * 12)  # V, U with its bias, LayerNorm's weight and bias
    deep = (12 * 5 + 5 + 2 * 5) + (5 * 4 + 4 + 2 * 4)
    output = (12 + 4) + 1
    assert parameter_count(model) == embeddings + cross + deep + output
    assert model.width == 12


def test_the_reference_width_and_parameters() -> None:
    # The committed shape: 63 numeric columns, six code tables (the vocabularies + 1), width 174.
    reference = DcnModel(cross_layers=3, cross_rank=32, deep_dims=(256, 128), dropout=0.15)
    model = Dcnv2(63, (133, 20, 22, 6, 58, 51), 8, reference)
    assert model.width == 2 * 63 + 6 * 8 == 174
    assert parameter_count(model) == 116_061  # 113,741 dense + 2,320 in the embeddings


def test_a_cross_layer_by_hand() -> None:
    torch.manual_seed(3)
    layer = CrossLayer(4, 2)
    initial, current = torch.randn(3, 4), torch.randn(3, 4)
    inner = current @ layer.down.weight.T @ layer.up.weight.T + layer.up.bias
    expected = functional.layer_norm(current + initial * inner, (4,), layer.norm.weight,
                                     layer.norm.bias)  # fmt: skip
    assert torch.allclose(layer(initial, current), expected, atol=1e-6)


def test_the_forward_shape_and_the_padding_row() -> None:
    torch.manual_seed(0)
    model = Dcnv2(4, (3, 5), 2, SMALL).eval()
    numeric = torch.randn(6, 8)
    codes = torch.tensor([[0, 0], [1, 4], [2, 3], [0, 1], [1, 0], [2, 2]])
    assert model(numeric, codes).shape == (6,)
    first = model.embeddings[0]
    assert isinstance(first, torch.nn.Embedding)
    assert torch.equal(first.weight[0], torch.zeros(2))  # row 0 is padding


def test_the_shuffled_batches() -> None:
    ids = np.array([5, 5, 6, 6, 6, 7, 8, 8, 8, 8, 8, 9], dtype=np.int32)
    queries = queries_of(ids)
    assert queries.starts.tolist() == [0, 2, 5, 6, 11]
    assert queries.sizes.tolist() == [2, 3, 1, 5, 1]
    batches = list(epoch_batches(queries, np.random.default_rng(1), 4))
    rows = np.concatenate([batch.rows for batch in batches])
    assert sorted(rows.tolist()) == list(range(ids.size))  # every row once
    for batch in batches:
        assert int(batch.sizes.sum()) == batch.rows.size
        assert batch.rows.size <= 4 or batch.sizes.size == 1  # a longer query is its own batch
        # Each query's rows are consecutive and whole within the batch.
        position = 0
        for size in batch.sizes:
            group = batch.rows[position : position + size]
            assert np.unique(ids[group]).size == 1 and np.all(np.diff(group) == 1)
            assert np.sum(ids == ids[group[0]]) == size
            position += size
    again = list(epoch_batches(queries, np.random.default_rng(1), 4))
    assert all(np.array_equal(a.rows, b.rows) for a, b in zip(batches, again, strict=True))
    with pytest.raises(ValueError, match="consecutive"):
        queries_of(np.array([1, 1, 2, 1], dtype=np.int32))


def test_the_cosine_rates() -> None:
    rates = cosine_rates(0.001, 5)
    expected = [0.001, 0.000904508, 0.000654508, 0.000345492, 0.0000954915]
    assert np.allclose(rates, expected, rtol=1e-6)


def test_the_batch_loss_is_stage_3s_ranking_loss() -> None:
    torch.manual_seed(1)
    logits = torch.randn(7)
    labels = torch.tensor([1.0, 0, 0, 0, 1, 1, 0])
    sizes = np.array([3, 4], dtype=np.int64)
    gathers = [torch.from_numpy(gather) for gather in bucket_gathers(sizes)]
    assert torch.allclose(ranking_loss_from(logits, labels, (2, gathers), 0.7),
                          ranking_loss(logits, labels, sizes, 0.7))  # fmt: skip


def toy_data(rows_per_query: int = 6, queries: int = 40) -> Prepared:
    """A learnable toy: the first value column says which row of a query is bought."""
    rng = np.random.default_rng(0)
    n = rows_per_query * queries
    standard = rng.normal(size=(n, 3)).astype(np.float32)
    labels = np.zeros(n, dtype=np.float32)
    labels[::rows_per_query] = 1.0
    standard[labels == 1, 0] += 3.0
    return Prepared(standard, np.zeros((n, 3), dtype=np.uint8),
                    rng.integers(0, 3, size=(n, 1)).astype(np.int16), labels)  # fmt: skip


def test_a_training_follows_the_cosine_and_learns() -> None:
    prepared = toy_data()
    ids = np.repeat(np.arange(40, dtype=np.int32), 6)
    settings = DcnTraining("shuffled", 24, 4, 0.01, 1e-4, "cosine_per_epoch", 0.7, (42,))
    shape = ModelShape(3, (3,), 2, SMALL)
    trained = train_seed((prepared, queries_of(ids)), shape, settings, (42, 4, torch.device("cpu")))
    assert np.allclose(trained.rates, cosine_rates(0.01, 4))
    assert len(trained.snapshots) == 4 and trained.batches == 10
    assert trained.losses[-1] < trained.losses[0]
    # The same seed gives the same weights on the CPU.
    again = train_seed((prepared, queries_of(ids)), shape, settings, (42, 1, torch.device("cpu")))
    first = trained.snapshots[0]
    assert all(torch.equal(first[key], again.snapshots[0][key]) for key in first)
