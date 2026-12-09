"""Tests for phase B's model options and their training (v2-s4-m2; torch side).

hmrec.ranking.dcn_model (the deep branch alone, the item ID's table, the attention) and
hmrec.ranking.dcn_train (the ID's inputs and its dropout). The parameter counts are the config's
formulas (configs/v2/ranking_dcnv2_search.yaml), computed by hand here; the attention is computed
again by hand on a small case.
"""

import numpy as np
import torch

from hmrec.preranking.cold_search import Prepared
from hmrec.ranking import dcn_train
from hmrec.ranking.dcn_history import RowHistories
from hmrec.ranking.dcn_model import Dcnv2, HistoryAttention, ModelExtras, parameter_count
from hmrec.ranking.dcn_order import queries_of
from hmrec.ranking.dcn_settings import DcnModel, DcnTraining
from hmrec.ranking.dcn_train import ModelShape, TrainExtras, train_seed

REFERENCE = DcnModel(cross_layers=3, cross_rank=32, deep_dims=(256, 128), dropout=0.15)
CARDINALITIES = (133, 20, 22, 6, 58, 51)  # the six vocabularies + 1: 2,320 / 8 = 290 rows
PHASE_A_KEYS = [
    *(f"embeddings.{i}.weight" for i in range(6)),
    *(f"cross.{layer}.{name}" for layer in range(3)
      for name in ("down.weight", "up.weight", "up.bias", "norm.weight", "norm.bias")),
    "deep.0.weight", "deep.0.bias", "deep.1.weight", "deep.1.bias", "deep.4.weight",
    "deep.4.bias", "deep.5.weight", "deep.5.bias", "output.weight", "output.bias",
]  # fmt: skip


def dense(width: int, cross: bool = True) -> int:
    """The config's formulas: 458 W + 34,049 with 3 cross layers, 256 W + 34,049 without."""
    return 458 * width + 34_049 if cross else 256 * width + 34_049


def test_phase_as_model_is_unchanged_without_an_option() -> None:
    model = Dcnv2(63, CARDINALITIES, 8, REFERENCE)
    assert parameter_count(model) == 116_061 == dense(174) + 2_320
    assert list(model.state_dict()) == PHASE_A_KEYS
    assert not model.uses_ids and model.item_table is None and model.history_attention is None


def test_the_parameters_of_a1_a2_and_a3() -> None:
    deep_only = DcnModel(cross_layers=0, cross_rank=32, deep_dims=(256, 128), dropout=0.15)
    assert (
        parameter_count(Dcnv2(63, CARDINALITIES, 8, deep_only))
        == 80_913
        == dense(174, False) + 2_320
    )
    k = 1_000  # a vocabulary of 1,000 articles: a table of 1,002 rows of width 16
    a2 = Dcnv2(63, CARDINALITIES, 8, REFERENCE, ModelExtras(k + 2, 16, False))
    assert a2.width == 190 and parameter_count(a2) == dense(190) + 2_320 + 16 * (k + 2)
    a3 = Dcnv2(63, CARDINALITIES, 8, REFERENCE, ModelExtras(k + 2, 16, True))
    assert a3.width == 207
    assert parameter_count(a3) == dense(207) + 2_320 + 512 + 16 * (k + 2)
    # The bounds of the config: every article of the catalogue in the vocabulary.
    assert dense(190) + 2_320 + 16 * 105_544 == 1_812_093
    assert dense(207) + 2_320 + 512 + 16 * 105_544 == 1_820_391


def test_the_deep_branch_alone_reads_no_x0_term() -> None:
    torch.manual_seed(0)
    model = Dcnv2(4, (3,), 2, DcnModel(0, 3, (5, 4), 0.0)).eval()
    numeric, codes = torch.randn(3, 8), torch.tensor([[1], [2], [0]])
    initial = torch.cat([numeric, model.embeddings[0](codes[:, 0])], dim=1)
    expected = model.output(model.deep(initial)).squeeze(-1)
    assert model.output.in_features == 4
    assert torch.allclose(model(numeric, codes), expected)


def test_the_attention_by_hand_and_its_mask() -> None:
    torch.manual_seed(1)
    attention = HistoryAttention(2)
    candidate = torch.randn(2, 2)
    purchases = torch.randn(2, 3, 2)
    filled = torch.tensor([[True, True, False], [False, False, False]])
    summary, without = attention(candidate, purchases, filled)
    query = candidate[0] @ attention.query.weight.T
    keys = purchases[0, :2] @ attention.key.weight.T
    weights = torch.softmax(keys @ query / np.sqrt(2), dim=0)
    assert torch.allclose(summary[0], weights @ purchases[0, :2], atol=1e-6)
    # A customer without a purchase: u = 0, f = 1, no NaN.
    assert torch.equal(summary[1], torch.zeros(2)) and without.squeeze(1).tolist() == [0.0, 1.0]
    # A padded slot's content changes nothing.
    changed = purchases.clone()
    changed[0, 2] = 100.0
    changed[1] = -7.0
    again, _ = attention(candidate, changed, filled)
    assert torch.equal(again, summary)


def test_no_history_gives_finite_gradients() -> None:
    torch.manual_seed(2)
    model = Dcnv2(2, (3,), 2, DcnModel(1, 2, (3,), 0.0), ModelExtras(6, 4, True))
    numeric, codes = torch.randn(3, 4), torch.tensor([[1], [2], [0]])
    ids = torch.tensor([2, 1, 5])
    history = torch.tensor([[3, 4, 0], [0, 0, 0], [1, 0, 0]])  # the second row: no purchase
    model(numeric, codes, ids, history).sum().backward()
    for parameter in model.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
    table = model.item_table
    assert table is not None and torch.equal(table.weight[0], torch.zeros(4))  # the padding row


def training_data() -> tuple[Prepared, np.ndarray]:
    """Twelve training rows of four queries, two numeric columns and one code."""
    rng = np.random.default_rng(0)
    rows = 12
    prepared = Prepared(rng.normal(size=(rows, 2)).astype(np.float32),
                        np.zeros((rows, 2), dtype=np.uint8),
                        rng.integers(0, 3, size=(rows, 1)).astype(np.int16),
                        np.tile(np.array([1, 0, 0], dtype=np.float32), 4))  # fmt: skip
    return prepared, np.repeat(np.arange(4, dtype=np.int32), 3)


def test_the_id_dropout_keeps_the_batches_and_draws_anew_each_epoch(monkeypatch) -> None:
    prepared, query_ids = training_data()
    queries = queries_of(query_ids)
    settings = DcnTraining("shuffled", 4, 3, 0.01, 1e-4, "cosine_per_epoch", 0.7, (42,))
    model = DcnModel(1, 2, (3,), 0.0)
    seen: dict[str, list[list[int]]] = {"plain": [], "id": []}
    original = dcn_train.epoch_batches
    current = {"key": "plain"}

    def recording(queries_arg, generator, batch_rows):
        for batch in original(queries_arg, generator, batch_rows):
            seen[current["key"]].append(batch.rows.tolist())
            yield batch

    monkeypatch.setattr(dcn_train, "epoch_batches", recording)
    train_seed((prepared, queries), ModelShape(2, (3,), 2, model), settings,
               (42, 3, torch.device("cpu")))  # fmt: skip
    current["key"] = "id"
    ids = np.arange(2, 14, dtype=np.int64)
    history = RowHistories(np.zeros((4, 2), dtype=np.int64), np.repeat(np.arange(4), 3))
    drawn: list[np.ndarray] = []
    real_dropout = dcn_train.dropout_rows

    def dropout(rows, generator, rate, unknown):
        out = real_dropout(rows, generator, rate, unknown)
        drawn.append(out)
        return out

    monkeypatch.setattr(dcn_train, "dropout_rows", dropout)
    extras = TrainExtras(ids, history, 0.5, 1, 1)
    train_seed((prepared, queries), ModelShape(2, (3,), 2, model, ModelExtras(14, 2, True)),
               settings, (42, 3, torch.device("cpu")), extras)  # fmt: skip
    assert seen["id"] == seen["plain"]  # the same batches: the dropout has its own generator
    assert len(drawn) == 3  # one draw per epoch
    assert not all(np.array_equal(drawn[0], other) for other in drawn[1:])  # anew each epoch
    for draw in drawn:
        assert set(np.unique(draw[draw != ids])) <= {1}  # a dropped ID becomes the unknown row
    expected = np.random.default_rng([42, 1]).random(12) < 0.5
    assert np.array_equal(drawn[0] == 1, expected)  # drawn by default_rng([seed, 1])
