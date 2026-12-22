"""Row 5 of m1's acceptance: the chains' updates on T4 (docs/mlops_v2.md §9.4, §14.1; torch side).

The close-only tick at the Kaggle week's anchor updated R6's and R12's checkpoints after T3 on
T4's purchases (c4-chain-r6, c4-chain-r12, by stage 5's chain code). v2-s5-m2 made the same
updates for the Kaggle week (states/s5m2-kaggle, chains/{chain}/T4). Both are trainings on the T4,
so they are compared by the label-free chain rule (configs/v2/tick.yaml, chain_without_labels):

    exact       the update's parent (sha256), its new rows and its replay rows equal m2's
                (the chain tables' rows of the update on T4)
    the rule    the remade checkpoint's vectors of m2's first shard of K (K01's query list,
                anchor 2020-09-23) and every article, dotted over K01's panel pairs, against the
                vectors m2's checkpoint gave the same queries: a Pearson correlation of at least
                min_correlation and a mean absolute difference of at most max_mean_abs_difference
                of the mean absolute value (R6 on tt_dot, R12 on seq_dot)
    reported    the checkpoints bit for bit (their sha256), and the share of K01's queries whose
                R6 list at the lock's quota is the same, in the same order

The vectors are computed on the CPU by part C's and stage 3's own functions (as the shards of
v2-s5-m2 computed the reference), from the tick's own inputs (every row before the anchor). This
module reads no label and writes nothing: its rows go to hmrec.tick_v2.compare's table.

Torch side; no lightgbm.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import polars as pl
import torch

from hmrec.final_test.chains import lock_chain, update_row
from hmrec.final_test.context import frozen_view
from hmrec.frozen_candidates.context import FrozenRun
from hmrec.frozen_candidates.models import (
    load_r6_model,
    load_r12_model,
    r6_setup,
    r12_config,
    r12_tables,
)
from hmrec.frozen_candidates.steps import model_name
from hmrec.frozen_candidates.week import v1_inputs, vector_batches
from hmrec.paths import RecallDiagnosisPaths
from hmrec.r6_search.models import week_vectors as r6_week_vectors
from hmrec.r6_search.records import output_record, verified_folder
from hmrec.recall.build import twotower_chunks
from hmrec.recall.inputs import RecallInputs
from hmrec.recall.twotower.data import items_to_device
from hmrec.recall_diagnosis.records import read_week_queries
from hmrec.recall_v2.sequential.infer import load_sequence_vectors
from hmrec.recall_v2.sequential.infer import week_vectors as r12_week_vectors
from hmrec.tick_v2.compare import (
    AcceptanceSettings,
    ChainRule,
    Outcome,
    acceptance_row,
    dot_agreement,
    ordered_lists_share,
    read_folder,
)
from hmrec.tick_v2.layout import PipelineState, state_root_of
from hmrec.tick_v2.view import TickView
from hmrec.vectors import UserItemVectors, dot_pairs, load_vectors

R6, R12 = "r6", "r12"
R6_CHANNEL = "r6_twotower"
TWOTOWER = "twotower"
CPU = "cpu"
UPDATED_WEEK, PREDICTED_WEEK = "T4", "K"
EXACT_FIELDS = ("parent_sha256", "n_new", "n_replay")


def checkpoint(root: Path, chain: str) -> tuple[Path, str]:
    """A chain's checkpoint after T4 in a state: its file and its record's sha256 (checked)."""
    folder = verified_folder(root / "chains" / chain / UPDATED_WEEK)
    name = model_name(UPDATED_WEEK)
    return folder / name, str(output_record(folder)["files"][name])


def exact_rows(view: TickView, reference: Path, chain: str, against: str) -> list[dict[str, str]]:
    """The update's parent and rows against m2's (exact), and the checkpoints (reported)."""
    mine = update_row(view.paths.state_root / "results", chain, UPDATED_WEEK)
    theirs = update_row(reference / "results", chain, UPDATED_WEEK)
    differing = [field for field in EXACT_FIELDS if mine[field] != theirs[field]]
    measured = ", ".join(f"{field} {mine[field]} against {theirs[field]}" for field in EXACT_FIELDS)
    mine_sha, their_sha = (
        checkpoint(view.paths.state_root, chain)[1],
        checkpoint(reference, chain)[1],
    )
    compared = f"chains/{chain}/{UPDATED_WEEK}"
    return [
        acceptance_row("chains", "5", (f"{compared}: the update", against), "exact",
                       Outcome(not differing, measured)),
        acceptance_row("chains", "5", (f"{compared}: the checkpoint", against), "reported",
                       f"bit-equal {mine_sha == their_sha} ({mine_sha} against {their_sha})"),
        acceptance_row("chains", "5", (f"{compared}: the tensors", against), "reported",
                       tensors_report(checkpoint(view.paths.state_root, chain)[0],
                                      checkpoint(reference, chain)[0])),
    ]  # fmt: skip


@dataclass(frozen=True)
class TensorGap:
    """How two checkpoints' models compare.

    Attributes:
        equal: The tensors that are bit-equal.
        total: The tensors of the model.
        largest: The largest absolute difference of a value (0 when every tensor is equal).
    """

    equal: int
    total: int
    largest: float

    @property
    def all_equal(self) -> bool:
        """True if the two models are the same, bit for bit."""
        return self.equal == self.total


def compare_tensors(mine: Path, theirs: Path) -> TensorGap:
    """Two checkpoints' models, tensor by tensor (v2-s6-m2; judged only by v2-s6-m3's decision 4).

    A checkpoint file holds more than its tensors (the optimizer's state, the record's fields),
    so two files may differ while every tensor of the model is equal; m1's R6 checkpoints did
    differ by sha256 while their dot products were equal. This tells the two apart.

    Raises:
        ValueError: If the two models' tensors have other names.
    """
    first = torch.load(mine, map_location="cpu", weights_only=True)
    second = torch.load(theirs, map_location="cpu", weights_only=True)
    states = (first.get("state_dict", first), second.get("state_dict", second))
    tensors = [{key: value for key, value in state.items() if isinstance(value, torch.Tensor)}
               for state in states]  # fmt: skip
    if set(tensors[0]) != set(tensors[1]):
        raise ValueError("the models' tensors have other names")
    equal = [key for key in tensors[0] if torch.equal(tensors[0][key], tensors[1][key])]
    floating = [key for key in tensors[0] if tensors[0][key].is_floating_point()]
    gaps = [(tensors[0][key].double() - tensors[1][key].double()).abs().max() for key in floating]
    largest = max((float(gap) for gap in gaps), default=0.0)
    return TensorGap(len(equal), len(tensors[0]), largest)


def tensors_report(mine: Path, theirs: Path) -> str:
    """compare_tensors in words, for a reported row of the acceptance (never a rule there)."""
    gap = compare_tensors(mine, theirs)
    return f"{gap.equal} of {gap.total} tensors equal; largest difference {gap.largest!r}"


def cpu_view(view: TickView) -> FrozenRun:
    """Part C's context on the close-only tick's work state, for the week K, on the CPU."""
    torch.set_num_threads(view.base.num_threads)
    return replace(frozen_view(view, (PREDICTED_WEEK,), UPDATED_WEEK), device=CPU)


def r6_vectors(
    view: TickView, frozen: FrozenRun, queries: pl.DataFrame, inputs: RecallInputs, root: Path
) -> UserItemVectors:
    """R6's vectors of the queries and every article from a state's checkpoint after T4.

    Args:
        view: The tick's view (its settings and locks).
        frozen: Part C's context on the tick's work state (cpu_view).
        queries: The query list, one row per query.
        inputs: The tick's inputs of the week K (every row before the anchor).
        root: The root of the state whose checkpoint is used (the tick's own work state, or
            another attempt's).
    """
    setup = r6_setup(frozen, lock_chain(view, R6))
    resources = load_r6_model(frozen, setup, *checkpoint(root, R6))
    chunk = twotower_chunks(view.base).encode_queries
    return r6_week_vectors(resources, setup.config, queries, inputs, chunk)


def r12_vectors(
    view: TickView, frozen: FrozenRun, queries: pl.DataFrame, inputs: RecallInputs, root: Path
) -> UserItemVectors:
    """R12's vectors of the queries and every article from a state's checkpoint after T4.

    The arguments are r6_vectors'.
    """
    chain = lock_chain(view, R12)
    config, tables = r12_config(frozen, chain), r12_tables(frozen)
    loaded = load_r12_model(frozen, config, tables, *checkpoint(root, R12))
    features = items_to_device(tables.items, torch.device(CPU))
    with torch.no_grad():
        return r12_week_vectors(loaded, features, queries, inputs,
                                twotower_chunks(view.base).encode_queries)  # fmt: skip


def panel_dots(view: TickView, pairs: pl.DataFrame, vectors: UserItemVectors) -> np.ndarray:
    """float32 [pairs]: the dot products of the panel's pairs (customer_idx, article_idx)."""
    return dot_pairs(vectors, pairs["customer_idx"].to_numpy(), pairs["article_idx"].to_numpy(),
                     view.m0.settings.pair_chunk_size)  # fmt: skip


def dot_row(
    chain: str, dots: tuple[np.ndarray, np.ndarray], rule_of: ChainRule, against: str
) -> dict[str, str]:
    """The rule on one chain's dot products over the panel (the reference's first)."""
    correlation, mean_gap, largest = dot_agreement(*dots)
    passed = (correlation >= rule_of.min_correlation
              and mean_gap <= rule_of.max_mean_abs_difference)  # fmt: skip
    rule = (f"correlation at least {rule_of.min_correlation:g}, mean absolute difference at "
            f"most {rule_of.max_mean_abs_difference:g} of the mean absolute value")  # fmt: skip
    measured = (f"pairs {dots[0].size}; correlation {correlation!r}; mean absolute difference "
                f"{mean_gap!r} of the mean; largest {largest!r}")  # fmt: skip
    dot = "tt_dot" if chain == R6 else "seq_dot"
    return acceptance_row("chains", "5", (f"{chain}: {dot} on the panel of K01", against), rule,
                          Outcome(passed, measured))  # fmt: skip


def r6_lists(
    frozen: FrozenRun, queries: pl.DataFrame, source: tuple[UserItemVectors, pl.DataFrame]
) -> pl.DataFrame:
    """R6's lists of the queries at the lock's quota: (query_id, article_idx, rank).

    Args:
        frozen: Part C's context.
        queries: The query list, one row per query.
        source: (R6's vectors, the active pool: one row per article that may be recommended).
    """
    lists = pl.concat(list(vector_batches(frozen, queries.sort("query_id"), source, R6_CHANNEL)))
    return lists.select("query_id", "article_idx", "rank")


def r6_list_row(
    lists: pl.DataFrame, reference: pl.DataFrame, queries: int, against: str
) -> dict[str, str]:
    """The share of K01's queries whose R6 list is the reference's, in order (reported)."""
    share = ordered_lists_share(lists, reference, "rank")
    measured = f"identical ordered lists {share!r} of {queries} queries"
    return acceptance_row("chains", "5", ("r6: the list of K01", against), "reported", measured)


def reference_pairs(
    root: Path, reference: Mapping[str, str], paths: RecallDiagnosisPaths
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """K01's query list and its panel's pairs with each query's customer_idx (m2's state)."""
    queries = read_week_queries(replace(paths, state_root=root), reference["shard"])
    panel = read_folder(root / reference["panel"], ["query_id", "article_idx"])
    customers = queries.select("query_id", "customer_idx")
    return queries, panel.join(customers, on="query_id", how="left", maintain_order="left")


def chain_rows(
    view: TickView, acceptance: AcceptanceSettings, state: PipelineState
) -> list[dict[str, str]]:
    """Row 5 (see the module docstring)."""
    reference = {key: str(value) for key, value in acceptance.reference.items()}
    root = state_root_of(state.root, reference["state"])
    shard, against = reference["shard"], reference["state"]
    rows = exact_rows(view, root, R6, against) + exact_rows(view, root, R12, against)
    queries, pairs = reference_pairs(root, reference, view.paths)
    frozen = cpu_view(view)
    inputs = v1_inputs(frozen, view.manifest.get(PREDICTED_WEEK))
    mine_r6 = r6_vectors(view, frozen, queries, inputs, view.paths.state_root)
    theirs_r6 = load_vectors(verified_folder(root / reference["r6_vectors"]), TWOTOWER, shard)
    r6_dots = (panel_dots(view, pairs, theirs_r6), panel_dots(view, pairs, mine_r6))
    rows.append(dot_row(R6, r6_dots, acceptance.chain_rules[R6],
                        f"{against}/{reference['r6_vectors']}"))  # fmt: skip
    mine_r12 = r12_vectors(view, frozen, queries, inputs, view.paths.state_root)
    theirs_r12 = load_sequence_vectors(verified_folder(root / reference["r12_vectors"]), shard)
    r12_dots = (panel_dots(view, pairs, theirs_r12), panel_dots(view, pairs, mine_r12))
    rows.append(dot_row(R12, r12_dots, acceptance.chain_rules[R12],
                        f"{against}/{reference['r12_vectors']}"))  # fmt: skip
    their_list = read_folder(root / reference["r6_list"], ["query_id", "article_idx", "rank"])
    my_lists = r6_lists(frozen, queries, (mine_r6, inputs.active_pool))
    rows.append(r6_list_row(my_lists, their_list, queries.height,
                            f"{against}/{reference['r6_list']}"))  # fmt: skip
    return rows
