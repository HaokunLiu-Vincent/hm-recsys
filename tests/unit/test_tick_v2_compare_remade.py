"""The chains made again after a withdrawn release (v2-s6-m3, for m4's drill 7).

The states are made as the drill makes them: the smoke's two ticks are published, its state folder
is copied to s6m4-drill-7 (infra/operate.sh v2-copy-state), the K release is withdrawn there by the
real command, and guard opens the next attempt at K, whose ingest and chain tasks finish. The
copied records still name the smoke's work states, so the withdrawn release's checkpoints are read
from the smoke's K tick.

The vectors are stand-ins (the real ones need trained models): two customers and two articles, each
with one-dimensional vectors. The panel has the four pairs, so with customers [1, 2] and articles
[1, 3] the dot products are [1, 3, 2, 6]: mean absolute value 3. By hand:

    the same vectors             correlation 1, mean absolute difference 0
    articles [1, 3.03] remade    differences [0, 0.03, 0, 0.06], their mean 0.0225, 0.0075 of the
                                 mean: above the limit 1.0e-3, although the correlation is above
                                 0.999
"""

import io
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import polars as pl
import pytest
import torch
from tick_v2_example import (
    IDENTITY,
    PROJECT,
    SETTINGS,
    K,
    bucket_root,
    commit,
    finish_unit,
    pipeline_state,
    state_paths,
    tick_and_publish,
)

from hmrec.csv_records import append_rows
from hmrec.frozen_candidates.chains import CHAIN_COLUMNS
from hmrec.tick_v2 import compare_remade
from hmrec.tick_v2.compare import PARTS, load_acceptance
from hmrec.tick_v2.compare_remade import CHAIN_TASKS, PART, remade_of, remade_rows
from hmrec.tick_v2.guard import TickPlan, decide
from hmrec.tick_v2.pointer import Who, current_release, withdraw
from hmrec.tick_v2.view import TickView
from hmrec.vectors import UserItemVectors

SMOKE, DRILL = "s6m3-smoke", "s6m4-drill-7"
WITHDRAWN, WITHDRAWN_WORK = "2020-09-23-a1", f"{SMOKE}-20200923-a1"
REMADE_WORK = f"{DRILL}-20200923-a2"
WHO = Who("job-1", "b" * 40, allow_rehearsal=True)
ACCEPTANCE = load_acceptance(PROJECT.tick_config_file)


def withdrawn_drill(tmp_path: Path) -> TickPlan:
    """The drill's state with K's release withdrawn; the plan of the attempt guard opens next."""
    for _ in range(2):
        tick_and_publish(tmp_path, SETTINGS, SMOKE)
    states = bucket_root(tmp_path) / "states"
    shutil.copytree(states / SMOKE, states / DRILL)
    state = pipeline_state(tmp_path, DRILL)
    withdraw(state, WITHDRAWN, "drill 7: its chain updates are made again", WHO)
    assert current_release(state) == "2020-09-16-a1"  # rolled back by the withdrawal
    return decide(SETTINGS, DRILL, state, IDENTITY)


def finish_chains(tmp_path: Path, plan: TickPlan, units: Sequence[str]) -> None:
    """The records of the units tick-chains runs."""
    state = pipeline_state(tmp_path, DRILL)
    for name in units:
        finish_unit(state, plan, name)


def write_chain(tmp_path: Path, work: str, chain: str, weights: Sequence[float], new: str) -> None:
    """A chain's update on T4 in a work state: its checkpoint and its row."""
    root = state_paths(tmp_path, work).state_root
    content = io.BytesIO()
    torch.save({"state_dict": {"w": torch.tensor(weights)}, "note": work}, content)
    commit(root / "chains" / chain / "T4", {"T4.pt": content.getvalue()}, {"week": "T4"})
    row: dict[str, str] = {column: "" for column in CHAIN_COLUMNS}
    row.update(chain=chain, trained_week="T4", parent_sha256="p" * 64, n_new=new, n_replay="20")
    append_rows(root / "results" / f"chain_{chain}.csv", CHAIN_COLUMNS, [row])


def vectors(articles: Sequence[float]) -> UserItemVectors:
    """Customers 0 and 1 with the vectors [1] and [2]; articles 0 and 1 with the given ones."""
    index = np.array([0, 1], dtype=np.int32)
    users = np.array([[1.0], [2.0]], dtype=np.float32)
    return UserItemVectors(index, users, index, np.array(articles, dtype=np.float32)[:, None])


def stand_in_models(
    monkeypatch: pytest.MonkeyPatch, articles: Mapping[tuple[str, str], Sequence[float]]
) -> None:
    """The panel and the vectors of each (chain, work state); an R6 list by its articles' order."""
    queries = pl.DataFrame({"query_id": pl.Series([7, 8], dtype=pl.Int32)})
    pairs = pl.DataFrame({"customer_idx": pl.Series([0, 0, 1, 1], dtype=pl.Int32),
                          "article_idx": pl.Series([0, 1, 0, 1], dtype=pl.Int32)})  # fmt: skip

    def vectors_of(chain: str):
        return lambda view, frozen, queries, inputs, root: vectors(articles[chain, root.name])

    def lists(frozen: object, queries: pl.DataFrame, source: tuple) -> pl.DataFrame:
        best = np.argsort(-source[0].item_vectors[:, 0], kind="stable")
        rows = [(query, int(article), rank) for query in queries["query_id"]
                for rank, article in enumerate(best, start=1)]  # fmt: skip
        return pl.DataFrame(rows, schema=["query_id", "article_idx", "rank"], orient="row")

    monkeypatch.setattr(compare_remade, "reference_pairs", lambda *_: (queries, pairs))
    monkeypatch.setattr(compare_remade, "cpu_view", lambda view: None)
    monkeypatch.setattr(compare_remade, "v1_inputs", lambda *_: SimpleNamespace(active_pool=None))
    monkeypatch.setattr(compare_remade, "r6_vectors", vectors_of("r6"))
    monkeypatch.setattr(compare_remade, "r12_vectors", vectors_of("r12"))
    monkeypatch.setattr(compare_remade, "r6_lists", lists)


def rows_of(tmp_path: Path) -> dict[tuple[str, str], dict[str, str]]:
    """The part's rows, by (what is compared, against what)."""
    state = pipeline_state(tmp_path, DRILL)
    view = SimpleNamespace(
        paths=state_paths(tmp_path, REMADE_WORK),
        manifest=SimpleNamespace(get=lambda week: week),
        m0=SimpleNamespace(settings=SimpleNamespace(pair_chunk_size=3)),
    )
    remade = remade_of(SETTINGS, state)
    rows = remade_rows(cast(TickView, view), ACCEPTANCE, state, remade)
    assert {(row["part"], row["row"]) for row in rows} == {(PART, "7")}
    return {(row["compared"], row["against"]): row for row in rows}


def test_the_part_is_one_the_script_knows() -> None:
    assert PART in PARTS


def test_the_next_attempt_and_the_withdrawn_release_are_found(tmp_path: Path) -> None:
    plan = withdrawn_drill(tmp_path)
    assert (plan.anchor, plan.attempt, plan.work_state) == (K, 2, f"states/{REMADE_WORK}")
    state = pipeline_state(tmp_path, DRILL)
    finish_chains(tmp_path, plan, ["c1-ingest", CHAIN_TASKS[0]])
    with pytest.raises(ValueError, match=r"attempt 2 at 2020-09-23 has not finished .*r12"):
        remade_of(SETTINGS, state)
    finish_chains(tmp_path, plan, [CHAIN_TASKS[1]])
    remade = remade_of(SETTINGS, state)
    assert (remade.attempt, remade.release) == (2, WITHDRAWN)
    # The copied records name the smoke's work state: the originals are read there.
    assert remade.against == f"states/{WITHDRAWN_WORK}"
    assert remade.theirs == state_paths(tmp_path, WITHDRAWN_WORK).state_root


def test_without_a_withdrawn_release_or_a_later_attempt_it_is_refused(tmp_path: Path) -> None:
    for _ in range(2):
        tick_and_publish(tmp_path, SETTINGS, SMOKE)
    state = pipeline_state(tmp_path, SMOKE)
    with pytest.raises(ValueError, match="needs a withdrawn release at 2020-09-23"):
        remade_of(SETTINGS, state)
    withdraw(state, WITHDRAWN, "a made-up reason", WHO)
    with pytest.raises(ValueError, match="and a later attempt"):
        remade_of(SETTINGS, state)


def made_again(tmp_path: Path, new_rows: str = "10") -> None:
    """The drill after tick-chains: R6's tensors are the withdrawn release's, R12's are not."""
    plan = withdrawn_drill(tmp_path)
    finish_chains(tmp_path, plan, ["c1-ingest", *CHAIN_TASKS])
    for work, r12, new in ((WITHDRAWN_WORK, [1.0], "10"), (REMADE_WORK, [1.5], new_rows)):
        write_chain(tmp_path, work, "r6", [2.0], "10")
        write_chain(tmp_path, work, "r12", r12, new)


def test_equal_vectors_pass_and_the_tensors_are_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    made_again(tmp_path)
    same = [1.0, 3.0]
    stand_in_models(monkeypatch, {(chain, work): same for chain in ("r6", "r12")
                                  for work in (WITHDRAWN_WORK, REMADE_WORK)})  # fmt: skip
    rows = rows_of(tmp_path)
    against = f"states/{WITHDRAWN_WORK}"
    judged = {key[0]: row["passed"] for key, row in rows.items() if row["passed"] != "reported"}
    assert judged == {
        "chains/r6/T4: the update": "yes",
        "chains/r12/T4: the update": "yes",
        "r6: tt_dot on the panel of K01": "yes",
        "r12: seq_dot on the panel of K01": "yes",
        "the withdrawn release's files": "yes",
    }
    dots = rows["r12: seq_dot on the panel of K01", against]["measured"]
    assert dots == ("pairs 4; correlation 1.0; mean absolute difference 0.0 of the mean; "
                    "largest 0.0")  # fmt: skip
    # Reported for both chains: the models' tensors, and the R6 lists.
    assert rows["chains/r6/T4: the tensors", against]["measured"].startswith("1 of 1 tensors")
    assert rows["chains/r12/T4: the tensors", against]["measured"] == (
        "0 of 1 tensors equal; largest difference 0.5"
    )
    assert rows["r6: the list of K01", against]["measured"] == (
        "identical ordered lists 1.0 of 2 queries"
    )
    files = rows["the withdrawn release's files", f"the manifest of {WITHDRAWN}"]
    assert files["measured"].endswith("0 changed")


def test_other_vectors_other_rows_or_a_changed_file_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    made_again(tmp_path, new_rows="11")
    articles = {(chain, work): [1.0, 3.0] for chain in ("r6", "r12")
                for work in (WITHDRAWN_WORK, REMADE_WORK)}  # fmt: skip
    articles["r12", REMADE_WORK] = [1.0, 3.03]
    stand_in_models(monkeypatch, articles)
    served = state_paths(tmp_path, WITHDRAWN_WORK).final_test_dir("top12-blend", "S01")
    part = served / "part-00000.parquet"
    part.write_bytes(part.read_bytes() + b"x")
    rows = rows_of(tmp_path)
    failed = {key[0] for key, row in rows.items() if row["passed"] == "no"}
    assert failed == {
        "chains/r12/T4: the update",
        "r12: seq_dot on the panel of K01",
        "the withdrawn release's files",
    }
    dots = rows["r12: seq_dot on the panel of K01", f"states/{WITHDRAWN_WORK}"]["measured"]
    gap = float(dots.split("mean absolute difference ")[1].split(" of the mean")[0])
    assert gap == pytest.approx(0.0075, rel=1e-5)  # 0.0225 / 3 (float32 vectors)
    assert "1 changed" in rows[
        "the withdrawn release's files", f"the manifest of {WITHDRAWN}"
    ]["measured"]  # fmt: skip
