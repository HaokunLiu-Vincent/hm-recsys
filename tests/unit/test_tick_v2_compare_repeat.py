"""One week trained twice inside the tick (v2-s6-m3, part C4; hmrec.tick_v2.compare_repeat).

The states are made as part C4 makes them: guard opens the smoke's T4 tick and it is published,
the state folder is copied to s6m3-smoke2, and the K tick runs on both. The two K ticks have five
customers (0 .. 4) in two shards, S01 (0, 1, 2) and S02 (3, 4), with two candidates each (articles
0 and 1), so ten rows. By hand, the copy's tick against the first one's:

    seq_dot     0.5 for article 0 and 0.25 for article 1 everywhere; the copy's is 0.125 higher on
                customer 4's article 0 and missing on customer 3's article 1, where the first tick's
                is not: rows both hold with a value 9, that differ 2 (a value missing on one side
                only differs), missing on one side only 1, largest difference 0.125
    R5's list   the same rows; the copy's shard S01 has one row more (customer 2, article 7)
    Top-2       LightGBM's equal; the blend's: customer 0's two articles in the other order,
                customer 4's second article another one. In order 3 of 5, as sets 4 of 5, shared
                articles (2 + 2 + 2 + 2 + 1) / 5 = 1.8
"""

import io
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import polars as pl
import pytest
import torch
from tick_v2_example import (
    SETTINGS,
    K,
    bucket_root,
    commit,
    pipeline_state,
    state_paths,
    tick_and_publish,
    top_frame,
    write_shards_table,
)

from hmrec.csv_records import append_rows
from hmrec.frozen_candidates.chains import CHAIN_COLUMNS
from hmrec.tick_v2.compare_repeat import PART, Repeat, repeat_of, repeat_rows
from hmrec.tick_v2.settings import TickSettings

FIRST, COPY = "s6m3-smoke", "s6m3-smoke2"
FIRST_WORK, COPY_WORK = f"{FIRST}-20200923-a1", f"{COPY}-20200923-a1"
BASE = 160_000_000
SHARDS = {"S01": (0, 1, 2), "S02": (3, 4)}
ORDERS = ("lightgbm", "blend")
ON: TickSettings = replace(SETTINGS, r12_deterministic=True)
Rows = Mapping[tuple[int, int], float]


def scores(changes: Rows, column: str, customers: Sequence[int], extra: Rows) -> pl.DataFrame:
    """The rows (customer, article) of a shard with a float32 column (see the docstring)."""
    values = {(c, a): 0.5 if a == 0 else 0.25 for c in customers for a in (0, 1)}
    values.update({key: value for key, value in {**changes, **extra}.items()
                   if key[0] in customers})  # fmt: skip
    keys = sorted(values)
    return pl.DataFrame({
        "query_id": pl.Series([BASE + c for c, _ in keys], dtype=pl.Int32),
        "article_idx": pl.Series([a for _, a in keys], dtype=pl.Int32),
        column: pl.Series([values[key] for key in keys], dtype=pl.Float32),
    })  # fmt: skip


def saved(payload: Mapping[str, object]) -> bytes:
    """What torch.save writes."""
    content = io.BytesIO()
    torch.save(dict(payload), content)
    return content.getvalue()


def write_checkpoint(folder: Path, weights: Sequence[float], note: str) -> None:
    """A chain's checkpoint after T4: its tensors and a field that is not one."""
    payload = {"state_dict": {"a": torch.tensor(weights), "b": torch.tensor([1.0])}, "note": note}
    commit(folder, {"T4.pt": saved(payload)}, {"week": "T4"})


def write_tick(
    tmp_path: Path, work: str, dots: Rows, r5: Rows, blend: Mapping[int, Sequence[int]],
    r12: Sequence[float], new_rows: str = "10",
) -> None:  # fmt: skip
    """What the comparison reads of one K tick's work state."""
    paths = state_paths(tmp_path, work)
    root = paths.state_root
    write_shards_table(paths, SHARDS, BASE)
    for chain, weights in (("r6", [1.0, 2.0]), ("r12", r12)):
        write_checkpoint(root / "chains" / chain / "T4", weights, work)
        row: dict[str, str] = {}
        row.update(dict.fromkeys(CHAIN_COLUMNS, ""))
        row.update(chain=chain, trained_week="T4", parent_sha256="p" * 64, n_new=new_rows,
                   n_replay="10")  # fmt: skip
        append_rows(root / "results" / f"chain_{chain}.csv", CHAIN_COLUMNS, [row])
    commit(root / "prerank_search/m0-models/K", {"model.txt": b"trees"}, {"week": "K"})
    commit(root / "final_test/lgb_model/K", {"model.txt": work.encode()}, {"week": "K"})
    dcn = {"state_dict": {"w": torch.tensor([1.0, 2.0, 3.0])}, "seed": 42}
    commit(root / "final_test/dcn_model/K", {"model.pt": saved(dcn)}, {"week": "K"})
    lists = {"lightgbm": {c: (0, 1) for c in range(5)}, "blend": blend}
    for shard, customers in SHARDS.items():
        commit(
            root / f"prerank/{shard}/table",
            {"part-00000.parquet": scores(dots, "seq_dot", customers, {})},
            {"week": shard},
        )
        commit(
            root / f"search/{shard}/r5_wals",
            {"part-00000.parquet": scores({}, "score", customers, r5)},
            {"week": shard},
        )
        for order in ORDERS:
            own = {c: lists[order][c] for c in customers}
            commit(root / f"final_test/top12-{order}/{shard}",
                   {"part-00000.parquet": top_frame(own, BASE)}, {"week": shard})  # fmt: skip


def made(tmp_path: Path) -> None:
    """The smoke's T4 release, its state copied, and the K tick of both published."""
    tick_and_publish(tmp_path, SETTINGS, FIRST)
    states = bucket_root(tmp_path) / "states"
    shutil.copytree(states / FIRST, states / COPY)  # as infra/operate.sh v2-copy-state
    for name in (FIRST, COPY):
        tick_and_publish(tmp_path, SETTINGS, name)
        # The made-up release's own Top-K (S01) makes way for this test's lists.
        shutil.rmtree(states / f"{name}-20200923-a1" / "final_test")


def both_ticks(tmp_path: Path, r12: Sequence[float], new_rows: str = "10") -> None:
    """The two K ticks of the module docstring; the copy's R12 has the weights `r12`."""
    same = {c: (0, 1) for c in range(5)}
    write_tick(tmp_path, FIRST_WORK, {}, {}, same, [0.5, 0.25])
    write_tick(tmp_path, COPY_WORK, {(4, 0): 0.625, (3, 1): float("nan")}, {(2, 7): 0.125},
               {**same, 0: (1, 0), 4: (0, 5)}, r12, new_rows)  # fmt: skip


def found(tmp_path: Path) -> dict[str, dict[str, str]]:
    """The part's rows by what they compare."""
    rows = repeat_rows(ON, pipeline_state(tmp_path, COPY), ORDERS)
    assert {row["part"] for row in rows} == {PART}
    return {row["compared"]: row for row in rows}


def test_the_copys_k_tick_starts_from_the_first_smokes_t4_release(tmp_path: Path) -> None:
    made(tmp_path)
    both_ticks(tmp_path, [0.5, 0.25])
    repeat = repeat_of(ON, pipeline_state(tmp_path, COPY))
    assert (repeat.mine.name, repeat.theirs.name) == (COPY_WORK, FIRST_WORK)
    assert repeat.shards == ("S01", "S02")
    assert repeat.against == f"states/{FIRST_WORK}"
    # The copied attempt still names the first smoke's work state: both K ticks read the same T4.
    state = pipeline_state(tmp_path, COPY)
    from hmrec.tick_v2.guard import previous_release, release_work_state  # noqa: PLC0415

    previous = previous_release(state, K)
    assert previous == "2020-09-16-a1"
    assert release_work_state(state, previous) == f"states/{FIRST}-20200916-a1"


def test_equal_tensors_pass_and_every_other_row_is_reported(tmp_path: Path) -> None:
    made(tmp_path)
    both_ticks(tmp_path, [0.5, 0.25])
    rows = found(tmp_path)
    judged = {name: row["passed"] for name, row in rows.items() if row["passed"] != "reported"}
    assert judged == {"chains/r12/T4: the update": "yes", "chains/r12/T4: the tensors": "yes"}
    # The two files differ (each holds its tick's note); their two tensors are equal.
    tensors = rows["chains/r12/T4: the tensors"]["measured"]
    assert tensors == "2 of 2 tensors equal; largest difference 0.0"
    assert rows["chains/r6/T4: the tensors"]["measured"].startswith("2 of 2 tensors equal")
    assert rows["prerank_search/m0-models/K"]["measured"].endswith("equal: True")
    assert rows["final_test/lgb_model/K"]["measured"].endswith("equal: False")
    assert rows["final_test/dcn_model/K/model.pt: the tensors"]["measured"].startswith("1 of 1")


def test_the_reported_numbers_by_hand(tmp_path: Path) -> None:
    made(tmp_path)
    both_ticks(tmp_path, [0.5, 0.25])
    rows = found(tmp_path)
    dots = rows["prerank/{week}/table: seq_dot, every shard"]["measured"]
    assert dots.startswith("rows both hold with a value 9; values that differ 2; missing in one "
                           "tick only 1; correlation ")  # fmt: skip
    # The mean absolute value of the first tick over the nine rows: (5 x 0.5 + 4 x 0.25) / 9.
    assert f"mean absolute difference {0.125 / 3.5!r} of the mean; largest 0.125;" in dots
    assert dots.endswith("rows only the copy's tick holds 0, only the first 0")
    r5 = rows["search/{week}/r5_wals: score, every shard"]["measured"]
    assert "values that differ 0;" in r5 and r5.endswith("tick holds 1, only the first 0")
    assert rows["top12-lightgbm, every customer"]["measured"] == (
        "5 of 5 identical in order (1.0); 5 identical as sets (1.0); mean shared articles 2.0"
    )
    assert rows["top12-blend, every customer"]["measured"] == (
        "3 of 5 identical in order (0.6); 4 identical as sets (0.8); mean shared articles 1.8"
    )


def test_other_tensors_or_other_rows_of_the_update_fail(tmp_path: Path) -> None:
    made(tmp_path)
    both_ticks(tmp_path, [0.5, 0.3125], new_rows="11")
    rows = found(tmp_path)
    tensors = rows["chains/r12/T4: the tensors"]
    assert (tensors["passed"], tensors["measured"]) == (
        "no", "1 of 2 tensors equal; largest difference 0.0625")  # fmt: skip
    update = rows["chains/r12/T4: the update"]
    assert update["passed"] == "no" and "n_new 11 against 10" in update["measured"]


def test_the_part_runs_on_the_copy_with_the_setting_on(tmp_path: Path) -> None:
    made(tmp_path)
    both_ticks(tmp_path, [0.5, 0.25])
    with pytest.raises(ValueError, match="runs on the state s6m3-smoke2, not on s6m3-smoke"):
        repeat_of(ON, pipeline_state(tmp_path, FIRST))
    with pytest.raises(ValueError, match="deterministic setting, which is off"):
        repeat_of(replace(SETTINGS, r12_deterministic=False), pipeline_state(tmp_path, COPY))


def test_ticks_of_other_shards_are_refused(tmp_path: Path) -> None:
    made(tmp_path)
    write_shards_table(state_paths(tmp_path, FIRST_WORK), SHARDS, BASE)
    write_shards_table(state_paths(tmp_path, COPY_WORK), {"S01": (0, 1, 2, 3, 4)}, BASE)
    with pytest.raises(ValueError, match="the two ticks have other shards"):
        repeat_of(ON, pipeline_state(tmp_path, COPY))


def test_the_rows_of_one_shard_are_read_from_both_ticks(tmp_path: Path) -> None:
    both_ticks(tmp_path, [0.5, 0.25])
    states = bucket_root(tmp_path) / "states"
    repeat = Repeat(states / COPY_WORK, states / FIRST_WORK, "x", ("S01", "S02"), 2)
    mine, theirs = repeat.frames("search/{week}/r5_wals", "S01", ["query_id", "article_idx"])
    assert (mine.height, theirs.height) == (7, 6)
    assert mine.columns == ["query_id", "article_idx"]
