"""v2-s6-m5's smoke beside m3's, from the files in the bucket (hmrec.tick_v2.compare_smoke).

The states are made as the two milestones make them: guard opens m3's smoke's T4 tick and it is
published, the state is copied to s6m3-smoke2, the K tick runs on both; m5's smoke runs its own two
ticks. Every tick has five customers (0 .. 4) in two shards, S01 (0, 1, 2) and S02 (3, 4), with two
candidates each (articles 0 and 1), so ten scored rows and Top-2 lists. By hand:

    T4       m5's tick equals m3's
    K        C's one tensor differs by 0.5 in one place; customer 4's score of article 0 is 0.125
             higher (1 row of 10); customer 0's blend list has its two articles in the other order
             (in order 4 of 5, as sets 5 of 5, two shared articles each)
    repeat   m3's own repeat of K: C's tensor differs by 0.25; customer 3's score of article 1 is
             0.0625 higher (1 row of 10); every list is equal
"""

import shutil
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

import pytest
import torch
from test_tick_v2_compare_repeat import BASE, ORDERS, SHARDS, Rows, saved, scores
from tick_v2_example import (
    MANIFEST,
    SETTINGS,
    bucket_root,
    checkpoint_bytes,
    commit,
    pipeline_state,
    state_paths,
    tick_and_publish,
    top_frame,
    write_shards_table,
)

from hmrec.csv_records import append_rows
from hmrec.frozen_candidates.chains import CHAIN_COLUMNS
from hmrec.tick_v2.chain_weeks import says_week
from hmrec.tick_v2.compare import PARTS
from hmrec.tick_v2.compare_smoke import M3S_REPEAT, PART, smoke_rows, weeks_of
from hmrec.tick_v2.publish import record_checks
from hmrec.tick_v2.release import Check
from hmrec.tick_v2.settings import TickSettings

FIRST, COPY, OWN = "s6m3-smoke", "s6m3-smoke2", "s6m5-smoke"
T4_WORK, K_WORK = "-20200916-a1", "-20200923-a1"
ON: TickSettings = replace(SETTINGS, r12_deterministic=True)
SAME = {customer: (0, 1) for customer in range(5)}
EQUAL_LISTS = "5 of 5 identical in order (1.0); 5 identical as sets (1.0); mean shared articles 2.0"


@dataclass(frozen=True)
class Tick:
    """What one tick left, beside the values every tick here has.

    Attributes:
        week: The week it predicts.
        closed: The week its checkpoints were updated on.
        tensor: C's one tensor.
        dcn: (customer, article) -> a DCNv2 score that is not 0.5 (article 0) or 0.25 (article 1).
        blend: Customer -> the blend's Top-2.
        weight: Every weight of both chains' models.
        named: The week R12's file names itself ("" for the right one).
    """

    week: str
    closed: str
    tensor: tuple[float, ...] = (1.0, 2.0, 3.0)
    dcn: Rows = field(default_factory=dict)
    blend: Mapping[int, tuple[int, int]] = field(default_factory=lambda: SAME)
    weight: float = 0.5
    named: str = ""


T4_TICK, K_TICK = Tick("T4", "T3"), Tick("K", "T4")
OWN_K = replace(K_TICK, tensor=(1.0, 2.0, 3.5), dcn={(4, 0): 0.625}, blend={**SAME, 0: (1, 0)})
COPY_K = replace(K_TICK, tensor=(1.0, 2.0, 3.25), dcn={(3, 1): 0.3125})


def write_work(tmp_path: Path, work: str, tick: Tick) -> None:
    """What the comparison reads of one tick's work state."""
    paths = state_paths(tmp_path, work)
    root = paths.state_root
    shutil.rmtree(root / "final_test")  # the made-up release's own Top-K makes way for these lists
    write_shards_table(paths, SHARDS, BASE)
    for chain in ("r6", "r12"):
        named = tick.named if chain == "r12" and tick.named else tick.closed
        commit(root / "chains" / chain / tick.closed,
               {f"{tick.closed}.pt": checkpoint_bytes(chain, named, tick.weight)},
               {"week": tick.closed})  # fmt: skip
        row: dict[str, str] = {}
        row.update(dict.fromkeys(CHAIN_COLUMNS, ""))
        row.update(chain=chain, trained_week=tick.closed, parent_sha256="p" * 64, n_new="10",
                   n_replay="10")  # fmt: skip
        append_rows(root / "results" / f"chain_{chain}.csv", CHAIN_COLUMNS, [row])
    model = saved({"state_dict": {"w": torch.tensor(tick.tensor)}, "seed": 42})
    commit(root / f"final_test/dcn_model/{tick.week}", {"model.pt": model}, {"week": tick.week})
    lists = {"lightgbm": SAME, "blend": tick.blend}
    for shard, customers in SHARDS.items():
        commit(root / f"final_test/dcn_scores/{shard}",
               {"part-00000.parquet": scores(tick.dcn, "score", customers, {})},
               {"week": shard})  # fmt: skip
        for order in ORDERS:
            own = {customer: lists[order][customer] for customer in customers}
            commit(root / f"final_test/top12-{order}/{shard}",
                   {"part-00000.parquet": top_frame(own, BASE)}, {"week": shard})  # fmt: skip


def write_check(tmp_path: Path, release: str, week: str) -> None:
    """The release's row `chains`, as o8-publish writes it for two files that name `week`."""
    said = "; ".join(says_week(chain, week, week) for chain in ("r6", "r12"))
    record_checks(pipeline_state(tmp_path, OWN), release,
                  [Check("chains", True, f"{said}; problems: []")])  # fmt: skip


def made(tmp_path: Path, own_k: Tick = OWN_K) -> None:
    """m3's smoke, its copy and m5's smoke, as the module docstring describes them."""
    tick_and_publish(tmp_path, ON, FIRST)
    states = bucket_root(tmp_path) / "states"
    shutil.copytree(states / FIRST, states / COPY)
    for name in (FIRST, COPY, OWN, OWN):
        tick_and_publish(tmp_path, ON, name)
    for work, tick in {
        FIRST + T4_WORK: T4_TICK, FIRST + K_WORK: K_TICK, COPY + K_WORK: COPY_K,
        OWN + T4_WORK: T4_TICK, OWN + K_WORK: own_k,
    }.items():  # fmt: skip
        write_work(tmp_path, work, tick)
    write_check(tmp_path, "2020-09-16-a1", "T3")
    write_check(tmp_path, "2020-09-23-a1", "T4")


def found(tmp_path: Path) -> dict[tuple[str, str], dict[str, str]]:
    """The part's rows by (their name, what they compare)."""
    rows = smoke_rows(ON, MANIFEST, pipeline_state(tmp_path, OWN), ORDERS)
    assert {row["part"] for row in rows} == {PART} and PART in PARTS
    return {(row["row"], row["compared"]): row for row in rows}


def judged(rows: Mapping[tuple[str, str], Mapping[str, str]]) -> dict[str, str]:
    """What the rule rows compare -> their outcome."""
    return {compared: row["passed"] for (_, compared), row in rows.items()
            if row["passed"] != "reported"}  # fmt: skip


def test_the_rules_are_the_two_updates_and_the_week_of_every_file(tmp_path: Path) -> None:
    made(tmp_path)
    rows = found(tmp_path)
    own = ": the week the file names"
    assert judged(rows) == {
        "chains/r12/T4: the update": "yes", "chains/r12/T4: the tensors": "yes",
        "chains/r6/T4: the update": "yes", "chains/r6/T4: the tensors": "yes",
        f"chains/r12/T3{own}": "yes", f"chains/r6/T3{own}": "yes",
        f"chains/r12/T4{own}": "yes", f"chains/r6/T4{own}": "yes",
    }  # fmt: skip
    tensors = rows["r12", "chains/r12/T4: the tensors"]
    assert tensors["measured"] == "2 of 2 tensors equal; largest difference 0.0"
    assert tensors["against"] == f"states/{FIRST}{K_WORK}"
    week = rows["own_week", f"chains/r12/T3{own}"]
    assert week["measured"].startswith("with torch: r12's file names T3, expected T3; the check: ")
    assert week["against"] == "the check chains of 2020-09-16-a1"


def test_the_reported_numbers_by_hand(tmp_path: Path) -> None:
    made(tmp_path)
    rows = {key: row["measured"] for key, row in found(tmp_path).items()}
    model, dcn = "C: the tensors", "DCNv2's scores, every shard"
    blend, trees = "top12-blend, every customer", "top12-lightgbm, every customer"
    assert rows["T4", model] == "1 of 1 tensors equal; largest difference 0.0"
    assert rows["K", model] == "0 of 1 tensors equal; largest difference 0.5"
    assert rows[M3S_REPEAT, model] == "0 of 1 tensors equal; largest difference 0.25"
    said = "keys equal; largest score difference {}; share of rows above 1e-5: {}"
    assert rows["T4", dcn] == said.format(0.0, 0.0)
    assert rows["K", dcn] == said.format(0.125, 0.1)
    assert rows[M3S_REPEAT, dcn] == said.format(0.0625, 0.1)
    for name in ("T4", "K", M3S_REPEAT):
        assert rows[name, trees] == EQUAL_LISTS
    assert rows["T4", blend] == rows[M3S_REPEAT, blend] == EQUAL_LISTS
    assert rows["K", blend] == (
        "4 of 5 identical in order (0.8); 5 identical as sets (1.0); mean shared articles 2.0"
    )


def test_other_tensors_fail(tmp_path: Path) -> None:
    made(tmp_path, replace(OWN_K, weight=0.75))
    rows = judged(found(tmp_path))
    assert [name for name, passed in rows.items() if passed == "no"] == [
        "chains/r12/T4: the tensors", "chains/r6/T4: the tensors"]  # fmt: skip


def test_a_file_that_names_another_week_fails_whatever_the_check_says(tmp_path: Path) -> None:
    made(tmp_path, replace(OWN_K, named="T3"))
    rows = found(tmp_path)
    assert [name for name, passed in judged(rows).items() if passed == "no"] == [
        "chains/r12/T4: the week the file names"]  # fmt: skip
    row = rows["own_week", "chains/r12/T4: the week the file names"]
    assert row["measured"].startswith("with torch: r12's file names T3, expected T4; the check: ")


def test_a_check_that_does_not_name_the_week_fails(tmp_path: Path) -> None:
    made(tmp_path)
    table = pipeline_state(tmp_path, OWN).results / "release_checks.csv"
    # What m3's check said of every release.
    table.write_text(
        "release,check,passed,detail\n"
        "2020-09-16-a1,chains,True,problems: []\n2020-09-23-a1,chains,True,problems: []\n",
        encoding="utf-8",
    )
    rows = judged(found(tmp_path))
    assert sum(passed == "no" for passed in rows.values()) == 4


def test_the_part_runs_on_m5s_smoke_with_the_setting_on(tmp_path: Path) -> None:
    made(tmp_path)
    with pytest.raises(ValueError, match="runs on the state s6m5-smoke, not on s6m3-smoke"):
        weeks_of(ON, pipeline_state(tmp_path, FIRST))
    with pytest.raises(ValueError, match="deterministic setting, which is off"):
        weeks_of(replace(SETTINGS, r12_deterministic=False), pipeline_state(tmp_path, OWN))


def test_ticks_of_other_shards_are_refused(tmp_path: Path) -> None:
    made(tmp_path)
    table = state_paths(tmp_path, OWN + K_WORK).state_root / "results" / "shards.csv"
    table.unlink()
    write_shards_table(state_paths(tmp_path, OWN + K_WORK), {"S01": (0, 1, 2, 3, 4)}, BASE)
    with pytest.raises(ValueError, match="K: the two ticks have other shards"):
        weeks_of(ON, pipeline_state(tmp_path, OWN))
