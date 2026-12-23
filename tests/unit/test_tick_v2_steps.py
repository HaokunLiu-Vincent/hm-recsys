"""The steps a task runs and the setting R12's update is given (v2-s6-m3; docs/mlops_v2.md §4.2).

hmrec.tick_v2.job_tasks lists o5-shard's steps kind by kind; hmrec.tick_v2.job runs each in its own
process and knows the kinds by SHARD_KINDS. The chain's update itself is replaced by a recorder.
"""

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from tick_v2_example import checkpoint_bytes, commit

from hmrec.frozen_candidates.lock import load_recall_lock
from hmrec.paths import get_paths
from hmrec.tick_v2 import job_tasks, steps_torch
from hmrec.tick_v2.job import SHARD_KINDS
from hmrec.tick_v2.shards import TABLE_STEPS, shard_candidate_steps

LOCK = load_recall_lock(get_paths().recall_lock_file)


def view_of(tmp_path: Path, weeks: tuple[str, ...] = ()) -> Any:
    """What the two functions read of the K tick's view."""
    chains = {name: SimpleNamespace(update_weeks=("T4",), start=f"prev/chains/{name}/T3/T3.pt")
              for name in ("r6", "r12")}  # fmt: skip
    settings = SimpleNamespace(chains=chains, weeks_with_samples=lambda: ("T1", "T2", "T3"),
                               windows={"K": ("T1", "T2", "T3", "T4")})  # fmt: skip
    previous = SimpleNamespace(state_root=tmp_path / "previous")
    return SimpleNamespace(
        tick=SimpleNamespace(week="K"),
        settings=settings,
        state=lambda name: {"prev": previous}[name],
        paths=SimpleNamespace(state_root=tmp_path),
        manifest=SimpleNamespace(names=weeks),
        m0=SimpleNamespace(stage3=SimpleNamespace(lock=LOCK)),
    )


@pytest.mark.parametrize("deterministic", [True, False])
def test_a_chains_update_is_given_the_configs_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, deterministic: bool
) -> None:
    calls: list[tuple[str, str, bool]] = []
    monkeypatch.setattr(
        steps_torch,
        "run_t_chain",
        lambda view, run_id, chain, setting: calls.append((run_id, chain, setting)),
    )
    # The parent and the new checkpoint, each naming its own week (hmrec.tick_v2.chain_weeks).
    commit(tmp_path / "previous" / "chains" / "r12" / "T3",
           {"T3.pt": checkpoint_bytes("r12", "T3")}, {"week": "T3"})  # fmt: skip
    commit(tmp_path / "chains" / "r12" / "T4", {"T4.pt": checkpoint_bytes("r12", "T4")},
           {"week": "T4"})  # fmt: skip
    context = SimpleNamespace(
        settings=SimpleNamespace(r12_deterministic=deterministic), bucket_root=tmp_path
    )
    files, fields = job_tasks.chain(
        cast(Any, context), view_of(tmp_path), "r12", cast(Any, SimpleNamespace(first=False))
    )
    assert calls == [("c4-chain-r12", "r12", deterministic)]
    assert fields["checkpoint"] == "T4.pt" and [file.key for file in files] == [
        "chains/r12/T4/T4.pt", "chains/r12/T4.json"]  # fmt: skip


def test_a_shards_steps_in_both_modes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The histograms come after the table they count, before the panel is cut from it.
    full = job_tasks.shard_steps(view_of(tmp_path), "S01")
    assert [kind for kind, _ in full] == list(SHARD_KINDS)
    steps = dict(full)
    assert steps["candidates"] == shard_candidate_steps(LOCK)
    assert steps["week"] == list(TABLE_STEPS) and "samples" not in steps["week"]
    assert steps["histograms"] == ["histograms"]
    # Buyers mode: a week of the manifest, as stage 5 ran it; T4 takes no samples when it opens.
    monkeypatch.setattr(job_tasks, "frozen_view", lambda *_: SimpleNamespace(lock=LOCK))
    monkeypatch.setattr(job_tasks, "trained_week", lambda *_: "T3")
    for week, samples in (("T4", False), ("T3", True)):
        buyers = job_tasks.shard_steps(view_of(tmp_path, ("T3", "T4")), week)
        assert [kind for kind, _ in buyers] == list(SHARD_KINDS)
        assert ("samples" in dict(buyers)["week"]) is samples
