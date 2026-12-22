"""The exact check of docs/mlops_v2.md §7 (hmrec.tick_v2.check7; v2-s6-m2).

The smoke's first check built T4's samples on a view of the T4 tick's inputs (every row before T4's
anchor), found no purchase of T4 and stopped: the samples need the K tick's inputs. The check's
steps are replaced by recorders here; the test checks which inputs each part is given, and that the
check is judged by its corrected rule under its own name (v2-s6-m3; hmrec.tick_v2.compare_check7).
"""

from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from hmrec.tick_v2 import check7


def test_the_week_reads_the_t4_ticks_inputs_and_the_samples_the_k_ticks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    t4 = SimpleNamespace(work_root=tmp_path / "states" / "s6m2-smoke-20200916-a1")
    k = SimpleNamespace(work_root=tmp_path / "states" / "s6m2-smoke-20200923-a1")
    calls: list[tuple[str, Any]] = []

    def fake_view(context: Any, plan: Any, inputs_root: Path) -> tuple[Any, Path]:
        view = SimpleNamespace(
            inputs_of=inputs_root,
            run_id="r",
            manifest=SimpleNamespace(),
            paths=SimpleNamespace(state_root=tmp_path / "check"),
        )
        return view, tmp_path / "local"

    monkeypatch.setattr(check7, "replay_attempt", lambda s, st, i: (t4, k)[i])
    monkeypatch.setattr(check7, "check_plan", lambda context: SimpleNamespace())
    monkeypatch.setattr(check7, "check_view", fake_view)
    monkeypatch.setattr(
        check7,
        "place_check_inputs",
        lambda view, key, frozen: calls.append(("place", view.inputs_of)),
    )
    monkeypatch.setattr(check7, "environment_for_steps", lambda *args: {})
    monkeypatch.setattr(check7, "encode_plan", lambda plan: "p")
    monkeypatch.setattr(check7, "check_steps", lambda view: [("candidates", ["queries"])])
    monkeypatch.setattr(check7, "run_steps_in_processes", lambda *args: True)
    monkeypatch.setattr(check7, "tick_manifest", lambda settings, manifest, week: "view of K")
    monkeypatch.setattr(
        check7, "check_samples", lambda view, target: calls.append(("samples", view.inputs_of))
    )
    corrected = [{"part": "full-check7", "row": "2", "passed": "yes"}]
    monkeypatch.setattr(
        check7,
        "full_check7_rows",
        lambda settings, state, acceptance: calls.append(("judge", state)) or corrected,
    )
    anchors = (date(2020, 9, 16), date(2020, 9, 23))
    settings = SimpleNamespace(
        replay_anchors=anchors, week_at=lambda anchor: SimpleNamespace(name="K")
    )
    context = SimpleNamespace(
        settings=settings, state="the state", bucket_root=tmp_path, state_name="s6m2-smoke"
    )
    acceptance = SimpleNamespace(raw={"frozen_t4_queries": {"state": "s", "file": "f"}})
    rows = check7.run_check7(cast(Any, context), cast(Any, acceptance), tmp_path / "v2_tick.py")
    # The week is built and its samples drawn before anything is judged.
    assert calls == [("place", t4.work_root), ("samples", k.work_root), ("judge", "the state")]
    assert rows == [{"part": "check7", "row": "2", "passed": "yes"}]
    assert list(rows[0]) == ["part", "row", "passed"]  # the table's column order is kept
