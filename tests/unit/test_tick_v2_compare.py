"""The comparisons of m1's acceptance (v2-s6-m1; docs/mlops_v2.md §14.1; hmrec.tick_v2.compare).

Folders committed by stage 2-5's commit_folder: a folder equal by sha256 passes; a parquet part
that differs only in a float-sum column within the tolerance passes, outside it or in another
column fails; a model file that differs fails. The structure rule, on the rows and failed records
task.run_unit writes: every unit done once and only skipped after that, a failure injected. The
step tables are written with their writers' headers by append_row. The sums: within the tolerance
against the record, the same count.
"""

from pathlib import Path

import numpy as np
import polars as pl
import pytest
from tick_v2_example import IDENTITY, RUNTIME, SETTINGS, finish_unit, pipeline_state

from hmrec.csv_records import append_row
from hmrec.paths import get_paths
from hmrec.r6_search.records import commit_folder
from hmrec.tick_v2.compare import (
    NO,
    REPORTED,
    YES,
    acceptance_row,
    compare_folders,
    compare_frames,
    dot_agreement,
    load_acceptance,
    ordered_lists_share,
    step_outcome,
    structure_outcome,
    sum_outcome,
    write_acceptance,
)
from hmrec.tick_v2.guard import decide
from hmrec.tick_v2.layout import PipelineState
from hmrec.tick_v2.records import DONE, FileEntry, read_json, task_rows, write_task_row
from hmrec.tick_v2.task import InjectedFailure, UnitContext, inject_after, run_unit

FLOAT = ("item_price_mean_4w",)


def part(prices: list[float], articles: list[int]) -> pl.DataFrame:
    """A made-up part: two queries' rows with one float-sum column."""
    return pl.DataFrame({"query_id": [1, 1, 2], "article_idx": articles,
                         "item_price_mean_4w": prices})  # fmt: skip


def committed(root: Path, name: str, files: dict[str, object]) -> Path:
    """A committed folder with its record (stage 5's commit_folder)."""
    staged = root / "staging" / name
    staged.mkdir(parents=True)
    for file_name, content in files.items():
        if isinstance(content, pl.DataFrame):
            content.write_parquet(staged / file_name)
        else:
            (staged / file_name).write_text(str(content), encoding="utf-8")
    target = root / "state" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    commit_folder(staged, target, {})
    return target


def test_frames_are_exact_but_for_the_float_sums_within_the_tolerance() -> None:
    record = part([1.0, 2.0, float("nan")], [5, 6, 7])
    assert compare_frames(part([1.0, 2.0, float("nan")], [5, 6, 7]), record, FLOAT, 1e-6).passed
    within = compare_frames(part([1.0 + 1e-9, 2.0, float("nan")], [5, 6, 7]), record, FLOAT, 1e-6)
    assert within.passed and "not bit-equal 1" in within.measured
    assert not compare_frames(part([1.1, 2.0, float("nan")], [5, 6, 7]), record, FLOAT, 1e-6).passed
    assert not compare_frames(part([1.0, 2.0, 3.0], [5, 6, 7]), record, FLOAT, 1e-6).passed
    assert not compare_frames(part([1.0, 2.0, float("nan")], [5, 6, 8]), record, FLOAT, 1e-6).passed


def test_folders_by_sha256_then_by_rows_and_a_model_must_be_equal(tmp_path: Path) -> None:
    mine = committed(tmp_path / "a", "x", {"part-0.parquet": part([1.0, 2.0, 3.0], [5, 6, 7])})
    same = committed(tmp_path / "b", "x", {"part-0.parquet": part([1.0, 2.0, 3.0], [5, 6, 7])})
    near = committed(
        tmp_path / "c", "x", {"part-0.parquet": part([1.0, 2.0, 3.0 + 1e-9], [5, 6, 7])}
    )
    assert compare_folders(mine, same, FLOAT, 1e-6).measured == "1 files, every sha256 equal"
    assert compare_folders(mine, near, FLOAT, 1e-6).passed
    model_a = committed(tmp_path / "d", "m", {"model.txt": "tree 1"})
    model_b = committed(tmp_path / "e", "m", {"model.txt": "tree 2"})
    assert not compare_folders(model_a, model_b, FLOAT, 1e-6).passed
    with pytest.raises(FileNotFoundError):
        compare_folders(mine, tmp_path / "missing", FLOAT, 1e-6)


def test_the_structure_rule(tmp_path: Path) -> None:
    state = pipeline_state(tmp_path, "s6m1-rehearsal")
    plan = decide(SETTINGS, "s6m1-rehearsal", state, IDENTITY)
    # Run 1: c1-ingest is done; o5-shard-t4 fails on purpose after its step "week".
    finish_unit(state, plan, "c1-ingest")
    failing = UnitContext(state, plan, IDENTITY, "o5-shard-t4", "o5-shard-t4-n000000", RUNTIME,
                          "o5-shard:week")  # fmt: skip

    def work() -> tuple[list[FileEntry], dict[str, object]]:
        inject_after(failing, "o5-shard", "week")
        return [], {}

    with pytest.raises(InjectedFailure):
        run_unit(failing, work, lambda: 0.0)
    # Run 2 resumes: c1-ingest is skipped, o5-shard-t4 is done.
    assert finish_unit(state, plan, "c1-ingest") == "skipped"
    assert finish_unit(state, plan, "o5-shard-t4") == DONE
    resumed = task_rows(state.results)
    assert [(row["unit"], row["status"]) for row in resumed] == [
        ("c1-ingest", "done"), ("c1-ingest", "skipped"), ("o5-shard-t4", "failed"),
        ("o5-shard-t4", "done")]  # fmt: skip
    assert plan.anchor is not None
    failed = sorted((state.attempt_dir(plan.anchor, 1) / ".failed").glob("*.json"))
    injected = [read_json(path) for path in failed]
    assert [record["unit"] for record in injected] == ["o5-shard-t4"] and injected[0]["injected"]
    assert structure_outcome(resumed, injected).passed
    assert not structure_outcome(resumed, []).passed  # no failure injected
    # A unit computed again: a second "done" row of c1-ingest (its record existed: never so).
    write_task_row(state.results, {**resumed[0], "run": "3"}, "c1-ingest-n999999")
    assert not structure_outcome(task_rows(state.results), injected).passed
    assert not structure_outcome(resumed[:1], injected).passed  # nothing failed


def test_each_step_of_o5_recorded_once(tmp_path: Path) -> None:
    # The tables' real headers (stage 2-5's writers): run_id and step among many more columns.
    # A fixture with only the two columns hid the first T4 comparison's stop (v2-s6-m1).
    from hmrec.frozen_candidates.week import GENERATION_COLUMNS as FROZEN_COLUMNS  # noqa: PLC0415
    from hmrec.preranking.week import GENERATION_COLUMNS as PRERANK_COLUMNS  # noqa: PLC0415

    results = tmp_path / "results"
    tables = (("frozen_generation", FROZEN_COLUMNS, ["r1", "r2"]),
              ("prerank_generation", PRERANK_COLUMNS, ["table"]))  # fmt: skip
    for table, columns, steps in tables:
        for step in steps:
            row = {column: "x" for column in columns} | {"run_id": "run-1", "step": step}
            append_row(results / f"{table}_T4.csv", columns, row)
    assert step_outcome(tmp_path, "T4").passed
    extra = {column: "x" for column in PRERANK_COLUMNS} | {"run_id": "run-2", "step": "table"}
    append_row(results / "prerank_generation_T4.csv", PRERANK_COLUMNS, extra)
    assert not step_outcome(tmp_path, "T4").passed


def test_a_step_table_without_the_step_column_is_refused(tmp_path: Path) -> None:
    results = tmp_path / "results"
    results.mkdir()
    (results / "frozen_generation_T4.csv").write_text("run_id,fold\nrun-1,T4\n", encoding="utf-8")
    with pytest.raises(ValueError, match="without"):
        step_outcome(tmp_path, "T4")


def test_a_sum_within_the_tolerance_and_the_same_count() -> None:
    record = {"count": "68984", "total": "3063.518943589679"}
    assert sum_outcome({"count": "68984.0", "total": "3063.5189435896"}, record, 1e-9).passed
    assert sum_outcome({"count": "68984", "total": "3063.52"}, record, 1e-5).passed
    assert not sum_outcome({"count": "68984", "total": "3063.52"}, record, 1e-9).passed
    assert not sum_outcome({"count": "68983", "total": "3063.518943589679"}, record, 1e-5).passed


def test_dots_lists_and_the_table_written_once(tmp_path: Path) -> None:
    first = np.array([1.0, 2.0, np.nan, 4.0], dtype=np.float32)
    correlation, mean_gap, largest = dot_agreement(first, first + np.float32(0.001))
    assert correlation > 0.999 and mean_gap == pytest.approx(0.001 / (7 / 3), rel=1e-3)
    with pytest.raises(ValueError, match="missing pairs"):
        dot_agreement(first, np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))
    a = pl.DataFrame({"query_id": [1, 1, 2, 2], "article_idx": [5, 6, 7, 8], "rank": [1, 2, 1, 2]})
    b = pl.DataFrame({"query_id": [1, 1, 2, 2], "article_idx": [5, 6, 8, 7], "rank": [1, 2, 1, 2]})
    assert ordered_lists_share(a, b, "rank") == 0.5
    state = PipelineState(tmp_path / "states" / "s6m1-rehearsal")
    rows = [acceptance_row("t4", "1", ("x", "y"), "exact", "a value"),
            acceptance_row("t4", "6", ("x", "y"), "rule", structure_outcome([], []))]  # fmt: skip
    assert [row["passed"] for row in rows] == [REPORTED, NO]
    assert write_acceptance(state, "t4", rows) == 1
    with pytest.raises(FileExistsError):
        write_acceptance(state, "t4", rows)
    assert YES == "yes"


def test_the_configs_acceptance_names_every_row() -> None:
    acceptance = load_acceptance(get_paths().tick_config_file)
    assert acceptance.gpu_orders == ("blend", "dcnv2")
    assert acceptance.other_orders == ("lightgbm", "prerank", "rrf")
    assert ("final_test/top12-lightgbm-alone/T4", "final_test/top12-lightgbm/T4") in (
        acceptance.same_as
    )
    assert acceptance.chain_rules["r6"].min_correlation == 0.999
    assert len(acceptance.t4_folders) == 15
