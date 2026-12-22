"""Tests for hmrec.tracking.v2_ticks: v2's ticks of stage 6 in the local MLflow view.

The input is a COPY of m1's real records (tracking_v2_example.py): the five attempts of the
rehearsal state s6m1-rehearsal. Every expected value below is read off those files, named where it
is used.

MLflow is in the dependency group "tracking": building and checking the runs is tested
everywhere, writing to a real store only where MLflow is installed (`make test-tools`), as in
test_tracking_store.py.
"""

from pathlib import Path

import pytest
from tracking_example import as_logged
from tracking_v2_example import (
    REPO,
    STATE,
    STATE_KEY,
    empty_project,
    project_with_records,
    state_copy,
)

from hmrec.config import load_versioning_config
from hmrec.data.folds import load_fold_manifest
from hmrec.locks import load_ranker_lock
from hmrec.paths import get_paths
from hmrec.tick_v2 import guard, layout, publish, tries
from hmrec.tick_v2 import records as tick_records
from hmrec.tracking import v2_ticks
from hmrec.tracking.check import check_logged_runs
from hmrec.tracking.records import PIPELINE_RUN, MetricSource, TrackedRun
from hmrec.tracking.store import (
    load_mlflow,
    mlflow_is_installed,
    open_client,
    read_experiment_runs,
    sync_runs,
)
from hmrec.tracking.v2_ticks import (
    V2_TICKS_EXPERIMENT,
    check_tick_tags,
    pipeline_states,
    tag_text,
    v2_tick_runs,
)
from hmrec.tracking.view import view_runs

T4_A1, T4_A2, T4_A3 = (f"v2-tick/{STATE}/2020-09-16-a{n}" for n in (1, 2, 3))
K_A1, K_A2 = (f"v2-tick/{STATE}/2020-09-23-a{n}" for n in (1, 2))
# The pipeline runs of attempt 3 of T4's tick (results/ticks.csv): the first ran until the
# injected failure of o5-shard-t4, the second resumed it and published.
FIRST_RUN, RESUMED_RUN = "9132668443596685312", "6679895496540028928"
TASKS = f"results/v2_s6_m1/state_records/{STATE}/results/tasks"


def _runs_by_id(paths_root: Path) -> dict[str, TrackedRun]:
    """The view's runs of the copied records, by record id."""
    paths = project_with_records(paths_root)
    return {run.record_id: run for run in v2_tick_runs(paths)}


def _values(run: TrackedRun) -> dict[str, float]:
    """Metric key -> value of a run."""
    return {metric.key: metric.value for metric in run.metrics}


def test_without_copied_records_the_view_has_no_v2_tick(tmp_path: Path) -> None:
    # A clone of a branch before m1's records were committed, or a project with none.
    paths = empty_project(tmp_path)
    assert pipeline_states(paths) == []
    assert v2_tick_runs(paths) == []


def test_the_pipeline_states_are_the_tick_configs(tmp_path: Path) -> None:
    paths = project_with_records(tmp_path)
    states = pipeline_states(paths)
    # configs/v2/tick.yaml names the rehearsal state with milestone v2-s6-m1; m2's states are not
    # copied here. The two work states beside it (s6m1-rehearsal-20200916-a3, ...-20200923-a2)
    # are copied too, and are not pipeline states.
    assert [(state.name, state.key) for state in states] == [(STATE, STATE_KEY)]
    assert states[0].folder == state_copy(paths)


def test_every_attempt_of_a_tick_is_one_run(tmp_path: Path) -> None:
    runs = _runs_by_id(tmp_path)
    assert list(runs) == [T4_A1, T4_A2, T4_A3, K_A1, K_A2]
    assert all(run.experiment == V2_TICKS_EXPERIMENT for run in runs.values())
    assert all(run.record_kind == PIPELINE_RUN for run in runs.values())
    # weeks/2020-09-16/a3/attempt.json and weeks/2020-09-23/a2/attempt.json.
    assert runs[T4_A3].params == {
        "state": STATE,
        "anchor": "2020-09-16",
        "week": "T4",
        "attempt": "3",
        "kind": "open",
        "mode": "buyers",
    }
    assert runs[K_A2].params["kind"] == "close-only"
    assert runs[K_A2].params["week"] == "K"
    outcomes = [run.tags["hmrec.outcome"] for run in runs.values()]
    assert outcomes == ["superseded", "superseded", "released", "superseded", "no release"]
    a3 = runs[T4_A3].tags
    assert a3["hmrec.git_commit"] == "c68bf58aa08363169b32e747586a8002b49762fb"
    assert a3["hmrec.pipeline_digest"].startswith("sha256:1451620b")
    assert a3["hmrec.gpu_digest"].startswith("sha256:b98738053b")
    assert a3["hmrec.work_state"] == "states/s6m1-rehearsal-20200916-a3"
    assert a3["hmrec.state_key"] == STATE_KEY


def test_each_try_of_a_unit_is_a_metric_read_from_its_row(tmp_path: Path) -> None:
    runs = _runs_by_id(tmp_path)
    a3 = _values(runs[T4_A3])
    # 12 units done, one failed try (the injected failure), 9 tries skipped by the resumed run.
    assert len(a3) == 22
    assert sum(".skipped." in key for key in a3) == 9
    # results/tasks/2020-09-16-a3.o3-lgb-3229397540633837568.done.csv: seconds 514.4.
    assert a3["task.o3-lgb.seconds"] == 514.4
    # The failed try and the try that finished the unit are two metrics.
    assert a3[f"task.o5-shard-t4.failed.{FIRST_RUN}.seconds"] == 374.2
    assert a3["task.o5-shard-t4.seconds"] == 397.9
    assert a3[f"task.c1-ingest.skipped.{RESUMED_RUN}.seconds"] == 0.0
    failed = next(metric for metric in runs[T4_A3].metrics if ".failed." in metric.key)
    assert failed.source == MetricSource(
        f"{TASKS}/2020-09-16-a3.o5-shard-t4-6095938703455158272.failed.csv",
        "",
        (
            ("anchor", "2020-09-16"),
            ("attempt", "3"),
            ("unit", "o5-shard-t4"),
            ("status", "failed"),
            ("run", FIRST_RUN),
        ),
        "seconds",
    )
    unit_tag = runs[T4_A3].tags["hmrec.task.o5-shard-t4"]
    assert unit_tag.startswith(f"failed in run {FIRST_RUN} at 2026-12-18T09:28:38+00:00")
    assert "(InjectedFailure); done in run" in unit_tag
    # Attempt 2's rows are in the old results/tasks.csv (one table for all tasks, before c68bf58).
    a2 = runs[T4_A2]
    assert _values(a2) == {
        "task.c1-ingest.seconds": 60.2,
        "task.c2-evaluate.seconds": 0.0,
        "task.c3-samples.seconds": 0.0,
        "task.c4-chain-r12.seconds": 45.2,
    }
    assert {metric.source.file for metric in a2.metrics} == {
        f"results/v2_s6_m1/state_records/{STATE}/results/tasks.csv"
    }
    # Attempt 1 failed before any task recorded a row.
    assert runs[T4_A1].metrics == ()


def test_a_killed_try_is_in_its_units_tag_and_has_a_metric_if_it_recorded_its_seconds(
    tmp_path: Path,
) -> None:
    # v2-s6-m3: guard records a try the platform stopped; how long it ran is not known. No copied
    # state has one yet, so the row is written here by the writers guard uses.
    paths = project_with_records(tmp_path)
    start = {"anchor": "2020-09-16", "attempt": 3, "unit": "c3-samples", "run": FIRST_RUN,
             "git_commit": "0" * 40}  # fmt: skip
    detail = tries.KILLED_DETAIL.format(run=RESUMED_RUN)
    row = tries.row_of(start, tick_records.KILLED, "", detail)
    before = {run.record_id: run for run in v2_tick_runs(paths)}[T4_A3]
    tick_records.write_task_row(state_copy(paths) / "results", row, "c3-samples-7")
    after = {run.record_id: run for run in v2_tick_runs(paths)}[T4_A3]
    assert _values(after) == _values(before)  # no metric: a missing number is not 0 seconds
    tag = after.tags["hmrec.task.c3-samples"]
    assert f"killed in run {FIRST_RUN} at " in tag and f"({detail})" in tag
    assert tag.startswith("done in run")  # the try that finished the unit in this attempt
    # A try that could write its own end on SIGTERM recorded its seconds.
    stopped = tries.row_of(start, tick_records.KILLED, "175.2", "SIGTERM")
    tick_records.write_task_row(state_copy(paths) / "results", stopped, "c3-samples-8")
    values = _values({run.record_id: run for run in v2_tick_runs(paths)}[T4_A3])
    assert values[f"task.c3-samples.killed.{FIRST_RUN}.seconds"] == 175.2


def test_how_an_attempt_ended_is_in_its_tags(tmp_path: Path) -> None:
    runs = _runs_by_id(tmp_path)
    a2 = runs[T4_A2].tags
    # weeks/2020-09-16/a2/superseded.json.
    assert a2["hmrec.superseded"] == "true"
    assert a2["hmrec.superseded_reason"].endswith("stale file handle; fixed in c68bf58")
    assert a2["hmrec.superseded_by_commit"] == "c68bf58aa08363169b32e747586a8002b49762fb"
    assert a2["hmrec.superseded_finished_units"] == (
        "c1-ingest, c2-evaluate, c3-samples, c4-chain-r12, c4-chain-r6"
    )
    assert runs[K_A1].tags["hmrec.task.c2-evaluate"].endswith("(KeyError)")
    a3 = runs[T4_A3].tags
    assert (a3["hmrec.superseded"], a3["hmrec.refused"]) == ("false", "false")
    # The release of attempt 3 (releases/2020-09-16-a3/manifest.json) and its ten checks.
    assert a3["hmrec.release"] == "2020-09-16-a3"
    assert a3["hmrec.release_manifest"] == f"{STATE_KEY}/releases/2020-09-16-a3/manifest.json"
    assert (a3["hmrec.release_state"], a3["hmrec.ranker_served"]) == ("rehearsal", "blend")
    assert a3["hmrec.release_checks_passed"] == "10 of 10"
    assert a3["hmrec.release_check.shards"] == "True: 68984 queries of 68984 in the list"
    # guard's decision in each of the attempt's two pipeline runs (results/ticks.csv).
    assert a3[f"hmrec.guard.{FIRST_RUN}"] == "2026-12-18T09:05:37+00:00: open attempt 3"
    assert a3[f"hmrec.guard.{RESUMED_RUN}"] == "2026-12-18T09:37:24+00:00: open attempt 3"
    # A close-only tick publishes nothing.
    assert "hmrec.release" not in runs[K_A2].tags


def test_the_metrics_equal_their_sources_and_a_changed_row_is_found(tmp_path: Path) -> None:
    paths = project_with_records(tmp_path)
    runs = v2_tick_runs(paths)
    logged = [as_logged(run) for run in runs]
    result = check_logged_runs(logged, runs, tmp_path)
    assert result.problems == () and result.n_metrics == 22 + 4 + 5 + 5
    assert check_tick_tags(logged, runs) == []
    # The check reads the row again from the file: a value that changed there is found.
    row_file = (
        state_copy(paths)
        / "results"
        / "tasks"
        / "2020-09-16-a3.o3-lgb-3229397540633837568.done.csv"
    )
    row_file.write_text(row_file.read_text().replace(",514.4,", ",600.0,"), encoding="utf-8")
    problems = check_logged_runs(logged, runs, tmp_path).problems
    assert problems == (
        f"{V2_TICKS_EXPERIMENT} / {T4_A3} / task.o3-lgb.seconds: MLflow has 514.4, "
        "the source has 600.0",
    )


def test_a_run_logged_while_its_attempt_was_open_is_found_by_its_tags(tmp_path: Path) -> None:
    paths = project_with_records(tmp_path)
    superseded = state_copy(paths) / "weeks" / "2020-09-23" / "a1" / "superseded.json"
    text = superseded.read_text(encoding="utf-8")
    # The records as they were before K's attempt 1 was superseded, synced then.
    superseded.unlink()
    logged = [as_logged(run) for run in v2_tick_runs(paths)]
    superseded.write_text(text, encoding="utf-8")
    runs = v2_tick_runs(paths)
    problems = check_tick_tags(logged, runs)
    assert len(problems) == 7
    assert all(problem.startswith(f"{V2_TICKS_EXPERIMENT} / {K_A1}: tag ") for problem in problems)
    assert any("hmrec.outcome is 'no release' in the store and 'superseded'" in p for p in problems)
    assert all("rebuild the store" in problem for problem in problems)


def test_a_row_of_an_attempt_that_was_not_downloaded_is_refused(tmp_path: Path) -> None:
    paths = project_with_records(tmp_path)
    (state_copy(paths) / "weeks" / "2020-09-23" / "a2" / "attempt.json").unlink()
    with pytest.raises(ValueError, match="not in the downloaded records"):
        v2_tick_runs(paths)


def test_a_long_text_is_cut_and_says_so() -> None:
    assert tag_text("short") == "short"
    cut = tag_text("x" * 10_000)
    assert len(cut) == v2_ticks.MAX_TAG_TEXT
    assert cut.endswith("(cut: 10000 characters; the whole text is in the downloaded records)")


def test_the_layout_names_are_the_ticks() -> None:
    # hmrec.tick_v2 is imported by nothing but its script, so the view writes the names again.
    assert (v2_ticks.WEEKS_DIR, v2_ticks.ATTEMPT_FILE) == (layout.WEEKS_DIR, layout.ATTEMPT_FILE)
    assert (v2_ticks.RELEASES_DIR, v2_ticks.MANIFEST_FILE) == (
        layout.RELEASES_DIR,
        layout.MANIFEST_FILE,
    )
    assert (v2_ticks.POINTER_DIR, v2_ticks.POINTER_FILE) == (
        layout.POINTER_DIR,
        layout.POINTER_FILE,
    )
    assert v2_ticks.RESULTS_DIR == layout.RESULTS_DIR
    assert (v2_ticks.SUPERSEDED_FILE, v2_ticks.REFUSED_FILE, v2_ticks.WITHDRAWN_FILE) == (
        guard.SUPERSEDED_FILE,
        guard.REFUSED_FILE,
        guard.WITHDRAWN_FILE,
    )
    assert v2_ticks.TICKS_TABLE == tick_records.TICKS_TABLE
    assert v2_ticks.TASK_ROWS_DIR == tick_records.TASK_ROWS_DIR
    assert v2_ticks.LEGACY_TASKS_TABLE == tick_records.TASKS_TABLE
    assert (v2_ticks.DONE, v2_ticks.SKIPPED, v2_ticks.FAILED, v2_ticks.KILLED) == (
        tick_records.DONE,
        tick_records.SKIPPED,
        tick_records.FAILED,
        tick_records.KILLED,
    )
    assert set(v2_ticks.TRY_WHERE_COLUMNS) <= set(tick_records.TASK_COLUMNS)
    assert v2_ticks.RELEASE_CHECKS_TABLE == publish.RELEASE_CHECKS_TABLE


def test_the_view_of_this_repository_holds_m1s_attempts() -> None:
    paths = get_paths()
    config = load_versioning_config(paths.versioning_config_file).mlflow
    manifest = load_fold_manifest(paths.fold_manifest_file)
    lock = load_ranker_lock(REPO / "configs" / "locks" / "ranker.lock.yaml")
    runs = view_runs(paths, config, manifest, lock)
    ticks = [run.record_id for run in runs if run.experiment == V2_TICKS_EXPERIMENT]
    # results/v2_s6_m1/state_records/s6m1-rehearsal/ is committed; m2's states are added when
    # their records are copied into results/v2_s6_m2/state_records/.
    assert ticks[:5] == [T4_A1, T4_A2, T4_A3, K_A1, K_A2]


def test_the_runs_go_to_the_store_once(tmp_path: Path) -> None:
    paths = project_with_records(tmp_path)
    runs = v2_tick_runs(paths)
    store_file = tmp_path / "mlflow" / "mlflow.db"
    if mlflow_is_installed():
        # The laptop with the "tracking" group: a real SQLite store in a temporary folder.
        client = open_client(store_file)
        summary = sync_runs(client, runs, tmp_path / "mlflow" / "artifacts")
        assert summary.logged == (T4_A1, T4_A2, T4_A3, K_A1, K_A2)
        logged = read_experiment_runs(client, V2_TICKS_EXPERIMENT)
        assert check_logged_runs(logged, runs, tmp_path).problems == ()
        assert check_tick_tags(logged, runs) == []
        # A second sync changes nothing and adds nothing.
        again = sync_runs(open_client(store_file), runs, tmp_path / "mlflow" / "artifacts")
        assert (again.logged, len(again.skipped)) == ((), 5)
        assert len(read_experiment_runs(client, V2_TICKS_EXPERIMENT)) == 5
    else:
        # The pipeline image: MLflow is not installed; the code says how to get it.
        with pytest.raises(RuntimeError, match="dependency group 'tracking'"):
            load_mlflow()
        assert not store_file.parent.exists()
