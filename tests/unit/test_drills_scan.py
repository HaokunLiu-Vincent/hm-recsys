"""The scan of the kept R12 checkpoints and drill 9b's rule (hmrec.drills.scan, .cloud).

The vectors are four articles in two dimensions, given by their angle, so the mean cosine is the
mean of the cosines of the angles each article turned by. The limits are the committed ones
(configs/v2/score_source_limits.yaml).
"""

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import math
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import numpy as np
import polars as pl
import pytest
from tick_v2_example import commit

from hmrec.csv_records import append_rows
from hmrec.drills import cloud
from hmrec.drills.cloud import AGREEMENT, SCAN, CloudJob, agreement_rows, run_part, run_scan
from hmrec.drills.scan import (
    CONTROL,
    SCAN_COLUMNS,
    SIGNALS,
    beyond,
    choose,
    chosen_checkpoint,
    chosen_row,
    control_problems,
    far_out,
    limit_text,
    recorded_values,
    scan_row,
    scan_values,
)
from hmrec.drills.settings import ScanCheckpoint, drills_config_file, load_drills
from hmrec.paths import get_paths
from hmrec.tick_v2.score_limits import Limit, read_limits
from hmrec.tick_v2.score_sources import read_definitions
from hmrec.v2_runtime import DEVICE_COLUMNS, RUNTIME_COLUMNS
from hmrec.vectors import (
    ITEM_INDEX_FILE,
    ITEM_VECTORS_FILE,
    USER_INDEX_FILE,
    USER_VECTORS_FILE,
)

PATHS = get_paths()
SETTINGS = load_drills(drills_config_file(PATHS))
DEFINITIONS = read_definitions(PATHS)
LIMITS = read_limits(PATHS, DEFINITIONS)
SMALL = replace(DEFINITIONS, probe=replace(DEFINITIONS.probe, neighbours=1))
ARTICLES = np.array([1, 2, 3, 5], dtype=np.int32)
STILL = (0.0, 10.0, 90.0, 100.0)
COSINE, OVERLAP = SIGNALS[0], SIGNALS[1]
FAR_COSINE = LIMITS.signals[COSINE].lower or 0.0


def npy(array: np.ndarray) -> bytes:
    """An array as the bytes of its .npy file."""
    buffer = io.BytesIO()
    np.save(buffer, array)
    return buffer.getvalue()


def vectors_folder(folder: Path, turned: float) -> Path:
    """A committed vectors folder: every article turned by `turned` degrees."""
    radians = np.deg2rad(np.asarray(STILL) + turned)
    rows = np.column_stack([np.cos(radians), np.sin(radians)]).astype(np.float32)
    files: dict[str, pl.DataFrame | bytes] = {
        ITEM_INDEX_FILE: npy(ARTICLES), ITEM_VECTORS_FILE: npy(rows),
        USER_INDEX_FILE: npy(np.array([7], dtype=np.int32)), USER_VECTORS_FILE: npy(rows[:1]),
    }  # fmt: skip
    return commit(folder, files, {})


def checkpoint(predicts: str) -> ScanCheckpoint:
    """A made-up kept checkpoint."""
    return ScanCheckpoint(predicts, f"before {predicts}", "x.pt", "a" * 64, {})


def table(*cosines: float, r6: float = 0.99, overlap: float = 0.95) -> list[dict[str, str]]:
    """The scan's rows: the control, then a checkpoint with each item cosine of R12."""
    rows = []
    for position, cosine in enumerate((0.9965, *cosines)):
        values = {COSINE: cosine, OVERLAP: overlap, SIGNALS[2]: r6, SIGNALS[3]: r6}
        name = CONTROL if position == 0 else f"week {position}"
        rows.append(scan_row(position, checkpoint(name), "9", 1000, values, LIMITS))
    return rows


# ---------------------------------------------------------------- the values


def test_the_values_are_those_of_the_ticks_own_signals(tmp_path: Path) -> None:
    before = {source: vectors_folder(tmp_path / f"{source}-old", 0.0) for source in ("r12", "r6")}
    after = {"r12": vectors_folder(tmp_path / "r12-new", 60.0),
             "r6": vectors_folder(tmp_path / "r6-new", 0.0)}  # fmt: skip
    values = scan_values(before, after, ARTICLES, SMALL)
    # Every article turned by 60 degrees: cosine 0.5; none changed its nearest neighbour.
    assert values == pytest.approx({COSINE: 0.5, OVERLAP: 1.0, SIGNALS[2]: 1.0, SIGNALS[3]: 1.0})
    assert tuple(values) == SIGNALS


def test_how_far_a_value_lies_beyond_its_limit() -> None:
    limit = Limit(("a", "b"), (1.0, 1.0), 1.0, 0.1, 0.6, None)
    assert beyond(0.5, limit) == pytest.approx(1.0) and beyond(0.7, limit) == pytest.approx(-1.0)
    both = replace(limit, upper=1.4)
    assert beyond(1.5, both) == pytest.approx(1.0) and beyond(1.0, both) == pytest.approx(-4.0)
    assert limit_text(limit) == "below 0.6" and limit_text(both) == "below 0.6 or above 1.4"
    with pytest.raises(ValueError, match="without a limit"):
        beyond(1.0, replace(limit, lower=None))


# ---------------------------------------------------------------- the rule


def test_the_rule_takes_the_least_stale_checkpoint_that_is_far_enough_out() -> None:
    deviation = LIMITS.signals[COSINE].deviation
    # Inside; outside by half a deviation; outside by one and a half; outside by five.
    rows = choose(
        table(0.99, FAR_COSINE - 0.5 * deviation, FAR_COSINE - 1.5 * deviation, 0.5),
        SETTINGS.scan,
    )
    assert [row["chosen"] for row in rows] == ["", "", "", "yes", ""]
    assert chosen_row(rows)["predicts"] == "week 3"
    assert chosen_row(rows)["reason"].endswith("beyond its limit: item_cosine:r12")
    assert float(rows[3][f"deviations beyond the limit of {COSINE}"]) == pytest.approx(1.5)
    assert rows[0][f"limit of {COSINE}"] == f"below {FAR_COSINE!r}"


def test_a_tick_must_flag_what_the_scan_put_a_deviation_beyond_its_limit() -> None:
    deviation = LIMITS.signals[COSINE].deviation
    rows = table(0.99, FAR_COSINE - 0.5 * deviation, FAR_COSINE - 1.5 * deviation, r6=0.1)
    # Outside by half a deviation is not enough, and R6 is never asked for.
    assert [far_out(row, SETTINGS.scan) for row in rows] == [[], [], [], [COSINE]]
    assert far_out(table(0.5, overlap=0.5)[1], SETTINGS.scan) == [COSINE, OVERLAP]


def test_without_one_far_enough_out_the_oldest_is_taken_and_r6_never_decides() -> None:
    rows = choose(table(1.0, 0.99, 0.985, r6=0.1), SETTINGS.scan)
    assert chosen_row(rows)["predicts"] == "week 3" and "the oldest" in chosen_row(rows)["reason"]
    # The neighbour overlap decides as well as the cosine.
    rows = choose(table(1.0, 0.99, overlap=0.5), SETTINGS.scan)
    assert chosen_row(rows)["predicts"] == "week 1"
    assert "neighbour_overlap:r12" in chosen_row(rows)["reason"]


def test_the_control_is_never_chosen_and_one_choice_is_needed() -> None:
    with pytest.raises(ValueError, match="no checkpoint"):
        choose(table(), SETTINGS.scan)
    with pytest.raises(ValueError, match="marks 0"):
        chosen_row(table(0.5))


def test_the_control_must_be_what_the_smokes_tick_recorded() -> None:
    rows = table(0.99)
    recorded = {name: float(rows[0][name]) for name in SIGNALS}
    assert control_problems(rows, recorded) == []
    near = {**recorded, COSINE: recorded[COSINE] + 9.0e-7}
    assert control_problems(rows, near) == []
    far = {**recorded, COSINE: recorded[COSINE] + 1.1e-6, OVERLAP: math.nan}
    assert [problem.split(":")[0] for problem in control_problems(rows, far)] == [
        "item_cosine", "neighbour_overlap"
    ]  # fmt: skip


def test_the_drill_takes_the_rules_choice_from_the_table_or_nothing() -> None:
    scan = SETTINGS.scan
    kept = [checkpoint(CONTROL), *scan.checkpoints[:3]]
    cosines = (0.9965, 0.99, 0.5, 0.4)
    rows = choose(
        [scan_row(position, one, "35286837", 1000,
                  {COSINE: cosine, OVERLAP: 0.95, SIGNALS[2]: 0.99, SIGNALS[3]: 0.9}, LIMITS)
         for position, (one, cosine) in enumerate(zip(kept, cosines, strict=True))],
        scan,
    )  # fmt: skip
    monitoring = [{"anchor": anchor, "signal": name, "value": rows[0][name]}
                  for anchor in ("2020-09-16", "2020-09-23") for name in SIGNALS]  # fmt: skip
    monitoring[0]["value"] = "0.1"  # another week's value is not the control's
    recorded = recorded_values(monitoring, "2020-09-23")
    assert chosen_checkpoint(rows, recorded, scan) == (scan.checkpoints[1], 35286837)
    with pytest.raises(ValueError, match="does not compute what a tick computes"):
        chosen_checkpoint(rows, {**recorded, COSINE: 0.9}, scan)
    # A mark that was moved by hand to another row is refused.
    moved = [{**row, "chosen": "yes" if row["position"] == "3" else ""} for row in rows]
    with pytest.raises(ValueError, match="not the rule's choice"):
        chosen_checkpoint(moved, recorded, scan)


# ---------------------------------------------------------------- the two cloud parts


def job(tmp_path: Path, limit_gb: float = 25.0) -> CloudJob:
    """A job of a made-up bucket: its paths and runtime are stand-ins."""
    root = tmp_path / "bucket" / "states" / SETTINGS.scan.state
    runtime = SimpleNamespace(
        memory_limit_gb=limit_gb,
        columns=lambda: dict.fromkeys(RUNTIME_COLUMNS, "test"),
        device_columns=lambda: dict.fromkeys(DEVICE_COLUMNS, "cpu"),
    )
    process = SimpleNamespace(paths=SimpleNamespace(state_root=root), runtime=runtime)
    return CloudJob(PATHS, cast(Any, process), SETTINGS, "c" * 40)


def rows_of(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def test_a_part_runs_once_and_writes_its_record_last(tmp_path: Path) -> None:
    one, ran = job(tmp_path), []

    def work(_: CloudJob) -> None:
        assert not (one.results / "drill_part_scan.csv").exists()
        ran.append(1)

    assert run_part(one, SCAN, work) == 0 and run_part(one, SCAN, work) == 0
    assert ran == [1]
    (row,) = rows_of(one.results / "drill_part_scan.csv")
    assert (row["part"], row["git_commit"], row["device"]) == (SCAN, "c" * 40, "cpu")
    with pytest.raises(MemoryError, match="memory line"):
        run_part(job(tmp_path, limit_gb=1e-9), AGREEMENT, lambda _: None)
    assert not (one.results / "drill_part_agreement.csv").exists()


def test_the_scan_writes_the_control_and_every_kept_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    one, bucket = job(tmp_path), tmp_path / "bucket"
    kept = []
    for position, real in enumerate(SETTINGS.scan.checkpoints):  # the config's, with small files
        content = b"weights" * (position + 1)
        (bucket / real.file).parent.mkdir(parents=True, exist_ok=True)
        (bucket / real.file).write_bytes(content)
        kept.append(replace(real, sha256=hashlib.sha256(content).hexdigest()))
    scan = replace(SETTINGS.scan, checkpoints=tuple(kept))
    one = replace(one, settings=replace(SETTINGS, scan=scan))
    for key in scan.before.values():
        vectors_folder(bucket / key, 0.0)
    for key in scan.control.values():
        vectors_folder(bucket / key, 2.0)  # the true update turns every article by 2 degrees
    for position, checkpoint in enumerate(scan.checkpoints):
        for key in checkpoint.vectors.values():
            vectors_folder(bucket / key, 4.0 * position)  # 4 degrees more for each older one
    monkeypatch.setattr(cloud, "local_paths", lambda job: SimpleNamespace(
        transactions_file=None, processed_metadata_file=None))  # fmt: skip
    monkeypatch.setattr(cloud, "scan_processed_parquet", lambda *arguments: None)
    monkeypatch.setattr(cloud, "probe_articles", lambda *arguments: ARTICLES)
    monkeypatch.setattr(cloud, "read_definitions", lambda project: SMALL)
    monkeypatch.setattr(cloud, "read_limits", lambda project, definitions: LIMITS)
    run_scan(one)
    rows = rows_of(one.results / "stale_scan.csv")
    assert tuple(rows[0]) == SCAN_COLUMNS and len(rows) == 1 + len(scan.checkpoints)
    assert [row["predicts"] for row in rows] == ["K", *(one.predicts for one in kept)]
    assert [row["size_bytes"] for row in rows[:3]] == ["", "7", "14"]
    assert float(rows[0][COSINE]) == pytest.approx(math.cos(math.radians(2)))
    # The checkpoint after T3 made the T4 release's own vectors: the signals say 1.0, all is well.
    assert float(rows[1][COSINE]) == pytest.approx(1.0) and rows[1]["after"] == "T3"
    # The least stale one below the limit by a deviation: cos(4 n degrees) <= 0.97907, n = 3.
    chosen = chosen_row(rows)
    assert (chosen["after"], float(chosen[COSINE])) == (
        scan.checkpoints[3].after, pytest.approx(math.cos(math.radians(12)))
    )  # fmt: skip
    assert chosen["sha256"] == scan.checkpoints[3].sha256
    # A file that is not the config's stops the scan before a row is written.
    (bucket / kept[0].file).write_bytes(b"another")
    (one.results / "stale_scan.csv").unlink()
    with pytest.raises(ValueError, match="is not the file of"):
        run_scan(one)
    assert not (one.results / "stale_scan.csv").exists()


def test_the_agreement_counts_the_customers_with_another_list(tmp_path: Path) -> None:
    one = job(tmp_path)
    bucket, smoke = tmp_path / "bucket" / "states", SETTINGS.control.k_work

    def lists(state: str, arm: str, shard: str, second: tuple[int, int]) -> None:
        rows = [(query, rank, article) for query, articles in ((1, (10, 11)), (2, second))
                for rank, article in enumerate(articles, start=1)]  # fmt: skip
        frame = pl.DataFrame(rows, orient="row", schema={
            "query_id": pl.Int32, "rank": pl.Int16, "article_idx": pl.Int32})  # fmt: skip
        frame = frame.with_columns(pl.col("query_id") + {"S01": 0, "S02": 100, "T4": 200}[shard])
        commit(bucket / state / "final_test" / f"top12-{arm}" / shard,
               {"part-00000.parquet": frame}, {"week": shard})  # fmt: skip

    for arm in cloud.ARMS:
        for shard in ("S01", "S02"):
            lists(smoke, arm, shard, (20, 21))
            # In the drill, customer 2 of S01 gets the same two articles in the other order, and
            # with the blend customer 102 of S02 gets one other article.
            changed = arm == "blend" and shard == "S02"
            second = (20, 22) if changed else ((21, 20) if shard == "S01" else (20, 21))
            lists("s6m4-drill-9b-20200923-a1", arm, shard, second)
        # The lists of the week that the K tick closed lie in the same folder, and the copy took
        # them from the smoke. They are no shard of K, so they are not counted.
        for state in (smoke, "s6m4-drill-9b-20200923-a1"):
            lists(state, arm, "T4", (20, 21))
    rows = {row["arm"]: row for row in agreement_rows(one, "s6m4-drill-9b", ("S01", "S02"))}
    assert (rows["blend"]["customers"], rows["blend"]["changed"]) == ("4", "2")
    assert (rows["lightgbm"]["changed"], rows["lightgbm"]["share"]) == ("1", "0.25")
    assert (rows["lightgbm"]["same_sets"], rows["blend"]["same_sets"]) == ("4", "3")
    cloud.run_agreement(one, "s6m4-drill-9b")
    written = rows_of(one.results / "stale_agreement.csv")
    assert [row["arm"] for row in written] == list(cloud.ARMS)
    assert written == list(rows.values())  # four customers, not the six of all three folders
    with pytest.raises(ValueError, match="no drill state"):
        cloud.run_agreement(one, "s6m3-smoke2")


# ---------------------------------------------------------------- the two scripts


def load_script(name: str) -> ModuleType:
    """A script of the project as a module."""
    found = importlib.util.spec_from_file_location(name, PATHS.project_root / f"scripts/{name}.py")
    assert found is not None and found.loader is not None
    module = importlib.util.module_from_spec(found)
    found.loader.exec_module(module)
    return module


def test_the_job_script_runs_the_part_its_command_names(monkeypatch: pytest.MonkeyPatch) -> None:
    script = load_script("v2_drill_scan")
    monkeypatch.setattr(script, "run_part", lambda job, part, work: ran.append((part, work)) or 0)
    ran: list[tuple[str, Any]] = []
    named = argparse.Namespace(part=AGREEMENT, drill_state="s6m4-drill-9b")
    assert script.work_of(argparse.Namespace(part=SCAN, drill_state=""), None) == 0
    assert script.work_of(named, None) == 0
    assert [part for part, _ in ran] == [SCAN, AGREEMENT] and ran[0][1] is run_scan
    for part, state in ((SCAN, "s6m4-drill-9b"), (AGREEMENT, "")):
        with pytest.raises(ValueError, match="only with it"):
            script.work_of(argparse.Namespace(part=part, drill_state=state), None)


def test_make_9b_reads_the_scans_table_and_prints_the_copy(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script, scan = load_script("v2_drill"), SETTINGS.scan
    with (PATHS.results_root / "v2_s6_m3/state_records/s6m3-smoke/results/monitoring.csv").open(
        encoding="utf-8", newline=""
    ) as file:
        recorded = recorded_values(list(csv.DictReader(file)), "2020-09-23")
    assert set(recorded) == set(SIGNALS)
    rows = []
    for position, one in enumerate((checkpoint(CONTROL), *scan.checkpoints)):
        values = recorded if position < 5 else {**recorded, COSINE: 0.5}
        rows.append(scan_row(position, one, "35286000", 1000, values, LIMITS))
    settings = replace(SETTINGS, records=str(tmp_path / "tables"))
    append_rows(tmp_path / "tables" / "stale_scan.csv", SCAN_COLUMNS, choose(rows, scan))
    args = argparse.Namespace(drill="9b", number=1, out=tmp_path / "out", fetched=None)
    script.make_files(args, PATHS, settings)
    printed = capsys.readouterr().out.split()
    assert printed == ["bash", "infra/operate.sh", "v2-drill-object", scan.checkpoints[4].file,
                       "states/s6m4-drill-9b-20200923-a1", "chains/r12/T4/T4.pt"]  # fmt: skip
    record = tmp_path / "out" / "s6m4-drill-9b-20200923-a1" / "chains/r12/T4.json"
    assert json.loads(record.read_text())["files"] == {"T4.pt": scan.checkpoints[4].sha256}
    files = tmp_path / "out/s6m4-drill-9b-20200923-a1/results/final_test_files_c4-chain-r12.csv"
    assert f"{scan.checkpoints[4].sha256},35286000" in files.read_text()
