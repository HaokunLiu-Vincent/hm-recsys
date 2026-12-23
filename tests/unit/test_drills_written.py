"""The rewound and the doctored files of m4's drills (hmrec.drills.written).

The rewind is tested on the smoke's own committed tables, against the md5 of the same files as they
were right after its T4 tick (the committed listing of its copy).
"""

import csv
import io
import json
from datetime import date
from pathlib import Path

import polars as pl
import pytest

from hmrec.bucket_listing import read_listing_record
from hmrec.drills.settings import drills_config_file, load_drills
from hmrec.drills.written import (
    BLEND_PART,
    BLEND_RECORD,
    CHECKS,
    MADE_UP,
    MONITORING,
    MOVES,
    PANEL_RECORD,
    POINTER,
    R12_FILES,
    R12_RECORD,
    R12_TABLE,
    R12_TASK,
    TABLE_RECORD,
    VECTORS_RECORD,
    WIDE_RECORD,
    Chosen,
    Originals,
    check_rewound,
    cut_transactions,
    lines_kept,
    record_bytes,
    sha256_of,
    table_rows,
    with_fields,
    write_out,
    written_files,
)
from hmrec.paths import get_paths
from hmrec.tick_v2.monitoring import LABELLED, NOTHING, Signal
from hmrec.tick_v2.rules import earlier_weeks, judged, read_rules

PATHS = get_paths()
SETTINGS = load_drills(drills_config_file(PATHS))
CONTROL = SETTINGS.control
RECORDS = PATHS.results_root / "v2_s6_m3"
K_WORK = "-20200923-a1"
WHEN = "2026-12-24T00:00:00+00:00"


def originals(tmp_path: Path) -> Originals:
    """The smoke's committed tables, and made-up records of its K work state in the real form."""
    state = tmp_path / CONTROL.pipeline / "results"
    state.mkdir(parents=True)
    committed = RECORDS / "state_records" / CONTROL.pipeline / "results"
    for name in (MONITORING, MOVES, CHECKS):
        path = committed / Path(name).name
        (state / path.name).write_bytes(path.read_bytes())
    return Originals((tmp_path,), tmp_path / "fetched")


def put(root: Path, state: str, key: str, content: bytes) -> bytes:
    """One original below the records."""
    path = root / state / key
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return content


# ---------------------------------------------------------------- the rewind


def test_the_rewound_files_are_the_smokes_after_its_t4_tick_byte_for_byte(tmp_path: Path) -> None:
    files = written_files(SETTINGS.drill("2"), SETTINGS, originals(tmp_path), WHEN)[""]
    after_t4 = read_listing_record(RECORDS / "state_copy_s6m3-smoke2.csv")
    check_rewound(files, after_t4, "2020-09-23")
    pointer = json.loads(files[POINTER])
    assert (pointer["release"], pointer["by"]) == ("2020-09-16-a1", "o8-publish")
    # c2-evaluate's 20 rows of K stay: the copy lies after the close half.
    k_rows = [row for _, row in table_rows(files[MONITORING]) if row["anchor"] == "2020-09-23"]
    assert len(k_rows) == 20 and {row["layer"] for row in k_rows} == {LABELLED}
    with pytest.raises(ValueError, match=r"pointer_moves\.csv"):
        check_rewound({**files, MOVES: files[MOVES] + b"x\n"}, after_t4, "2020-09-23")


def test_a_line_that_stays_keeps_its_bytes() -> None:
    table = b'a,b\r\n1,"x,\xc3\xa9"\r\n2,y\r\n'
    assert lines_kept(table, lambda row: row["a"] == "1") == b'a,b\r\n1,"x,\xc3\xa9"\r\n'
    with pytest.raises(ValueError, match="fields"):
        lines_kept(b"a,b\r\n1\r\n", lambda row: True)


# ---------------------------------------------------------------- each drill's wrong thing


def test_drill_3_takes_one_article_from_one_customer(tmp_path: Path) -> None:
    rows = [(query, rank, 100 * query + rank) for query in (7, 8) for rank in range(1, 13)]
    frame = pl.DataFrame(rows, schema={"query_id": pl.Int32, "rank": pl.Int16,
                                       "article_idx": pl.Int32}, orient="row")  # fmt: skip
    buffer = io.BytesIO()
    frame.write_parquet(buffer)
    source = originals(tmp_path)
    put(tmp_path / "fetched", CONTROL.k_work, BLEND_PART, buffer.getvalue())
    record = {"week": "S03", "files": {"part-00000.parquet": sha256_of(buffer.getvalue()),
                                       "part-00001.parquet": "b" * 64}}  # fmt: skip
    put(tmp_path, CONTROL.k_work, BLEND_RECORD, record_bytes(record))
    files = written_files(SETTINGS.drill("3"), SETTINGS, source, WHEN)[K_WORK]
    changed = pl.read_parquet(io.BytesIO(files[BLEND_PART]))
    assert changed.schema == frame.schema
    gone = frame.join(changed, on=["query_id", "article_idx"], how="anti")
    assert gone.rows() == [(7, 12, 712)] and changed.height == 23
    new = json.loads(files[BLEND_RECORD])
    assert new["files"]["part-00000.parquet"] == sha256_of(files[BLEND_PART])
    assert new["files"]["part-00001.parquet"] == "b" * 64 and new["week"] == "S03"


def test_drill_4_names_the_pre_ranker_of_the_week_before(tmp_path: Path) -> None:
    source = originals(tmp_path)
    put(tmp_path, CONTROL.t4_work, PANEL_RECORD, record_bytes({"model_sha256": "4" * 64}))
    mine = {"week": "S03", "model_sha256": "c" * 64, "depth": 800}
    put(tmp_path, CONTROL.k_work, PANEL_RECORD, record_bytes(mine))
    files = written_files(SETTINGS.drill("4"), SETTINGS, source, WHEN)[K_WORK]
    assert json.loads(files[PANEL_RECORD]) == {**mine, "model_sha256": "4" * 64}


def test_drill_9a_changes_three_records_that_agree_with_one_another(tmp_path: Path) -> None:
    source = originals(tmp_path)
    r12 = {"model": "T4/T4.pt", "model_sha256": "9" * 64, "users": 3}
    vectors = put(tmp_path, CONTROL.k_work, VECTORS_RECORD, record_bytes(r12))
    sources = {"r6": {"record_sha256": "6" * 64, "model_sha256": "e" * 64},
               "r12": {"record_sha256": sha256_of(vectors), "model_sha256": "9" * 64}}  # fmt: skip
    table = put(
        tmp_path, CONTROL.k_work, TABLE_RECORD, record_bytes({"rows": 5, "sources": sources})
    )
    put(tmp_path, CONTROL.k_work, WIDE_RECORD,
        record_bytes({"made_from": sha256_of(table), "sources": sources, "rows": 5}))  # fmt: skip
    files = written_files(SETTINGS.drill("9a"), SETTINGS, source, WHEN)[K_WORK]
    after_t3 = SETTINGS.scan.checkpoints[0].sha256
    new_vectors = json.loads(files[VECTORS_RECORD])
    assert (new_vectors["model"], new_vectors["model_sha256"]) == ("T3/T3.pt", after_t3)
    new_table, new_wide = json.loads(files[TABLE_RECORD]), json.loads(files[WIDE_RECORD])
    assert new_table["sources"]["r12"] == {
        "record_sha256": sha256_of(files[VECTORS_RECORD]), "model_sha256": after_t3
    }  # fmt: skip
    assert new_table["sources"]["r6"] == sources["r6"]
    assert new_wide["made_from"] == sha256_of(files[TABLE_RECORD])
    assert new_wide["sources"] == new_table["sources"] and new_wide["rows"] == 5


def test_drill_9b_names_the_stale_checkpoint_in_every_record(tmp_path: Path) -> None:
    source, true = originals(tmp_path), "a" * 64
    update = {"parent_sha256": "p", "fine_tune": {"mean_train_loss": 6.1}}
    record = put(tmp_path, CONTROL.k_work, R12_RECORD,
                 record_bytes({**update, "files": {"T4.pt": true}}))  # fmt: skip
    put(tmp_path, CONTROL.k_work, R12_TABLE, f"run_id,model_sha256\r\nr,{true}\r\n".encode())
    listed = f"folder,file,sha256,bytes\r\nchains/r12/T4,T4.pt,{true},35287029\r\n"
    put(tmp_path, CONTROL.k_work, R12_FILES, listed.encode())
    base = f"states/{CONTROL.k_work}/chains/r12"
    task = {"unit": "c4-chain-r12", "files": [
        {"bytes": 35287029, "key": f"{base}/T4/T4.pt", "sha256": true},
        {"bytes": len(record), "key": f"{base}/T4.json", "sha256": sha256_of(record)}]}  # fmt: skip
    put(tmp_path, CONTROL.pipeline, R12_TASK, record_bytes(task))
    drill, chosen = SETTINGS.drill("9b"), Chosen(SETTINGS.scan.checkpoints[-1], 35288621)
    files = written_files(drill, SETTINGS, source, WHEN, chosen)
    stale = chosen.checkpoint.sha256
    everything = b"".join([*files[""].values(), *files[K_WORK].values()])
    assert true.encode() not in everything
    new = json.loads(files[K_WORK][R12_RECORD])
    assert new == {**update, "files": {"T4.pt": stale}}
    (row,) = list(csv.DictReader(io.StringIO(files[K_WORK][R12_FILES].decode())))
    assert (row["sha256"], row["bytes"]) == (stale, "35288621")
    entries = json.loads(files[""][R12_TASK])["files"]
    assert [(entry["sha256"], entry["bytes"]) for entry in entries] == [
        (stale, 35288621), (sha256_of(files[K_WORK][R12_RECORD]), len(files[K_WORK][R12_RECORD]))
    ]  # fmt: skip
    with pytest.raises(ValueError, match="scan chose"):
        written_files(drill, SETTINGS, source, WHEN)


def test_drill_6_makes_up_a_history_that_raises_the_alert_in_its_third_week(tmp_path: Path) -> None:
    files = written_files(SETTINGS.drill("6"), SETTINGS, originals(tmp_path), WHEN)[""]
    rows = [row for _, row in table_rows(files[MONITORING])]
    assert not [row for row in rows if row["anchor"] == "2020-09-23"]
    made = [row for row in rows if row["recorded_at_utc"] == WHEN]
    value = 0.03219114271169049  # T4's own recall of the channel, in the smoke's table
    assert [(row["anchor"], row["week"], float(row["value"]), row["raised"]) for row in made] == [
        ("2020-08-26", "T1", value, NOTHING), ("2020-09-02", "T2", value, NOTHING),
        ("2020-09-09", "T3", 1.5 * value, MADE_UP), ("2020-09-16", "T4", 1.5 * value, MADE_UP),
    ]  # fmt: skip
    # The tick's own rules, on this history: mean 1.25 x the value, so 20% below it.
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "monitoring.csv").write_bytes(files[MONITORING])
    past = earlier_weeks(tmp_path / "results", "buyers", date(2020, 9, 23))
    import yaml

    raw = yaml.safe_load(PATHS.tick_monitoring_config_file.read_text(encoding="utf-8"))
    signals = [
        Signal(LABELLED, "channel:r3_sibling", value, (), NOTHING),
        Signal(LABELLED, "channel:r5_wals", 0.1, (), NOTHING),
    ]
    first, second = judged(signals, past, read_rules(raw, 0.1))
    assert first.raised.startswith(
        "alert quality_alert: raised in 3 consecutive weeks; flag: -20.0%"
    )
    assert second.raised == NOTHING


def test_the_cost_check_makes_up_two_killed_tries_without_a_time(tmp_path: Path) -> None:
    drill = SETTINGS.drill("cost")
    files = written_files(drill, SETTINGS, originals(tmp_path), WHEN)[""]
    made = {key: list(csv.DictReader(io.StringIO(content.decode())))
            for key, content in files.items() if key.startswith("results/tasks/")}  # fmt: skip
    assert list(made) == ["results/tasks/2020-09-23-a1.o3-lgb-1.killed.csv",
                          "results/tasks/2020-09-23-a1.o4-dcn-2.killed.csv"]  # fmt: skip
    for (row,), unit in zip(made.values(), ("o3-lgb", "o4-dcn"), strict=True):
        assert (row["anchor"], row["attempt"], row["unit"]) == ("2020-09-23", "1", unit)
        assert (row["status"], row["seconds"], row["run"]) == ("killed", "", "made-up")
        assert "never ran" in row["detail"]


def test_drill_5_writes_the_sources_own_pointer(tmp_path: Path) -> None:
    source = originals(tmp_path)
    committed = PATHS.results_root / "v2_s6_m2/state_records/s6m2-pipeline" / POINTER
    put(tmp_path, "s6m2-pipeline", POINTER, committed.read_bytes())
    files = written_files(SETTINGS.drill("5"), SETTINGS, source, WHEN)
    assert files == {"": {POINTER: committed.read_bytes()}}
    assert json.loads(files[""][POINTER])["release"] == "2020-09-23-a1"


def test_drill_1_ends_the_file_after_the_last_day() -> None:
    frame = pl.DataFrame({"t_dat_day": [0, 3, 4, 5, 3], "article_idx": [1, 2, 3, 4, 5]},
                         schema={"t_dat_day": pl.Int16, "article_idx": pl.Int32})  # fmt: skip
    cut = cut_transactions(frame.lazy(), date(2018, 9, 20), date(2018, 9, 24))
    assert cut["article_idx"].to_list() == [1, 2, 3, 5]  # days 0, 3, 4, 3, in the file's order


# ---------------------------------------------------------------- what is refused


def test_a_record_in_another_form_or_without_the_field_is_refused() -> None:
    with pytest.raises(ValueError, match="form the tick writes"):
        with_fields(b'{"a": 1}', a=2)
    with pytest.raises(ValueError, match="no field"):
        with_fields(record_bytes({"a": 1}), b=2)


def test_files_other_than_the_configs_are_refused_and_nothing_is_replaced(tmp_path: Path) -> None:
    drill = SETTINGS.drill("3")
    with pytest.raises(FileNotFoundError, match="neither downloaded nor fetched"):
        written_files(drill, SETTINGS, originals(tmp_path), WHEN)
    folder = tmp_path / "out"
    (written,) = write_out(folder, "s6m4-drill-3", {"pointer/current.json": b"{}"})
    assert written == folder / "s6m4-drill-3" / "pointer" / "current.json"
    with pytest.raises(FileExistsError):
        write_out(folder, "s6m4-drill-3", {"pointer/current.json": b"[]"})
