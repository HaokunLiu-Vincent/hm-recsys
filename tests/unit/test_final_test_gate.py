"""The gate of the one evaluation of T1-T4 (hmrec.final_test.gate; configs/v2/final_eval.yaml).

Each condition refuses on its own, before anything is recorded: a job of another milestone, no
or a failed rehearsal, a rehearsal of other code, a frozen prediction that differs from its
record, a result table that exists. When every condition holds, the access row is appended first
and then the permit is given; a job started again appends a "resumed" row with the same code.
"""

from pathlib import Path

import pytest

from hmrec.csv_records import append_row, read_rows
from hmrec.final_test import gate
from hmrec.final_test.eval_settings import load_eval_settings
from hmrec.final_test.plan import REHEARSAL_COLUMNS
from hmrec.final_test.records import FROZEN, FROZEN_COLUMNS, file_sha256
from hmrec.paths import get_paths
from hmrec.ranking.records import write_once

EVALUATION = load_eval_settings(get_paths().final_eval_config_file)
FINGERPRINT = "a" * 64
IDENTITY = (FINGERPRINT, "c" * 40, "sha256:" + "d" * 64)
M1 = {"HMREC_V2_MILESTONE": "v2-s5-m1"}


def states(
    tmp_path: Path, status: str = "passed", fingerprint: str = FINGERPRINT
) -> tuple[Path, Path]:
    """m0's state with a rehearsal row and one frozen file per T week; m1's state, empty."""
    m0, m1 = tmp_path / "s5m0-test", tmp_path / "s5m1-eval"
    row = {column: "x" for column in REHEARSAL_COLUMNS}
    append_row(m0 / "results" / "final_eval_rehearsal.csv", REHEARSAL_COLUMNS,
               {**row, "status": status, "fingerprint": fingerprint,
                "checked_at": "then"})  # fmt: skip
    frozen = []
    for week in EVALUATION.t.weeks:
        folder = m0 / "final_test" / "top12-blend" / week
        folder.mkdir(parents=True)
        (folder / "part-00000.parquet").write_bytes(week.encode())
        part = folder / "part-00000.parquet"
        frozen.append({"week": week, "order": "blend", "folder": f"final_test/top12-blend/{week}",
                       "file": part.name, "sha256": file_sha256(part), "bytes": "2",
                       "queries": "1"})  # fmt: skip
    write_once(m0 / "results" / f"{FROZEN}.csv", FROZEN_COLUMNS, frozen)
    return m0, m1


def access_rows(m1: Path) -> list[dict[str, str]]:
    path = m1 / "results" / "t_label_access.csv"
    return read_rows(path, gate.ACCESS_COLUMNS) if path.exists() else []


@pytest.mark.parametrize("environment", [{}, {"HMREC_V2_MILESTONE": "v2-s5-m0"}])
def test_a_job_of_another_milestone_is_refused(environment: dict[str, str], tmp_path: Path) -> None:
    m0, m1 = states(tmp_path)
    with pytest.raises(gate.FinalTestRefused, match="opened only by a job of v2-s5-m1"):
        gate.open_t_evaluation(EVALUATION, (m0, m1), IDENTITY, environment)
    assert access_rows(m1) == []


@pytest.mark.parametrize(("status", "fingerprint", "match"), [
    ("failed", FINGERPRINT, "not passed"),
    ("passed", "b" * 64, "this process has"),
])  # fmt: skip
def test_a_failed_rehearsal_or_one_of_other_code_is_refused(
    status: str, fingerprint: str, match: str, tmp_path: Path
) -> None:
    m0, m1 = states(tmp_path, status, fingerprint)
    with pytest.raises(gate.FinalTestRefused, match=match):
        gate.open_t_evaluation(EVALUATION, (m0, m1), IDENTITY, M1)
    assert access_rows(m1) == []


def test_without_a_rehearsal_nothing_opens(tmp_path: Path) -> None:
    with pytest.raises(gate.FinalTestRefused, match="no rehearsal"):
        gate.open_t_evaluation(EVALUATION, (tmp_path / "a", tmp_path / "b"), IDENTITY, M1)


def test_a_changed_frozen_prediction_is_refused(tmp_path: Path) -> None:
    m0, m1 = states(tmp_path)
    (m0 / "final_test" / "top12-blend" / "T3" / "part-00000.parquet").write_bytes(b"changed")
    with pytest.raises(gate.FinalTestRefused, match="sha256"):
        gate.open_t_evaluation(EVALUATION, (m0, m1), IDENTITY, M1)
    assert access_rows(m1) == []


def test_the_access_row_comes_first_and_the_evaluation_runs_once(tmp_path: Path) -> None:
    m0, m1 = states(tmp_path)
    permit = gate.open_t_evaluation(EVALUATION, (m0, m1), IDENTITY, M1)
    rows = access_rows(m1)
    assert [row["event"] for row in rows] == [gate.FIRST]
    assert permit.fingerprint == FINGERPRINT and permit.recorded_at == rows[0]["recorded_at"]
    gate.open_t_evaluation(EVALUATION, (m0, m1), IDENTITY, M1)
    assert [row["event"] for row in access_rows(m1)] == [gate.FIRST, gate.RESUMED]
    # Other code is refused at the rehearsal first; a newer rehearsal of the other code passing
    # does not let an evaluation started with this code continue with it.
    with pytest.raises(gate.FinalTestRefused, match="this process has"):
        gate.open_t_evaluation(EVALUATION, (m0, m1), ("c" * 64, *IDENTITY[1:]), M1)
    row = {column: "x" for column in REHEARSAL_COLUMNS}
    append_row(
        m0 / "results" / "final_eval_rehearsal.csv",
        REHEARSAL_COLUMNS,
        {**row, "status": "passed", "fingerprint": "c" * 64, "checked_at": "later"},
    )
    with pytest.raises(gate.FinalTestRefused, match="other code"):
        gate.open_t_evaluation(EVALUATION, (m0, m1), ("c" * 64, *IDENTITY[1:]), M1)
    (m1 / "results" / "final_eval_t.csv").write_text("written\n", encoding="utf-8")
    with pytest.raises(gate.FinalTestRefused, match="were evaluated"):
        gate.open_t_evaluation(EVALUATION, (m0, m1), ("c" * 64, *IDENTITY[1:]), M1)
