"""R12's losses out of the chain jobs' log lines (v2-s6-m3, part D).

The lines are as `infra/operate.sh v2-logs` prints them (the time, then the text); the numbers are
made up.
"""

from pathlib import Path

import pytest

from hmrec.csv_records import append_rows
from hmrec.frozen_candidates.chains import CHAIN_COLUMNS
from hmrec.kept_weeks.losses import (
    LOG_COLUMNS,
    history_of,
    job_id_of,
    job_rows,
    loss_lines,
    update_losses,
)

LINE = ("2026-12-09T10:50:{second}.40Z\t2026-12-09 10:50:{second} | INFO    | "
        "hmrec.recall_v2.sequential.train | R12 epoch {epoch}: {steps} steps in 14.3 s, "
        "loss {loss}\t")  # fmt: skip


def log_of(lines: list[tuple[int, str, int, str]]) -> str:
    """A job's log: other lines, and one loss line per (second, epoch, steps, loss)."""
    text = ["2026-12-09T10:50:01.00Z\t2026-12-09 10:50:01 | INFO    | hmrec.x | r12: starting\t"]
    text += [LINE.format(second=second, epoch=epoch, steps=steps, loss=loss)
             for second, epoch, steps, loss in lines]  # fmt: skip
    return "\n".join([*text, "gcloud's own line without a tab"])


def chain_table(tmp_path: Path) -> Path:
    """chain_r12.csv of a job that updated on V4 and T1, after a rehearsal's update on V3."""
    path = tmp_path / "chain_r12.csv"
    updates = [("r-chain-r12-20261209T093013Z", "V3", "V4", 442),
               ("chain-r12-20261209T105011Z", "V4", "T1", 427),
               ("chain-r12-20261209T105011Z", "T1", "T2", 470)]  # fmt: skip
    rows = [
        {**dict.fromkeys(CHAIN_COLUMNS, "x"), "run_id": run, "trained_week": week,
         "predicts": predicts, "steps": str(steps)}
        for run, week, predicts, steps in updates
    ]  # fmt: skip
    append_rows(path, CHAIN_COLUMNS, rows)
    return path


def test_each_loss_belongs_to_the_week_whose_steps_it_names(tmp_path: Path) -> None:
    log = log_of([(37, "1/1", 427, "6.224149"), (58, "1/1", 470, "6.208959")])
    rows = job_rows(("s5m0-chain-r12", "767"), chain_table(tmp_path), log)
    assert all(tuple(row) == LOG_COLUMNS for row in rows)
    assert [(row["trained_week"], row["predicts"], row["mean_train_loss"]) for row in rows] == [
        ("V4", "T1", "6.224149"), ("T1", "T2", "6.208959")]  # fmt: skip
    assert rows[0]["logged_at"] == "2026-12-09T10:50:37.40Z"


def test_a_loss_that_cannot_be_placed_is_refused(tmp_path: Path) -> None:
    table = chain_table(tmp_path)
    swapped = log_of([(37, "1/1", 470, "6.2"), (58, "1/1", 427, "6.1")])
    with pytest.raises(ValueError, match="the line of V4 says 470 steps, its row 427"):
        job_rows(("job", "1"), table, swapped)
    with pytest.raises(ValueError, match="1 loss lines for 2 updates"):
        job_rows(("job", "1"), table, log_of([(37, "1/1", 427, "6.2")]))


def test_only_the_last_epochs_loss_counts() -> None:
    text = log_of([(37, "1/2", 427, "6.3"), (58, "2/2", 427, "6.1")])
    assert [(steps, loss) for _, steps, loss in loss_lines(text)] == [(427, 6.1)]


def test_the_job_is_found_by_its_name(tmp_path: Path) -> None:
    jobs = tmp_path / "jobs.csv"
    append_rows(jobs, ("display_name", "job_id"), [
        {"display_name": "s5m0-r-chain-r12", "job_id": "118"},
        {"display_name": "s5m0-chain-r12", "job_id": "767"}])  # fmt: skip
    assert job_id_of(jobs, "s5m0-chain-r12") == "767"
    with pytest.raises(ValueError, match="0 times"):
        job_id_of(jobs, "s9m0-chain-r12")


def test_the_history_takes_every_week_from_one_source() -> None:
    searched = {"D2": 6.0, "D3": 6.1, "D4": 6.2}
    logged = {"F1": 6.3, "F2": 6.4}
    assert history_of([searched, logged], ["D3", "D4", "F1"]) == [("D3", 6.1), ("D4", 6.2),
                                                                 ("F1", 6.3)]  # fmt: skip
    with pytest.raises(ValueError, match=r"no loss of \['F3'\]"):
        history_of([searched, logged], ["F2", "F3"])
    with pytest.raises(ValueError, match="two sources"):
        history_of([searched, {"D3": 6.1}], ["D3"])


def test_a_searchs_table_gives_the_loss_by_the_predicted_week() -> None:
    root = Path(__file__).resolve().parents[2]
    losses = update_losses(root / "results/v2_s2_m2/r12_update_lr1e-4_e1.csv")
    assert set(losses) == {"D2", "D3", "D4"}
