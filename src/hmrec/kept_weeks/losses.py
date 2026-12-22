"""The training losses of the chains' updates on the kept weeks (v2-s6-m3, part D).

Three places hold them (configs/v2/score_sources.yaml, history.losses):

    R6 and R12, D2-D4    the update tables of their searches (stage 2)
    R6, F1-T3            its checkpoints' metadata, read by the history job
    R12, F1-T3           the log lines of three chain jobs and nothing else, until v2-s6-m3 wrote
                         the loss into the update's record. Cloud Logging keeps a line for 30 days,
                         so they are copied once into a table of the repository

A log line gives an epoch's steps and its loss, not its week. The chain table of the same job gives
the weeks in order with their steps, so each line is matched with a row by its place AND its steps:
a loss cannot be given to another week.

This module imports neither polars, torch nor lightgbm.
"""

import csv
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

LOG_COLUMNS = ("job", "job_id", "trained_week", "predicts", "steps", "mean_train_loss", "logged_at")
# "R12 epoch 1/1: 427 steps in 14.3 s, loss 6.224149" (hmrec.recall_v2.sequential.train)
LOSS_LINE = re.compile(r"R12 epoch (\d+)/(\d+): (\d+) steps in [\d.]+ s, loss (\d+\.\d+)")
CHAIN_RUN = "chain-r12-"  # a chain job's run id; the rehearsal's update is "r-chain-r12-..."


def table_rows(path: Path) -> list[dict[str, str]]:
    """The rows of a committed table (its header as it is)."""
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def update_losses(table: Path) -> dict[str, float]:
    """Predicted week -> the update's mean training loss, from a search's update table."""
    return {row["predicts"]: float(row["mean_train_loss"]) for row in table_rows(table)}


def job_id_of(jobs: Path, name: str) -> str:
    """The id of the job with this display name.

    Raises:
        ValueError: If the table does not name it exactly once.
    """
    found = [row["job_id"] for row in table_rows(jobs) if row["display_name"] == name]
    if len(found) != 1:
        raise ValueError(f"{jobs.name} names {name} {len(found)} times, expected once")
    return found[0]


def loss_lines(text: str) -> list[tuple[str, int, float]]:
    """(time, steps, loss) of every last-epoch loss line of a job's log, in the log's order.

    Args:
        text: What `infra/operate.sh v2-logs <job>` printed: one line per entry, the time first.
    """
    found = []
    for line in text.splitlines():
        match = LOSS_LINE.search(line)
        if match and match.group(1) == match.group(2):
            found.append((line.split("\t", 1)[0], int(match.group(3)), float(match.group(4))))
    return found


def job_rows(job: tuple[str, str], chain_table: Path, log: str) -> list[dict[str, str]]:
    """One chain job's losses as rows of LOG_COLUMNS.

    Args:
        job: (its display name, its id).
        chain_table: The job's chain_r12.csv: one row per updated week, in order.
        log: The job's log lines.

    Raises:
        ValueError: If the log does not hold one loss per updated week, or a line's steps are not
            its row's.
    """
    name, job_id = job
    updates = [row for row in table_rows(chain_table) if row["run_id"].startswith(CHAIN_RUN)]
    lines = loss_lines(log)
    if len(lines) != len(updates):
        raise ValueError(f"{name}: {len(lines)} loss lines for {len(updates)} updates")
    rows = []
    for update, (logged_at, steps, loss) in zip(updates, lines, strict=True):
        if steps != int(update["steps"]):
            raise ValueError(f"{name}: the line of {update['trained_week']} says {steps} steps, "
                             f"its row {update['steps']}")  # fmt: skip
        rows.append({
            "job": name, "job_id": job_id, "trained_week": update["trained_week"],
            "predicts": update["predicts"], "steps": str(steps), "mean_train_loss": repr(loss),
            "logged_at": logged_at,
        })  # fmt: skip
    return rows


def logged_losses(
    project_root: Path, jobs: Mapping[str, Mapping[str, str]], logs: Path
) -> list[dict[str, str]]:
    """The losses of every chain job (config: name -> its jobs table and chain table).

    Args:
        project_root: The repository.
        jobs: configs/v2/score_sources.yaml, history.losses.r12_chain_jobs.
        logs: The folder with each job's log lines as <job id>.txt.
    """
    rows = []
    for name, tables in jobs.items():
        job_id = job_id_of(project_root / tables["jobs"], name)
        text = (logs / f"{job_id}.txt").read_text(encoding="utf-8")
        rows += job_rows((name, job_id), project_root / tables["chain"], text)
    return rows


def history_of(sources: Sequence[Mapping[str, float]], weeks: Sequence[str]) -> list[
    tuple[str, float]
]:  # fmt: skip
    """(week, loss) of every week, oldest first, from sources that do not overlap.

    Raises:
        ValueError: If a week has no loss, or two sources give one.
    """
    found: dict[str, float] = {}
    for source in sources:
        inside = {week: value for week, value in source.items() if week in weeks}
        if set(inside) & set(found):
            raise ValueError(f"two sources give a loss of {sorted(set(inside) & set(found))}")
        found.update(inside)
    missing = [week for week in weeks if week not in found]
    if missing:
        raise ValueError(f"no loss of {missing}")
    return [(week, found[week]) for week in weeks]
