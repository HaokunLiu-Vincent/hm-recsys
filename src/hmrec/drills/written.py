"""The objects a drill's tooling writes once, to keys its copy left out (docs/mlops_v2.md §15).

Two kinds:

    rewound    the four files of a pipeline state that o8-publish changed at K, as they were before
               it: the pointer names the T4 release again, and the three tables lose K's rows. The
               smoke's own listing after its T4 tick proves them (check_rewound: the same md5)
    doctored   the one thing the drill makes wrong: a Top-12 part without one row (3), a record that
               names another model (4, 9a, 9b, 10), made-up weeks of one signal (6), a transactions
               file that ends too early (1), two made-up tries (the tick_cost check)

and drill 5's pointer, which is the source's own: it is written after the drill service has started
on a state without one.

A table is cut by whole lines and a record is written in the form it had, so what a drill does not
change stays byte for byte as the tick wrote it.

Everything is made on this machine from the control's downloaded records, and from single objects
fetched into a folder outside the repository; `infra/operate.sh v2-drill-put` uploads it. This
module reads no bucket and no label. It loads neither torch nor lightgbm.
"""

import csv
import hashlib
import io
import json
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import polars as pl

from hmrec.bucket_listing import ListedObject
from hmrec.drills.copies import md5_base64
from hmrec.drills.settings import Drill, DrillsSettings, ScanCheckpoint, StateCopy
from hmrec.tick_v2.layout import release_attempt
from hmrec.tick_v2.monitoring import MONITORING_COLUMNS
from hmrec.tick_v2.records import KILLED, write_task_row
from hmrec.tick_v2.settings import BUYERS

POINTER = "pointer/current.json"
MONITORING, MOVES, CHECKS = (
    "results/monitoring.csv",
    "results/pointer_moves.csv",
    "results/release_checks.csv",
)
REWOUND = (POINTER, MONITORING, MOVES, CHECKS)
SHARD = "S03"  # the middle shard: drills 3, 4 and 9a doctor one shard of five
BLEND_PART, BLEND_RECORD = (
    f"final_test/top12-blend/{SHARD}/part-00000.parquet",
    (f"final_test/top12-blend/{SHARD}.json"),
)
PANEL_RECORD = f"prerank_search/m0-panels/{SHARD}.json"
VECTORS_RECORD = f"prerank/{SHARD}/r12_vectors.json"
TABLE_RECORD, WIDE_RECORD = f"prerank/{SHARD}/table.json", f"ranking/{SHARD}/wide.json"
R12_RECORD, R12_OBJECT = "chains/r12/T4.json", "chains/r12/T4/T4.pt"
R12_TABLE, R12_FILES = "results/chain_r12.csv", "results/final_test_files_c4-chain-r12.csv"
R12_TASK = "weeks/2020-09-23/a1/c4-chain-r12/task.json"
MADE_UP = "flag: made up for drill 6"
MADE_UP_SOURCE = "made up for drill 6 (configs/v2/drills.yaml, doctored_history)"


def sha256_of(content: bytes) -> str:
    """The sha256 of some bytes."""
    return hashlib.sha256(content).hexdigest()


# ---------------------------------------------------------------- tables and records, byte for byte


def table_rows(content: bytes) -> list[tuple[bytes, dict[str, str]]]:
    """The lines of a CSV table after its header, each with its values by column.

    Raises:
        ValueError: If a line has another number of fields than the header.
    """
    lines = io.BytesIO(content).readlines()
    header = next(csv.reader([lines[0].decode("utf-8")]))
    rows = []
    for line in lines[1:]:
        values = next(csv.reader([line.decode("utf-8")]))
        if len(values) != len(header):
            raise ValueError(f"a line has {len(values)} fields, the header {len(header)}")
        rows.append((line, dict(zip(header, values, strict=True))))
    return rows


def lines_kept(content: bytes, keep: Callable[[dict[str, str]], bool]) -> bytes:
    """The table with its header and only the lines `keep` accepts, each unchanged."""
    header = io.BytesIO(content).readline()
    return header + b"".join(line for line, row in table_rows(content) if keep(row))


def record_bytes(record: Mapping[str, Any]) -> bytes:
    """A record as the tick writes it: indented by two, its keys in their order, a last newline."""
    return (json.dumps(record, indent=2) + "\n").encode("utf-8")


def read_record(content: bytes) -> dict[str, Any]:
    """A record, which must be written in the tick's form (so that only the change changes it).

    Raises:
        ValueError: If writing it again would not give the same bytes.
    """
    record = json.loads(content)
    if not isinstance(record, dict) or record_bytes(record) != content:
        raise ValueError("the record is not in the form the tick writes")
    return record


def with_fields(content: bytes, **fields: Any) -> bytes:
    """The record with these fields changed; each must exist already.

    Raises:
        ValueError: If the record has no such field.
    """
    record = read_record(content)
    missing = [name for name in fields if name not in record]
    if missing:
        raise ValueError(f"the record has no field {missing}")
    return record_bytes({**record, **fields})


# ---------------------------------------------------------------- the state before K's o8-publish


@dataclass(frozen=True)
class Originals:
    """Where the originals are on this machine.

    Attributes:
        records: The folders of downloaded records, each as <folder>/<state name>/<key>.
        fetched: Single objects fetched for a drill, outside the repository, the same way.
    """

    records: tuple[Path, ...]
    fetched: Path

    def read(self, state: str, key: str) -> bytes:
        """The bytes of an object, from the records or from what was fetched.

        Raises:
            FileNotFoundError: If no folder holds it.
        """
        for folder in (*self.records, self.fetched):
            path = folder / state / key
            if path.is_file():
                return path.read_bytes()
        raise FileNotFoundError(f"{state}/{key} is neither downloaded nor fetched")


def pointer_after(moves: bytes, release: str) -> bytes:
    """The pointer's text after the last move to a release: its row of pointer_moves.csv.

    Raises:
        ValueError: If the table has no move to that release.
    """
    rows = [row for _, row in table_rows(moves) if row["release"] == release]
    if not rows:
        raise ValueError(f"no pointer move to {release}")
    return (json.dumps(rows[-1], indent=2, sort_keys=True) + "\n").encode("utf-8")


def rewound(originals: Originals, settings: DrillsSettings) -> dict[str, bytes]:
    """The four files as they were before o8-publish at K, with c2-evaluate's rows of K kept."""
    control = settings.control
    anchor = control.release[:10]
    tables = {key: originals.read(control.pipeline, key) for key in (MONITORING, MOVES, CHECKS)}
    return {
        POINTER: pointer_after(tables[MOVES], control.previous),
        # o8-publish's rows are full-customer rows; c2-evaluate's of the same anchor are buyers'.
        MONITORING: lines_kept(
            tables[MONITORING],
            lambda row: row["anchor"] != anchor or row["mode"] == BUYERS,
        ),
        MOVES: lines_kept(tables[MOVES], lambda row: row["release"] != control.release),
        CHECKS: lines_kept(tables[CHECKS], lambda row: row["release"] != control.release),
    }


def before_k(monitoring: bytes, anchor: str) -> bytes:
    """The monitoring table without any row of the K tick."""
    return lines_kept(monitoring, lambda row: row["anchor"] != anchor)


def check_rewound(
    files: Mapping[str, bytes], after_t4: Mapping[str, ListedObject], anchor: str
) -> None:
    """The rewound files are the ones the smoke had right after its T4 tick, by size and md5.

    c2-evaluate's rows of K came later, so the monitoring table is compared without them.

    Raises:
        ValueError: Naming the files that differ.
    """
    earlier = {**files, MONITORING: before_k(files[MONITORING], anchor)}
    wrong = [
        key for key in REWOUND
        if (len(earlier[key]), md5_base64(earlier[key]))
        != (after_t4[key].size_bytes, after_t4[key].md5)
    ]  # fmt: skip
    if wrong:
        raise ValueError(f"not the files of the state after its T4 tick: {wrong}")


# ---------------------------------------------------------------- what each drill makes wrong


def one_article_less(part: bytes) -> bytes:
    """A Top-12 part without the last article of its first customer (drill 3)."""
    frame = pl.read_parquet(io.BytesIO(part)).with_row_index("row")
    first = frame.filter(pl.col("query_id") == frame["query_id"][0])
    kept = frame.filter(pl.col("row") != first["row"].max()).drop("row")
    buffer = io.BytesIO()
    kept.write_parquet(buffer)
    return buffer.getvalue()


def refused_by_rows(originals: Originals, work: str) -> dict[str, bytes]:
    """Drill 3: 11 articles for one customer, and the record of that folder with the new sha256."""
    part = one_article_less(originals.read(work, BLEND_PART))
    record = read_record(originals.read(work, BLEND_RECORD))
    files = {**record["files"], Path(BLEND_PART).name: sha256_of(part)}
    return {BLEND_PART: part, BLEND_RECORD: record_bytes({**record, "files": files})}


def refused_by_models(originals: Originals, settings: DrillsSettings) -> dict[str, bytes]:
    """Drill 4: one shard's panel names the pre-ranker of the T4 release."""
    control = settings.control
    theirs = json.loads(originals.read(control.t4_work, "prerank_search/m0-panels/S03.json"))
    panel = originals.read(control.k_work, PANEL_RECORD)
    return {PANEL_RECORD: with_fields(panel, model_sha256=theirs["model_sha256"])}


def refused_by_trace(
    originals: Originals, work: str, checkpoint: ScanCheckpoint
) -> dict[str, bytes]:
    """Drill 9a: one shard's vectors, table and wide table name another R12 checkpoint.

    The three records agree with one another, so only the release's trace can see it.
    """
    vectors = with_fields(
        originals.read(work, VECTORS_RECORD),
        model=f"{checkpoint.after}/{Path(checkpoint.file).name}",
        model_sha256=checkpoint.sha256,
    )
    table = read_record(originals.read(work, TABLE_RECORD))
    r12 = {"record_sha256": sha256_of(vectors), "model_sha256": checkpoint.sha256}
    sources = {**table["sources"], "r12": r12}
    table_bytes = record_bytes({**table, "sources": sources})
    wide = with_fields(
        originals.read(work, WIDE_RECORD), made_from=sha256_of(table_bytes), sources=sources
    )
    return {VECTORS_RECORD: vectors, TABLE_RECORD: table_bytes, WIDE_RECORD: wide}


def replaced(content: bytes, old: str, new: str) -> bytes:
    """The table with one value replaced wherever it stands.

    Raises:
        ValueError: If the old value is not there.
    """
    text = content.decode("utf-8")
    if old not in text:
        raise ValueError(f"the table does not hold {old}")
    return text.replace(old, new).encode("utf-8")


def stale_everywhere(
    originals: Originals, settings: DrillsSettings, checkpoint: ScanCheckpoint, size: int
) -> tuple[dict[str, bytes], dict[str, bytes]]:
    """Drills 9b and 10: every record of the update of T4 names a stale checkpoint.

    The update's own facts (its parent, its steps, its loss) stay the true update's: this is what a
    state looks like when the right job ran and the wrong file was kept.

    Args:
        originals: The control's records.
        settings: The drills' settings.
        checkpoint: The checkpoint that takes the update's place (Chosen).
        size: Its size in bytes.

    Returns:
        (the pipeline state's file, the work state's files).
    """
    control = settings.control
    record = read_record(originals.read(control.k_work, R12_RECORD))
    ((name, true_sha256),) = record["files"].items()
    stale = record_bytes({**record, "files": {name: checkpoint.sha256}})
    files = originals.read(control.k_work, R12_FILES)
    (true_row,) = [row for _, row in table_rows(files)]
    true_size = f",{true_sha256},{true_row['bytes']}"
    work = {
        R12_RECORD: stale,
        R12_TABLE: replaced(originals.read(control.k_work, R12_TABLE), true_sha256,
                            checkpoint.sha256),
        R12_FILES: replaced(files, true_size, f",{checkpoint.sha256},{size}"),
    }  # fmt: skip
    task = read_record(originals.read(control.pipeline, R12_TASK))
    entries = []
    for entry in task["files"]:
        if entry["key"].endswith(R12_OBJECT):
            entry = {**entry, "sha256": checkpoint.sha256, "bytes": size}
        else:
            entry = {**entry, "sha256": sha256_of(stale), "bytes": len(stale)}
        entries.append(entry)
    return {R12_TASK: record_bytes({**task, "files": entries})}, work


def made_up_weeks(monitoring: bytes, drill: Drill, anchor: str, written_at: str) -> bytes:
    """Drill 6: the table before the K tick, with four made-up weeks of one signal.

    The state holds no earlier labelled week, so the whole history is made up: T4's own value (from
    the K tick's row) times the config's factor, and a raised flag in the last two weeks.

    Args:
        monitoring: The control's monitoring table, with the K tick's rows.
        drill: Drill 6's settings.
        anchor: K's anchor.
        written_at: The time the rows are written with.

    Raises:
        ValueError: If the K tick has not exactly one labelled row of the signal, or a week of the
            config is not before it.
    """
    history = drill.raw["doctored_history"]
    signal = str(history["signal"])
    (value_row,) = [
        row for _, row in table_rows(monitoring)
        if row["anchor"] == anchor and row["signal"] == signal and row["mode"] == BUYERS
    ]  # fmt: skip
    flagged = {str(week) for week in history["flagged"]}
    weeks = {str(week): float(factor) for week, factor in history["weeks"].items()}
    if not flagged <= set(weeks) or max(weeks) >= anchor:
        raise ValueError(f"the made-up weeks are before {anchor}, the flagged ones among them")
    names = {str(week): name for week, name in WEEK_AT_ANCHOR.items()}
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    for week in sorted(weeks):
        made = {
            **value_row,
            "recorded_at_utc": written_at,
            "anchor": week,
            "week": names[week],
            "value": repr(float(value_row["value"]) * weeks[week]),
            "raised": MADE_UP if week in flagged else value_row["raised"],
            "source": MADE_UP_SOURCE,
        }
        writer.writerow([made[column] for column in MONITORING_COLUMNS])
    return before_k(monitoring, anchor) + buffer.getvalue().encode("utf-8")


def made_up_tries(drill: Drill, settings: DrillsSettings) -> dict[str, bytes]:
    """The tick_cost check: the rows of tries at K that never ran, recorded as killed.

    A killed try has no measured time, so the tick counts it at its task's whole time limit, and a
    run of its own at the run's fee (hmrec.tick_v2.signals.cost_signals). The rows are written by
    the tick's own writer, into a temporary folder.
    """
    made = drill.raw["made_up_tries"]
    release = settings.control.release
    row = {"anchor": release[:10], "attempt": str(release_attempt(release)[1]), "status": KILLED,
           "run": str(made["run"]), "seconds": "", "detail": str(made["detail"]),
           "git_commit": settings.images.commit}  # fmt: skip
    with tempfile.TemporaryDirectory() as folder:
        results = Path(folder) / "results"
        written = [write_task_row(results, {**row, "unit": str(unit)}, f"{unit}-{number}")
                   for number, unit in enumerate(made["units"], start=1)]  # fmt: skip
        return {path.relative_to(folder).as_posix(): path.read_bytes() for path in written}


# The week the rows of an anchor name: a labelled row, too, carries the week that OPENS at the
# anchor (the smoke's rows of 2020-09-23 say K), so the four earlier anchors carry T1 to T4.
WEEK_AT_ANCHOR = {
    date(2020, 9, 23) - timedelta(days=7 * back): name
    for back, name in enumerate(("K", "T4", "T3", "T2", "T1"))
}


def cut_transactions(transactions: pl.LazyFrame, day_zero: date, last_day: date) -> pl.DataFrame:
    """Drill 1: the purchase lines a delivery that stopped after `last_day` would hold.

    Every line up to and including last_day, in the file's order, through the tick's own reader of
    a history (hmrec.tick_v2.inputs.all_before: [day zero, the day after last_day)).

    Args:
        transactions: The processed transactions (scan_processed_parquet).
        day_zero: Day 0 of t_dat_day.
        last_day: The last day the file keeps.
    """
    from hmrec.tick_v2.inputs import all_before  # noqa: PLC0415

    return all_before(transactions, last_day + timedelta(days=1), day_zero)


# ---------------------------------------------------------------- all files of a drill


@dataclass(frozen=True)
class Chosen:
    """What drills 9b and 10 put in the update's place: a kept checkpoint and its file's size."""

    checkpoint: ScanCheckpoint
    size: int


def updates_parent(drill: Drill, settings: DrillsSettings, originals: Originals) -> Chosen:
    """Drill 10's checkpoint: the file that the control's update of T4 started from.

    Raises:
        ValueError: If the config's checkpoint is not that update's parent (sha256).
    """
    stale = drill.raw["stale"]
    (checkpoint,) = [one for one in settings.scan.checkpoints if one.predicts == stale["predicts"]]
    parent = read_record(originals.read(settings.control.k_work, R12_RECORD))["parent_sha256"]
    if parent != checkpoint.sha256:
        raise ValueError(f"the update started from {parent}, not from {checkpoint.file}")
    return Chosen(checkpoint, int(stale["size_bytes"]))


def written_files(
    drill: Drill,
    settings: DrillsSettings,
    originals: Originals,
    written_at: str,
    chosen: Chosen | None = None,
) -> dict[str, dict[str, bytes]]:
    """Suffix of a copied state -> key -> the bytes the drill's tooling writes there.

    Args:
        drill: The drill.
        settings: The drills' settings.
        originals: The control's records and the fetched objects.
        written_at: The time in drill 6's made-up rows.
        chosen: The checkpoint of drill 9b or 10; None for every other drill.

    Raises:
        ValueError: If the keys are not exactly the ones the config names, or drill 9b or 10 has no
            checkpoint.
    """
    control = settings.control
    work = f"-{control.k_work.removeprefix(control.pipeline + '-')}"
    files: dict[str, dict[str, bytes]] = {}
    if any(set(REWOUND) <= set(copy.written) for copy in drill.copies):
        files[""] = rewound(originals, settings)
    if drill.key == "3":
        files[work] = refused_by_rows(originals, control.k_work)
    elif drill.key == "4":
        files[work] = refused_by_models(originals, settings)
    elif drill.key == "cost":
        files[""].update(made_up_tries(drill, settings))
    elif drill.key == "5":
        files[""] = {POINTER: originals.read(drill.copy_of("").source, POINTER)}
    elif drill.key == "6":
        full = originals.read(control.pipeline, MONITORING)
        files[""][MONITORING] = made_up_weeks(full, drill, control.release[:10], written_at)
    elif drill.key == "9a":
        after_t3 = settings.scan.checkpoints[0]
        files[work] = refused_by_trace(originals, control.k_work, after_t3)
    elif drill.key in ("9b", "10"):
        if chosen is None:
            raise ValueError(f"drill {drill.key} writes a checkpoint's records: of the one the "
                             "scan chose (9b), or of the update's parent (10)")  # fmt: skip
        task, records = stale_everywhere(originals, settings, chosen.checkpoint, chosen.size)
        files[""].update(task)
        files[work] = records
    check_keys(drill.copies, files)
    return files


def check_keys(copies: tuple[StateCopy, ...], files: Mapping[str, Mapping[str, bytes]]) -> None:
    """The files are exactly the ones the config says the drill writes.

    Raises:
        ValueError: Naming the state whose keys differ.
    """
    for copy in copies:
        made = set(files.get(copy.suffix, {}))
        if made != set(copy.written):
            raise ValueError(f"{copy.suffix or 'the pipeline state'}: the files {sorted(made)} are "
                             f"not the config's {sorted(copy.written)}")  # fmt: skip


def write_out(folder: Path, state: str, files: Mapping[str, bytes]) -> list[Path]:
    """Write one state's files below <folder>/<state>/, each once; the paths written.

    Raises:
        FileExistsError: If one exists (nothing is replaced).
    """
    written = []
    for key, content in files.items():
        path = folder / state / key
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as file:
            file.write(content)
        written.append(path)
    return written
