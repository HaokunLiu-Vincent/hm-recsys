"""The two cloud parts of drill 9b (docs/mlops_v2.md §15; scripts/v2_drill_scan.py).

They run from m4's own image, each as a job of its own, on a state of their own
(configs/v2/drills.yaml, scan.state), and write only its results/:

    scan        stale_scan.csv: the kept checkpoints and the rule's choice (hmrec.drills.scan);
                before the drill's run
    agreement   stale_agreement.csv: how many of the smoke's customers got another Top-12 in the
                drill's K release than in the smoke's, per arm; after the drill's run

Every other state is only read. No label is read, no pipeline runs and no pointer moves. Each part
writes its table and then its own record (drill_part_<part>.csv: seconds, true peak, runtime,
commit), each in one write; a part with its record is not run again. This module loads neither
torch nor lightgbm.
"""

import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from hmrec.config import load_preprocess_config
from hmrec.csv_records import append_rows
from hmrec.data.metadata import scan_processed_parquet
from hmrec.drills.case import K_WORK
from hmrec.drills.scan import (
    CONTROL,
    SCAN_COLUMNS,
    SCAN_TABLE,
    choose,
    scan_row,
    scan_values,
)
from hmrec.drills.settings import (
    STATES,
    DrillsSettings,
    ScanCheckpoint,
    drills_config_file,
    is_drill_state,
    load_drills,
)
from hmrec.git_state import git_state
from hmrec.gpu_compute.settings import load_gpu_compute_settings
from hmrec.logging_utils import get_logger
from hmrec.memory import read_process_peak_memory
from hmrec.paths import ProjectPaths, RecallDiagnosisPaths
from hmrec.recall_diagnosis.context import V2Process, load_v2_process, new_run_id, use_local_inputs
from hmrec.tick_v2.compare_k import ARTICLE, QUERY, RANK, top12_agreement
from hmrec.tick_v2.read_once import read_columns
from hmrec.tick_v2.records import utc_now
from hmrec.tick_v2.score_limits import read_limits
from hmrec.tick_v2.score_sources import probe_articles, read_definitions
from hmrec.tick_v2.settings import file_sha256
from hmrec.v2_runtime import DEVICE_COLUMNS, RUNTIME_COLUMNS

LOGGER = get_logger("drills.cloud")

SCAN, AGREEMENT = "scan", "agreement"
PARTS = (SCAN, AGREEMENT)
AGREEMENT_TABLE = "stale_agreement.csv"
ARMS = ("lightgbm", "dcnv2", "blend")
AGREEMENT_COLUMNS = ("arm", "state", "against", "customers", "changed", "share", "same_sets",
                     "mean_shared_articles")  # fmt: skip
PART_COLUMNS = ("part", "seconds", "process_max_rss_gb", *RUNTIME_COLUMNS, *DEVICE_COLUMNS,
                "git_commit", "run_id", "finished_at_utc")  # fmt: skip
CPU = "cpu"
READERS = 8  # files read at once from the mount, as the tick reads a shard's parts
# A shard's name. The folder of an arm's Top-12s in a K tick's work state also holds the lists of
# the week it closed (T4), which a copied attempt shares with the smoke.
SHARD = re.compile(r"S\d{2}")


@dataclass(frozen=True)
class CloudJob:
    """One of the two jobs.

    Attributes:
        project: The project's paths (configs/).
        process: The v2 process: its paths, runtime and memory line.
        settings: configs/v2/drills.yaml.
        git_commit: The commit of the image.
    """

    project: ProjectPaths
    process: V2Process
    settings: DrillsSettings
    git_commit: str

    @property
    def results(self) -> Path:
        """{the job's state}/results/."""
        return self.process.paths.state_root / "results"

    def folder(self, key: str) -> Path:
        """A folder from its key below the bucket (read only)."""
        return self.process.paths.state_root.parent.parent / key


def start(project: ProjectPaths, environment: Mapping[str, str]) -> CloudJob:
    """Check the process and its state.

    Raises:
        RuntimeError: On uncommitted code.
        ValueError: If this is no v2 process on the scan's state, or it has a GPU.
    """
    process = load_v2_process(project, environment)
    settings = load_drills(drills_config_file(project))
    commit, dirty = git_state(project.project_root, project.results_root)
    if dirty:
        raise RuntimeError("the drill's jobs run from committed code only")
    if process.paths.state_root != process.paths.other_state_root(
        f"{STATES}/{settings.scan.state}"
    ):
        raise ValueError(f"this job runs on {settings.scan.state}, its own state")
    if process.runtime.device != CPU:
        raise ValueError(f"this job runs on the CPU, not on {process.runtime.device}")
    return CloudJob(project, process, settings, commit)


def run_part(job: CloudJob, part: str, work: Callable[[CloudJob], None]) -> int:
    """Run a part once and write its record last; 0.

    Raises:
        MemoryError: If the process passed the memory line of its machine; no record is written.
    """
    record = job.results / f"drill_part_{part}.csv"
    if record.exists():
        LOGGER.info("%s: done before", part)
        return 0
    started = time.perf_counter()
    work(job)
    seconds = time.perf_counter() - started
    peak, runtime = read_process_peak_memory().process_max_rss_gb, job.process.runtime
    if peak > runtime.memory_limit_gb:
        raise MemoryError(f"{part}: true peak {peak:.2f} GB is above the memory line")
    row = {"part": part, "seconds": repr(seconds), "process_max_rss_gb": repr(peak),
           **runtime.columns(), **runtime.device_columns(), "git_commit": job.git_commit,
           "run_id": new_run_id(part), "finished_at_utc": utc_now()}  # fmt: skip
    append_rows(record, PART_COLUMNS, [row])
    LOGGER.info("%s: done in %.1f s, true peak %.2f GB", part, seconds, peak)
    return 0


# ---------------------------------------------------------------- the scan


def local_paths(job: CloudJob) -> RecallDiagnosisPaths:
    """The job's paths with the inputs read from the local disk, checked against their manifest."""
    folder = load_gpu_compute_settings(job.project.gpu_compute_config_file).local_inputs_folder
    paths, _ = use_local_inputs(job.process.paths, folder)
    return paths


def file_size(job: CloudJob, checkpoint: ScanCheckpoint) -> str:
    """The size of a kept checkpoint's file, after its sha256 was compared with the config's.

    Raises:
        ValueError: If the file is another one: the drill would copy it and name the config's.
    """
    path = job.folder(checkpoint.file)
    if file_sha256(path) != checkpoint.sha256:
        raise ValueError(f"{checkpoint.file} is not the file of configs/v2/drills.yaml")
    return str(path.stat().st_size)


def run_scan(job: CloudJob) -> None:
    """stale_scan.csv: the control, then every kept checkpoint, with the rule's choice marked."""
    scan, project = job.settings.scan, job.project
    definitions = read_definitions(project)
    limits = read_limits(project, definitions)
    preprocess, paths = load_preprocess_config(project.preprocess_config_file), local_paths(job)
    transactions = scan_processed_parquet(
        paths.transactions_file, paths.processed_metadata_file, preprocess
    )
    # The purchases of the 28 days before K's anchor, as the K tick sees them.
    probe = probe_articles(transactions, scan.anchor, preprocess.day_zero, definitions.probe)
    before = {source: job.folder(key) for source, key in scan.before.items()}
    control = ScanCheckpoint(CONTROL, "T4", "", "", scan.control)
    rows = []
    for position, checkpoint in enumerate((control, *scan.checkpoints)):
        after = {source: job.folder(key) for source, key in checkpoint.vectors.items()}
        values = scan_values(before, after, probe, definitions)
        size = file_size(job, checkpoint) if checkpoint.file else ""
        rows.append(scan_row(position, checkpoint, size, probe.size, values, limits))
        LOGGER.info("after %s: %s", checkpoint.after, values)
    append_rows(job.results / SCAN_TABLE, SCAN_COLUMNS, choose(rows, scan))


# ---------------------------------------------------------------- the agreement


def top12(job: CloudJob, state: str, arm: str, shards: tuple[str, ...]) -> pl.DataFrame:
    """One arm's Top-12 of every shard of a work state: query_id, article_idx, rank."""
    root = job.folder(f"{STATES}/{state}/final_test/top12-{arm}")
    return pl.concat([read_columns(root / shard, [QUERY, ARTICLE, RANK], READERS)
                      for shard in shards])  # fmt: skip


def agreement_rows(
    job: CloudJob, drill_state: str, shards: tuple[str, ...]
) -> list[dict[str, str]]:
    """One row per arm: the customers whose ordered Top-12 is not the smoke's."""
    mine, theirs = f"{drill_state}{K_WORK}", job.settings.control.k_work
    rows = []
    for arm in ARMS:
        found = top12_agreement(top12(job, mine, arm, shards), top12(job, theirs, arm, shards))
        changed = found.queries - found.in_order
        rows.append({
            "arm": arm, "state": mine, "against": theirs, "customers": str(found.queries),
            "changed": str(changed), "share": repr(changed / found.queries),
            "same_sets": str(found.as_sets), "mean_shared_articles": repr(found.mean_shared),
        })  # fmt: skip
    return rows


def run_agreement(job: CloudJob, drill_state: str) -> None:
    """stale_agreement.csv: the drill's K release against the smoke's, per arm.

    Only the shards are compared: the closed week's lists, in the same folder, would count its
    customers a second time, and always as unchanged.

    Raises:
        ValueError: If the state is no drill's.
    """
    if not is_drill_state(f"{STATES}/{drill_state}"):
        raise ValueError(f"{drill_state} is no drill state")
    folder = job.folder(f"{STATES}/{job.settings.control.k_work}/final_test/top12-lightgbm")
    names = sorted(path.stem for path in folder.glob("*.json"))
    shards = tuple(name for name in names if SHARD.fullmatch(name))
    rows = agreement_rows(job, drill_state, shards)
    append_rows(job.results / AGREEMENT_TABLE, AGREEMENT_COLUMNS, rows)
