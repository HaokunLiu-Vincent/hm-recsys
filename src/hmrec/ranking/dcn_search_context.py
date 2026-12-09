"""What a job of phase B of DCNv2 holds (v2-s4-m2; docs/proposal.md §5.12).

A job runs on m2's state (states/s4m2-dcn), next to phase A's outputs, which it reads and never
writes. It holds phase A's context (hmrec.ranking.dcn_context: the paths, m0's context, the
prices) and phase B's settings. Its label reads go through hmrec.ranking.answers with phase B's
purpose, each recorded first in m2's state (results/label_access_{part}.csv).

The sources of the attention's histories (A3) are small functions here, so that a test can give
fakes: the week's query list (the candidates' state's: query_id -> customer_idx), the processed
transactions (lazy, checked against the processed metadata) with the padding index (the
articles' count), and the week's anchor (the fold manifest).

This module imports neither torch nor lightgbm.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import polars as pl

from hmrec.config import SelectionRule, load_selection_rule
from hmrec.data.metadata import scan_processed_parquet
from hmrec.eval.label_access import RANK_DCN_SEARCH_LABELS_PURPOSE
from hmrec.frozen_candidates.job import committed_stamp
from hmrec.gpu_compute.settings import load_gpu_compute_settings
from hmrec.paths import ProjectPaths, RecallDiagnosisPaths
from hmrec.preranking.answers import WeekAnswers
from hmrec.ranking.answers import week_answers
from hmrec.ranking.columns import QUERY_ID
from hmrec.ranking.dcn_context import DcnRun, dcn_run
from hmrec.ranking.dcn_history import CUSTOMER_IDX
from hmrec.ranking.dcn_search_plan import SearchStatus, resolve
from hmrec.ranking.dcn_search_records import SearchBook, load_search_book
from hmrec.ranking.dcn_search_settings import (
    DcnSearchSettings,
    SearchPart,
    load_dcn_search_settings,
)
from hmrec.recall_diagnosis.context import V2Process, load_v2_process, new_run_id, use_local_inputs
from hmrec.recall_diagnosis.records import read_week_queries
from hmrec.run_records import RunStamp


@dataclass(frozen=True)
class DcnSearchRun:
    """One job of phase B.

    Attributes:
        dcn: Phase A's context on the same paths (m2's state, the local inputs).
        settings: configs/v2/ranking_dcnv2_search.yaml.
        rule: configs/selection_rule.yaml.
    """

    dcn: DcnRun
    settings: DcnSearchSettings
    rule: SelectionRule

    @property
    def paths(self) -> RecallDiagnosisPaths:
        """The inputs and m2's state root."""
        return self.dcn.paths

    @property
    def results(self) -> Path:
        """{m2's state}/results/: both phases' tables."""
        return self.dcn.results


def dcn_search_run(
    process: V2Process, paths: RecallDiagnosisPaths, stamp: RunStamp, ids: tuple[str, str]
) -> DcnSearchRun:
    """The context of a job on `paths` (ids: the run id, the script).

    Raises:
        ValueError: If the state is not m2's, or the label purpose of the settings is not the one
            of hmrec.eval.label_access.
    """
    dcn = dcn_run(process, paths, stamp, ids)
    rule = load_selection_rule(paths.selection_rule_file)
    settings = load_dcn_search_settings(paths.ranking_dcn_search_file, paths.project_root, rule)
    if settings.labels_purpose != RANK_DCN_SEARCH_LABELS_PURPOSE:
        raise ValueError("the label purpose of configs/v2/ranking_dcnv2_search.yaml is not "
                         "hmrec.eval.label_access.RANK_DCN_SEARCH_LABELS_PURPOSE")  # fmt: skip
    return DcnSearchRun(dcn, settings, rule)


def start_dcn_search_job(
    project: ProjectPaths, environment: Mapping[str, str], part: str, script: str
) -> DcnSearchRun:
    """Check the process, copy the inputs to the local disk, and build the job's context.

    Raises:
        RuntimeError: On uncommitted code.
        ValueError: If this is not a v2 process on m2's state.
    """
    process = load_v2_process(project, environment)
    stamp = committed_stamp(project)
    folder = load_gpu_compute_settings(project.gpu_compute_config_file).local_inputs_folder
    local, _ = use_local_inputs(process.paths, folder)
    return dcn_search_run(process, local, stamp, (new_run_id(part), script))


def search_book(run: DcnSearchRun) -> SearchBook:
    """Both phases' tables of m2's state."""
    return load_search_book(run.results)


def search_status(run: DcnSearchRun) -> SearchStatus:
    """Where phase B stands, from m2's state's tables."""
    return resolve(run.settings, search_book(run), run.rule)


def require_machine(run: DcnSearchRun, part: SearchPart) -> None:
    """A part runs on its machine type and device.

    Raises:
        ValueError: If the job runs elsewhere.
    """
    runtime = run.dcn.m0.runtime
    if (runtime.machine_type, runtime.device) != (part.machine, part.device):
        raise ValueError(f"{part.name} runs on {part.machine} ({part.device}), not on "
                         f"{runtime.machine_type} ({runtime.device})")  # fmt: skip


def search_answers(run: DcnSearchRun, part: str, target: str) -> WeekAnswers:
    """The target's labels and slices; the read recorded first in label_access_{part}.csv."""
    return week_answers(run.dcn.answers_view, target, (part, run.settings.labels_purpose))


def week_query_customers(run: DcnSearchRun, week: str) -> pl.DataFrame:
    """The week's query list of the candidates' state: query_id, customer_idx (checked)."""
    queries = read_week_queries(run.dcn.m0.stage3.candidates, week)
    return queries.select(QUERY_ID, CUSTOMER_IDX).sort(QUERY_ID)


def history_sources(run: DcnSearchRun) -> tuple[pl.LazyFrame, int, date]:
    """(the processed transactions, the padding index: the articles' count, day 0)."""
    stage3 = run.dcn.m0.stage3
    paths, preprocess = stage3.paths, stage3.preprocess
    metadata = paths.processed_metadata_file
    transactions = scan_processed_parquet(paths.transactions_file, metadata, preprocess)
    articles = scan_processed_parquet(paths.articles_file, metadata, preprocess)
    count = int(articles.select(pl.len()).collect().item())
    return transactions, count, preprocess.day_zero


def week_anchor(run: DcnSearchRun, week: str) -> date:
    """The week's anchor (the fold manifest)."""
    return run.dcn.m0.stage3.manifest.get(week).anchor
