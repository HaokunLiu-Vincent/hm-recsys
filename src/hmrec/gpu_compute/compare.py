"""The equivalence table of v2-s1-m2: every GPU result against its CPU result.

Reads the candidate files the benchmark jobs wrote into their scratch states and the
frozen files of v2-s1-m1 (the reference state, read only), and the labels of the D
weeks through hmrec.eval.d_week_labels (the read is recorded first; D weeks only).
Writes {state}/results/gpu_equivalence.csv: one row per (comparison, cutoff of the
channel's depth ladder) with hmrec.gpu_compute.equivalence.

The comparisons (arm against reference, both on the same week):

    scoring      torch on the CPU and torch on CUDA against numpy, all three scoring
                 the same vectors (the CPU job's); with the share of queries whose
                 list differs at the maximum cutoff
    fit          R5 fitted by implicit's GPU model, and R5 fitted a second time on the
                 CPU, against the first CPU fit; all three scored with numpy
    fine_tune    the week predicted by the model fine-tuned on CUDA against the one
                 fine-tuned on the CPU
    e2e          R5 and R6 of the GPU end-to-end job against the CPU one
    sanity       the CPU results against the frozen files of v2-s1-m1 (the same code,
                 an earlier job): how far an earlier run of the same machine type lies

An output that a job did not produce (e.g. the GPU fit, if implicit's GPU module
cannot run) has no row; the result lists it.

This module imports neither torch nor lightgbm.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

import polars as pl

from hmrec.config import PreprocessConfig, load_queries_config
from hmrec.csv_records import append_row
from hmrec.data.catalog import build_catalog
from hmrec.data.folds import FoldManifest
from hmrec.data.metadata import scan_processed_parquet
from hmrec.eval.d_week_labels import DWeekAnswers, load_d_week_answers
from hmrec.gpu_compute.equivalence import (
    EQUIVALENCE_COLUMNS,
    equivalence_rows,
    lists_differ_share,
    recall_at_cutoffs,
)
from hmrec.gpu_compute.plan import CANDIDATES_FILE, R5, R6, e2e_name, fine_tune_name, score_name
from hmrec.gpu_compute.records import EQUIVALENCE_TABLE, verified_output_file
from hmrec.gpu_compute.settings import GpuComputeSettings
from hmrec.logging_utils import get_logger
from hmrec.paths import RecallDiagnosisPaths
from hmrec.recall.base import ARTICLE_IDX, QUERY_ID
from hmrec.recall_diagnosis.records import LABEL_ACCESS_TABLE, verified_step_file
from hmrec.recall_diagnosis.settings import RecallDiagnosisSettings
from hmrec.run_records import RunStamp

LOGGER = get_logger("gpu_compute.compare")

EQUIVALENCE_TABLE_COLUMNS = ("run_id", *EQUIVALENCE_COLUMNS, "git_commit")
# The states of the jobs, named on the command line: --state cpu=scratch/s1m2-cpu ...
STATE_KEYS = ("cpu", "gpu", "e2e-cpu", "e2e-gpu")


@dataclass(frozen=True)
class FileRef:
    """A candidate file of one comparison side.

    Attributes:
        label: How the table names it, e.g. "torch-cuda" or "s1m1".
        state: The state key ("states/..." or "scratch/..."), where it lies.
        output: A bench output folder name, or "" for a frozen file of v2-s1-m1.
        file: The file name in the output folder (or the channel, for v2-s1-m1).
    """

    label: str
    state: str
    output: str
    file: str


@dataclass(frozen=True)
class Comparison:
    """One arm against its reference on one week and channel."""

    benchmark: str
    fold: str
    channel: str
    arm: FileRef
    reference: FileRef
    lists_differ: bool


def comparisons(settings: GpuComputeSettings, states: Mapping[str, str]) -> list[Comparison]:
    """Every comparison of the equivalence table, in the order of the table."""
    cpu, gpu = states["cpu"], states["gpu"]
    frozen = settings.reference_state
    found: list[Comparison] = []
    for fold in settings.folds:
        for channel in (R5, R6):
            reference = FileRef(
                "numpy-cpu", cpu, score_name(fold, channel, "cpu", "numpy", "cpu"), CANDIDATES_FILE
            )
            for label, state, device in (("torch-cpu", cpu, "cpu"), ("torch-cuda", gpu, "cuda")):
                output = score_name(fold, channel, "cpu", "torch", device)
                arm = FileRef(label, state, output, CANDIDATES_FILE)
                found.append(Comparison("scoring", fold, channel, arm, reference, True))
            s1m1 = FileRef("s1m1", frozen, "", channel)
            found.append(Comparison("sanity", fold, channel, reference, s1m1, True))
        fit_reference = FileRef(
            "fit-cpu", cpu, score_name(fold, R5, "cpu", "numpy", "cpu"), CANDIDATES_FILE
        )
        for label, state, source in (("fit-cuda", gpu, "cuda"), ("fit-cpu-repeat", cpu, "repeat")):
            arm = FileRef(
                label, state, score_name(fold, R5, source, "numpy", "cpu"), CANDIDATES_FILE
            )
            found.append(Comparison("fit", fold, R5, arm, fit_reference, False))
    week = settings.evaluate_week
    fine_cpu = FileRef("fine-tune-cpu", cpu, fine_tune_name(week, "cpu"), CANDIDATES_FILE)
    fine_cuda = FileRef("fine-tune-cuda", gpu, fine_tune_name(week, "cuda"), CANDIDATES_FILE)
    found.append(Comparison("fine_tune", week, R6, fine_cuda, fine_cpu, False))
    found.append(Comparison("sanity", week, R6, fine_cpu, FileRef("s1m1", frozen, "", R6), False))
    e2e_week = settings.end_to_end_week
    for channel in (R5, R6):
        e2e_cpu = FileRef(
            "e2e-cpu", states["e2e-cpu"], e2e_name(e2e_week, "cpu"), f"{channel}.parquet"
        )
        e2e_gpu = FileRef(
            "e2e-cuda", states["e2e-gpu"], e2e_name(e2e_week, "cuda"), f"{channel}.parquet"
        )
        found.append(Comparison("e2e", e2e_week, channel, e2e_gpu, e2e_cpu, True))
        frozen_file = FileRef("s1m1", frozen, "", channel)
        found.append(Comparison("sanity", e2e_week, channel, e2e_cpu, frozen_file, True))
    return found


def state_paths(paths: RecallDiagnosisPaths, key: str) -> RecallDiagnosisPaths:
    """The paths of another state root of the bucket (read only)."""
    return replace(paths, state_root=paths.other_state_root(key))


def resolve(paths: RecallDiagnosisPaths, ref: FileRef, fold: str) -> Path:
    """The file of one side, after its sha256 was compared with its record.

    Raises:
        FileNotFoundError: If the output does not exist or is not complete.
    """
    other = state_paths(paths, ref.state)
    if ref.output == "":
        return verified_step_file(other, fold, ref.file)
    return verified_output_file(other.bench_output_dir(ref.output), ref.file)


def read_candidates(path: Path) -> pl.DataFrame:
    """The query_id, article_idx and rank columns of a candidate file."""
    return pl.read_parquet(path, columns=[QUERY_ID, ARTICLE_IDX, "rank"])


@dataclass(frozen=True)
class EquivalenceRun:
    """What the equivalence step needs (the paths' inputs may be the local copy)."""

    paths: RecallDiagnosisPaths
    settings: GpuComputeSettings
    diagnosis: RecallDiagnosisSettings
    manifest: FoldManifest
    preprocess: PreprocessConfig
    stamp: RunStamp
    run_id: str
    script: str


def week_answers(run: EquivalenceRun, fold_name: str) -> DWeekAnswers:
    """The labels of one D week (the read is recorded first)."""
    paths = run.paths
    metadata = paths.processed_metadata_file
    transactions = scan_processed_parquet(paths.transactions_file, metadata, run.preprocess)
    articles = (
        scan_processed_parquet(paths.articles_file, metadata, run.preprocess)
        .select("article_idx", "product_code", "product_type_no")
        .collect()
    )
    return load_d_week_answers(
        transactions,
        build_catalog(articles.lazy()),
        run.manifest.get(fold_name),
        run.manifest,
        run.preprocess.day_zero,
        load_queries_config(paths.queries_config_file).query_id_fold_offset,
        paths.diagnosis_table_file(LABEL_ACCESS_TABLE),
        {"run_id": run.run_id, "script": run.script, "git_commit": run.stamp.git_commit},
    )


def run_equivalence(run: EquivalenceRun, states: Mapping[str, str]) -> list[str]:
    """Write the equivalence table; return the comparisons that had a missing side.

    Raises:
        ValueError: If a state key is missing.
    """
    missing_keys = set(STATE_KEYS) - set(states)
    if missing_keys:
        raise ValueError(f"name the states of {sorted(missing_keys)} (--state key=folder/name)")
    table = run.paths.diagnosis_table_file(EQUIVALENCE_TABLE)
    answers: dict[str, DWeekAnswers] = {}
    skipped: list[str] = []
    for comparison in comparisons(run.settings, states):
        name = (
            f"{comparison.benchmark} {comparison.fold} {comparison.channel} {comparison.arm.label}"
        )
        try:
            arm_file = resolve(run.paths, comparison.arm, comparison.fold)
            reference_file = resolve(run.paths, comparison.reference, comparison.fold)
        except FileNotFoundError as error:
            LOGGER.warning("%s: not compared (%s)", name, error)
            skipped.append(name)
            continue
        if comparison.fold not in answers:
            answers[comparison.fold] = week_answers(run, comparison.fold)
        week = answers[comparison.fold]
        query_ids = week.queries[QUERY_ID].to_numpy()
        cutoffs = run.diagnosis.depth_ladders[comparison.channel]
        arm, reference = read_candidates(arm_file), read_candidates(reference_file)
        recall = recall_at_cutoffs(arm, week.labels, query_ids, cutoffs)
        reference_recall = recall_at_cutoffs(reference, week.labels, query_ids, cutoffs)
        differ = (
            lists_differ_share(arm, reference, max(cutoffs)) if comparison.lists_differ else None
        )
        names = {
            "benchmark": comparison.benchmark,
            "fold": comparison.fold,
            "channel": comparison.channel,
            "arm": comparison.arm.label,
            "reference": comparison.reference.label,
        }
        rule = run.settings.rule.max_relative_difference
        for row in equivalence_rows(names, recall, reference_recall, rule, differ):
            fields = {"run_id": run.run_id, **row, "git_commit": run.stamp.git_commit}
            append_row(table, EQUIVALENCE_TABLE_COLUMNS, fields)
        LOGGER.info("%s: compared at %d cutoffs", name, len(cutoffs))
    return skipped
