"""The evaluation of the recall search on D1-D4 (v2-s2-m0; docs/proposal.md §5.3).

One job on the CPU profile, after the four generation jobs (scripts/v2_search_evaluate.py):

  1. per D week, the label sets through hmrec.eval.d_week_labels (D weeks only; each read
     recorded FIRST), the slices (hmrec.eval.slices), and the measurements of every
     configuration, of the deeper R1 and of R4 against the base unions
     (hmrec.recall_search.measure);
  2. the values of every configuration and the rule per channel (hmrec.recall_search.select);
  3. the prefix checks: the new R1 at 200 and R6 on A(a) at 500 against the frozen files
     of v2-s1-m1 (no label);
  4. the overlap of the eleven channels: the six v1 channels at the reference quotas (R6 on
     its selected pool) and the selected configuration of R7-R11 at its maximum (the
     default where the user decides).

Every table is written once into {state}/results/ (hmrec.recall_diagnosis.records.
write_new_table). Only this module of the package reads labels. It imports neither torch
nor lightgbm.
"""

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from hmrec.config import PreprocessConfig, SelectionRule, load_queries_config
from hmrec.csv_records import read_rows
from hmrec.data.catalog import build_catalog
from hmrec.data.folds import FoldManifest
from hmrec.data.metadata import scan_processed_parquet
from hmrec.eval.d_week_labels import load_d_week_answers
from hmrec.eval.label_access import SEARCH_LABELS_PURPOSE
from hmrec.eval.slices import article_freshness_slices, user_history_slices
from hmrec.locks import ALL_CHANNELS, R6_CHANNEL
from hmrec.memory import read_process_peak_memory
from hmrec.paths import RecallDiagnosisPaths
from hmrec.recall_diagnosis.records import (
    LABEL_ACCESS_TABLE,
    verified_step_file,
    write_new_table,
)
from hmrec.recall_search.measure import (
    WeekMeasures,
    chunk_keys,
    contained,
    measure_week,
    week_labels,
)
from hmrec.recall_search.measure import (
    read_rows as read_file_rows,
)
from hmrec.recall_search.records import (
    CONFIGURATION_TABLE,
    DEPTH_TABLE,
    GENERATION_COLUMNS,
    GENERATION_TABLE,
    KEPT_TABLE,
    OVERLAP_TABLE,
    PREFIX_TABLE,
    RUNS_TABLE,
    SELECTION_TABLE,
    keep_output,
    verified_output,
)
from hmrec.recall_search.select import (
    ChannelSelection,
    ConfigurationValues,
    configuration_values,
    select_channel,
)
from hmrec.recall_search.settings import (
    R1,
    R1_STEP,
    SEARCHED,
    Configuration,
    SearchSettings,
    default_of,
    kept_steps,
    search_configurations,
)
from hmrec.run_records import RunStamp
from hmrec.v2_runtime import RUNTIME_COLUMNS, V2Runtime

R4_FROZEN = "r4_itemcf.frozen"
# hmrec.eval.slices needs a recent-purchase window (v2-s1-m1 used 30 days); the slice the
# search reports, "no_history" (no purchase before the anchor), does not depend on it.
RECENT_PURCHASE_DAYS = 30
REFERENCE_ROLE = "reference"


def configuration_columns(folds: Sequence[str]) -> tuple[str, ...]:
    """The columns of search_configurations.csv: one statistic column per week."""
    return (
        "name", "channel", "role", "options", "statistic", *folds, "relative_to_default",
        "weeks_better", "new_article", "no_history", "rows_per_query", "unique_per_query",
        "generation_seconds", "peak_gb",
    )  # fmt: skip


SELECTION_COLUMNS = (
    "channel", "default", "selected", "status", "rule_choice", "slice", "best_on_slice",
    "best_on_new_article", "best_on_no_history", "qualifiers",
)  # fmt: skip
DEPTH_COLUMNS = ("name", "channel", "quota", "alone", "added")
OVERLAP_COLUMNS = ("week", "channel_a", "channel_b", "pairs_a", "pairs_b", "shared")
PREFIX_COLUMNS = (
    "week", "file", "frozen", "quota", "rows_new", "rows_frozen", "same_rows", "only_new",
    "only_frozen",
)  # fmt: skip
RUN_COLUMNS = (
    "run_id",
    "seconds",
    "process_max_rss_gb",
    *RUNTIME_COLUMNS,
    "git_commit",
    "finished_at_utc",
)


@dataclass(frozen=True)
class EvaluationRun:
    """What the evaluation job needs.

    Attributes:
        paths: The inputs and the kept stage-2 state root.
        scratch_paths: The same with the scratch state root (the non-default configurations).
        settings: configs/v2/recall_search.yaml.
        rule: configs/selection_rule.yaml.
        preprocess: configs/preprocess.yaml.
        manifest: The fold manifest.
        runtime: The v2 runtime.
        stamp: The commit of the code.
        run_id: The run.
        script: The script (for the label-access record).
    """

    paths: RecallDiagnosisPaths
    scratch_paths: RecallDiagnosisPaths
    settings: SearchSettings
    rule: SelectionRule
    preprocess: PreprocessConfig
    manifest: FoldManifest
    runtime: V2Runtime
    stamp: RunStamp
    run_id: str
    script: str


def frozen_files(paths: RecallDiagnosisPaths, fold: str) -> dict[str, Path]:
    """The six v1 channels' frozen files of v2-s1-m1, checked against their records."""
    return {channel: verified_step_file(paths, fold, channel) for channel in ALL_CHANNELS}


def output_of(run: EvaluationRun, fold: str, name: str) -> Path:
    """A step's output, checked by sha256, from the state its step wrote into.

    A non-default configuration that was kept after an earlier evaluation is read from
    the kept state.
    """
    if name in kept_steps(run.settings) or run.paths.search_record_file(fold, name).exists():
        return verified_output(run.paths, fold, name)
    return verified_output(run.scratch_paths, fold, name)


def measured_files(run: EvaluationRun, fold: str) -> dict[str, Path]:
    """Every file measured: the configurations, the deeper R1 and R4's frozen file."""
    files = {
        configuration.name: output_of(run, fold, configuration.name)
        for configuration in search_configurations(run.settings)
    }
    files[R1_STEP] = output_of(run, fold, R1_STEP)
    files[R4_FROZEN] = verified_step_file(run.paths, fold, run.settings.r10_comparison)
    return files


def measure_one_week(run: EvaluationRun, fold_name: str) -> WeekMeasures:
    """Read the week's labels (recorded first), its slices, and measure every file."""
    paths, preprocess = run.paths, run.preprocess
    metadata = paths.processed_metadata_file
    transactions = scan_processed_parquet(paths.transactions_file, metadata, preprocess)
    catalog = build_catalog(scan_processed_parquet(paths.articles_file, metadata, preprocess))
    fold = run.manifest.get(fold_name)
    answers = load_d_week_answers(
        transactions,
        catalog,
        fold,
        run.manifest,
        preprocess.day_zero,
        load_queries_config(paths.queries_config_file).query_id_fold_offset,
        paths.diagnosis_table_file(LABEL_ACCESS_TABLE),
        {"run_id": run.run_id, "script": run.script, "git_commit": run.stamp.git_commit},
        purpose=SEARCH_LABELS_PURPOSE,
    )
    day_zero = preprocess.day_zero
    articles = article_freshness_slices(
        answers.labels, transactions, fold.anchor, day_zero, run.settings.new_article_days
    )
    users = user_history_slices(
        answers.queries, transactions, fold.anchor, day_zero, RECENT_PURCHASE_DAYS
    )
    labels = week_labels(answers.queries, answers.labels, articles, users)
    r6_names = {c.name for c in search_configurations(run.settings) if c.channel == R6_CHANNEL}
    return measure_week(
        labels,
        frozen_files(paths, fold_name),
        run.settings.reference_quotas,
        measured_files(run, fold_name),
        R6_CHANNEL,
        r6_names,
        run.settings.query_chunk_size,
    )


def all_values(run: EvaluationRun, weeks: Sequence[WeekMeasures]) -> list[ConfigurationValues]:
    """The values of every configuration over the weeks."""
    found = []
    for configuration in search_configurations(run.settings):
        ladder = run.settings.ladder(configuration.channel)
        base_of_r6 = configuration.channel == R6_CHANNEL
        found.append(configuration_values(configuration, weeks, ladder, base_of_r6))
    return found


def selections(run: EvaluationRun, values: Sequence[ConfigurationValues]) -> list[ChannelSelection]:
    """The rule for every searched channel."""
    result = []
    for channel in SEARCHED:
        mine = [value for value in values if value.channel == channel]
        slice_name = run.settings.channel_slices.get(channel, "")
        result.append(select_channel(mine, run.rule, slice_name))
    return result


def reference_values(
    run: EvaluationRun, weeks: Sequence[WeekMeasures]
) -> list[ConfigurationValues]:
    """The depth of the deeper R1 at its ladder and of R4's frozen file at R10's ladder."""
    r1 = Configuration(R1_STEP, R1, REFERENCE_ROLE, (), "")
    r4 = Configuration(R4_FROZEN, run.settings.r10_comparison, REFERENCE_ROLE, (), "")
    return [
        configuration_values(r1, weeks, run.settings.ladder(R1), False),
        configuration_values(r4, weeks, run.settings.ladder("r10_transition"), False),
    ]


# ---------------------------------------------------------------- tables


def text(value: float) -> str:
    """A float as text (repr keeps every digit; NaN for an empty slice)."""
    return repr(float(value))


def generation_costs(
    paths: RecallDiagnosisPaths, folds: Sequence[str]
) -> dict[str, tuple[float, float]]:
    """Per step: (seconds summed over the weeks, the largest true peak), from the week tables."""
    costs: dict[str, tuple[float, float]] = {}
    for fold in folds:
        rows = read_rows(paths.search_week_table_file(GENERATION_TABLE, fold), GENERATION_COLUMNS)
        for row in rows:
            seconds, peak = costs.get(row["step"], (0.0, 0.0))
            costs[row["step"]] = (
                seconds + float(row["seconds"]),
                max(peak, float(row["process_max_rss_gb"])),
            )
    return costs


def configuration_rows(
    run: EvaluationRun, values: Sequence[ConfigurationValues]
) -> list[dict[str, str]]:
    """One row per configuration (search_configurations.csv)."""
    configurations = search_configurations(run.settings)
    by_name = {configuration.name: configuration for configuration in configurations}
    costs = generation_costs(run.paths, run.settings.folds)
    defaults = {
        channel: next(v for v in values if v.name == default_of(configurations, channel).name)
        for channel in SEARCHED
    }
    rows = []
    for value in values:
        default = defaults[value.channel]
        relative = (
            (value.pooled - default.pooled) / default.pooled if default.pooled else float("nan")
        )
        better = sum(c > d for c, d in zip(value.weekly, default.weekly, strict=True))
        seconds, peak = costs.get(value.name, (float("nan"), float("nan")))
        options = by_name[value.name].options
        rows.append({
            "name": value.name,
            "channel": value.channel,
            "role": value.role,
            "options": " ".join(f"{axis}={option}" for axis, option in options),
            "statistic": text(value.pooled),
            **dict(zip(run.settings.folds, [text(weekly) for weekly in value.weekly], strict=True)),
            "relative_to_default": text(relative),
            "weeks_better": str(better),
            "new_article": text(value.new_article),
            "no_history": text(value.no_history),
            "rows_per_query": text(value.rows_per_query),
            "unique_per_query": text(value.unique_per_query),
            "generation_seconds": text(seconds),
            "peak_gb": text(peak),
        })  # fmt: skip
    return rows


def selection_rows(selected: Sequence[ChannelSelection]) -> list[dict[str, str]]:
    """One row per channel (search_selection.csv)."""
    return [
        {
            "channel": item.channel,
            "default": item.default,
            "selected": item.selected,
            "status": item.status,
            "rule_choice": item.rule_choice,
            "slice": item.slice_name,
            "best_on_slice": item.best_on_slice,
            "best_on_new_article": item.best_on_new_article,
            "best_on_no_history": item.best_on_no_history,
            "qualifiers": " ".join(item.qualifiers),
        }
        for item in selected
    ]


def depth_rows(run: EvaluationRun, values: Sequence[ConfigurationValues]) -> list[dict[str, str]]:
    """Alone and added recall at every quota of the ladder (search_depth.csv)."""
    rows = []
    for value in values:
        ladder_channel = "r10_transition" if value.name == R4_FROZEN else value.channel
        ladder = run.settings.ladder(ladder_channel)
        for quota, alone, added in zip(ladder, value.alone, value.added, strict=True):
            rows.append({
                "name": value.name, "channel": value.channel, "quota": str(quota),
                "alone": text(alone), "added": text(added),
            })  # fmt: skip
    return rows


# ---------------------------------------------------------------- prefix checks (no label)


def week_query_ids(paths: RecallDiagnosisPaths, fold: str) -> np.ndarray:
    """int32, ascending: the week's queries (v2-s1-m1's query list, checked by sha256)."""
    queries = pl.read_parquet(verified_step_file(paths, fold, "queries"))
    return np.sort(queries["query_id"].to_numpy().astype(np.int32))


def chunks_of(query_ids: np.ndarray, size: int) -> list[tuple[int, int]]:
    """(lowest, highest) query_id of each chunk of `size` queries."""
    return [
        (int(query_ids[start]), int(query_ids[min(start + size, len(query_ids)) - 1]))
        for start in range(0, len(query_ids), size)
    ]


def compare_prefix(
    new_file: Path, frozen_file: Path, quota: int, query_ids: np.ndarray, size: int
) -> dict[str, int]:
    """Rows of the new file's prefix rank <= quota against the frozen file, as counts.

    A row is (query_id, article_idx, rank); a row with another rank counts on both sides.
    """
    counts = {"rows_new": 0, "rows_frozen": 0, "same_rows": 0, "only_new": 0, "only_frozen": 0}
    columns = ["query_id", "article_idx", "rank"]
    for low, high in chunks_of(query_ids, size):
        new = read_file_rows(new_file, low, high, quota)
        frozen = read_file_rows(frozen_file, low, high, None)
        counts["rows_new"] += new.height
        counts["rows_frozen"] += frozen.height
        counts["same_rows"] += new.join(frozen, on=columns, how="semi").height
        counts["only_new"] += new.join(frozen, on=columns, how="anti").height
        counts["only_frozen"] += frozen.join(new, on=columns, how="anti").height
    return counts


def prefix_rows(run: EvaluationRun) -> list[dict[str, str]]:
    """The new R1 at 200 and R6 on A(a) at 500 against v2-s1-m1's files, every week."""
    paths, settings = run.paths, run.settings
    r6_default = default_of(search_configurations(settings), R6_CHANNEL).name
    pairs = ((R1_STEP, R1), (r6_default, R6_CHANNEL))
    rows = []
    for fold in settings.folds:
        query_ids = week_query_ids(paths, fold)
        for step, channel in pairs:
            quota = settings.reference_quotas[channel]
            new_file = output_of(run, fold, step)
            frozen_file = verified_step_file(paths, fold, channel)
            counts = compare_prefix(
                new_file, frozen_file, quota, query_ids, settings.query_chunk_size
            )
            rows.append({
                "week": fold, "file": step, "frozen": channel, "quota": str(quota),
                **{key: str(value) for key, value in counts.items()},
            })  # fmt: skip
    return rows


# ---------------------------------------------------------------- overlap of the eleven channels


def kept_name(selection: ChannelSelection) -> str:
    """The selected configuration, or the default where the user decides."""
    return selection.selected or selection.default


def overlap_sources(
    run: EvaluationRun, selected: Sequence[ChannelSelection], fold: str
) -> dict[str, tuple[Path, int]]:
    """Channel -> (file, quota): v1 at the reference quotas, R7-R11 selected at the maximum."""
    paths, settings = run.paths, run.settings
    kept = {item.channel: kept_name(item) for item in selected}
    sources = {
        channel: (verified_step_file(paths, fold, channel), settings.reference_quotas[channel])
        for channel in ALL_CHANNELS
        if channel != R6_CHANNEL
    }
    sources[R6_CHANNEL] = (
        output_of(run, fold, kept[R6_CHANNEL]),
        settings.reference_quotas[R6_CHANNEL],
    )
    for channel in SEARCHED:
        if channel != R6_CHANNEL:
            name = kept[channel]
            sources[channel] = (output_of(run, fold, name), settings.max_cutoffs[channel])
    return sources


def week_overlap(
    sources: Mapping[str, tuple[Path, int]], query_ids: np.ndarray, size: int
) -> dict[tuple[str, str], list[int]]:
    """(a, b) -> [pairs of a, pairs of b, pairs in both], summed over the chunks."""
    names = list(sources)
    totals: dict[tuple[str, str], list[int]] = {
        (a, b): [0, 0, 0] for i, a in enumerate(names) for b in names[i + 1 :]
    }
    for low, high in chunks_of(query_ids, size):
        keys = {
            name: chunk_keys({name: path}, {name: quota}, low, high)
            for name, (path, quota) in sources.items()
        }
        for (a, b), total in totals.items():
            total[0] += keys[a].size
            total[1] += keys[b].size
            total[2] += int(np.count_nonzero(contained(keys[b], keys[a])))
    return totals


def overlap_rows(run: EvaluationRun, selected: Sequence[ChannelSelection]) -> list[dict[str, str]]:
    """Pairwise overlaps per week and pooled (search_overlap.csv)."""
    pooled: dict[tuple[str, str], list[int]] = {}
    rows = []
    for fold in run.settings.folds:
        sources = overlap_sources(run, selected, fold)
        query_ids = week_query_ids(run.paths, fold)
        for (a, b), (pairs_a, pairs_b, shared) in week_overlap(
            sources, query_ids, run.settings.query_chunk_size
        ).items():
            rows.append({"week": fold, "channel_a": a, "channel_b": b, "pairs_a": str(pairs_a),
                         "pairs_b": str(pairs_b), "shared": str(shared)})  # fmt: skip
            total = pooled.setdefault((a, b), [0, 0, 0])
            for index, value in enumerate((pairs_a, pairs_b, shared)):
                total[index] += value
    for (a, b), (pairs_a, pairs_b, shared) in pooled.items():
        rows.append({"week": "D1-D4", "channel_a": a, "channel_b": b, "pairs_a": str(pairs_a),
                     "pairs_b": str(pairs_b), "shared": str(shared)})  # fmt: skip
    return rows


# ---------------------------------------------------------------- keeping the selected files

KEPT_COLUMNS = ("week", "name", "sha256", "kept_from")


def keep_configuration(run: EvaluationRun, name: str) -> list[dict[str, str]]:
    """Copy one configuration's files of every week from the scratch state into the kept one."""
    rows = []
    staging = run.paths.search_staging_dir(run.run_id)
    for fold in run.settings.folds:
        record = keep_output(run.scratch_paths, run.paths, fold, name, staging / fold)
        sha256 = next(iter(record["files"].values()))
        rows.append(
            {"week": fold, "name": name, "sha256": sha256, "kept_from": record["kept_from"]}
        )
    return rows


def keep_selected(run: EvaluationRun, selected: Sequence[ChannelSelection]) -> list[dict[str, str]]:
    """Keep every selected configuration that is not a default (the user's channels wait)."""
    rows = []
    kept = kept_steps(run.settings)
    for item in selected:
        if item.selected and item.selected not in kept:
            rows.extend(keep_configuration(run, item.selected))
    return rows


def keep_only(run: EvaluationRun, name: str) -> list[dict[str, str]]:
    """Keep one configuration the user chose after the evaluation; write its rows once.

    Raises:
        ValueError: If the name is not a configuration of the search.
    """
    names = {configuration.name for configuration in search_configurations(run.settings)}
    if name not in names:
        raise ValueError(f"{name!r} is not a configuration of the search")
    rows = keep_configuration(run, name)
    write_tables(run, {f"{KEPT_TABLE}_{name}": (KEPT_COLUMNS, rows)})
    return rows


# ---------------------------------------------------------------- the run


def write_tables(
    run: EvaluationRun, tables: Mapping[str, tuple[Sequence[str], list[dict[str, str]]]]
) -> dict[str, Path]:
    """Write each table once into {state}/results/."""
    written = {}
    for name, (columns, rows) in tables.items():
        path = run.paths.diagnosis_table_file(name)
        write_new_table(path, columns, rows)
        written[name] = path
    return written


def run_evaluation(run: EvaluationRun) -> dict[str, Path]:
    """The whole evaluation (see the module docstring); returns the written tables."""
    started = time.perf_counter()
    weeks = [measure_one_week(run, fold) for fold in run.settings.folds]
    values = all_values(run, weeks)
    selected = selections(run, values)
    references = reference_values(run, weeks)
    tables = {
        CONFIGURATION_TABLE: (
            configuration_columns(run.settings.folds),
            configuration_rows(run, values),
        ),
        SELECTION_TABLE: (SELECTION_COLUMNS, selection_rows(selected)),
        DEPTH_TABLE: (DEPTH_COLUMNS, depth_rows(run, [*values, *references])),
        PREFIX_TABLE: (PREFIX_COLUMNS, prefix_rows(run)),
        OVERLAP_TABLE: (OVERLAP_COLUMNS, overlap_rows(run, selected)),
    }
    written = write_tables(run, tables)
    written.update(write_tables(run, {KEPT_TABLE: (KEPT_COLUMNS, keep_selected(run, selected))}))
    seconds = time.perf_counter() - started
    run_row = {
        "run_id": run.run_id,
        "seconds": repr(seconds),
        "process_max_rss_gb": repr(read_process_peak_memory().process_max_rss_gb),
        **run.runtime.columns(),
        "git_commit": run.stamp.git_commit,
        "finished_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
    }
    written.update(write_tables(run, {RUNS_TABLE: (RUN_COLUMNS, [run_row])}))
    return written
