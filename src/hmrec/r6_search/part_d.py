"""Part D when v2's R6 replaces v1's (v2-s2-m1; docs/proposal.md §5.4; torch side).

Runs only if the stage chain chose v2's R6 (r6_chain_selection.csv of the search's state);
otherwise every function refuses and v1's R6 stays in every respect. The jobs run on the
stage-2 state (settings.stage2_state) and read the search's state (scratch/s2m1-r6):

    generate   one week job per D week (scripts/v2_r6_part_d.py --stage generate --folds Dk,
               --part Dk), writing only the week's files, each with its record last:
                 search/{fold}/r6v2_model/      the model that predicts the week (D1: the base;
                                                D2-D4: the update after the week before)
                 search/{fold}/r6v2_vectors/    its vectors of the week
                 search/{fold}/r6_twotower.v2.parquet
                                                v2's R6 at 700 on A(a), by the torch path
                 search/{fold}/<R7's selected configuration>.r6v2.parquet
                                                R7's selected configuration again, with the
                                                new vectors (R7's default reads no R6 vector)
               v1's R6 files stay as they are.
    evaluate   one job: the D labels (each read recorded first; this module and
               hmrec.r6_search.measure are the package's two readers of label sets), and
               v2-s2-m0's measurement again with v2's R6 at its reference quota in the base:
               per channel of R7-R11 the default and the selected configuration, and whether
               the selected one would still replace the default by the rule. Writes
               search_r6v2_configurations.csv and search_r6v2_selection.csv once. It changes
               nothing: if a selection would change, the user decides.

Torch side; no lightgbm.
"""

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml

from hmrec.config import (
    load_catalog_config,
    load_queries_config,
    load_selection_rule,
)
from hmrec.data.catalog import build_catalog
from hmrec.data.metadata import scan_processed_parquet
from hmrec.data_manifest import read_data_manifest
from hmrec.eval.d_week_labels import load_d_week_answers
from hmrec.eval.label_access import R6_PART_D_LABELS_PURPOSE
from hmrec.eval.slices import article_freshness_slices, user_history_slices
from hmrec.gpu_compute.scoring import candidates_from_vectors_torch
from hmrec.locks import ALL_CHANNELS, R6_CHANNEL
from hmrec.logging_utils import get_logger
from hmrec.paths import RecallDiagnosisPaths
from hmrec.r6_search.context import SearchRun
from hmrec.r6_search.records import (
    LABEL_ACCESS_TABLE,
    SOURCE_BASE,
    commit_folder,
    output_is_done,
    part_table_file,
    verified_folder,
)
from hmrec.r6_search.select import NO_EPOCH, read_table
from hmrec.r6_search.stages import (
    CHAIN_SELECTION_TABLE,
    SELECTION_COLUMNS,
    V2_CHAIN,
    chain_parts,
)
from hmrec.r6_search.train import checkpoint_name
from hmrec.recall.base import write_candidates
from hmrec.recall.build import twotower_chunks
from hmrec.recall.inputs import build_recall_inputs, load_shared_tables
from hmrec.recall.twotower.infer import TWOTOWER_SPEC
from hmrec.recall_diagnosis.records import (
    move_into_place,
    read_week_queries,
    verified_step_file,
    write_new_table,
)
from hmrec.recall_search.measure import WeekMeasures, measure_week, week_labels
from hmrec.recall_search.records import file_hashes, verified_output, write_record
from hmrec.recall_search.select import beats, configuration_values
from hmrec.recall_search.settings import (
    Configuration,
    SearchSettings,
    load_search_settings,
    search_configurations,
)
from hmrec.recall_v2.content import load_content_embeddings
from hmrec.recall_v2.inputs import load_v2_tables, week_inputs
from hmrec.recall_v2.r7_coldstart import R7ColdStartChannel
from hmrec.recall_v2.settings import R7Config
from hmrec.vectors import UserItemVectors, load_vectors

LOGGER = get_logger("r6_search.part_d")
R6_V2 = "r6_twotower.v2"
MODEL_FOLDER = "r6v2_model"
VECTORS_FOLDER = "r6v2_vectors"
R7 = "r7_coldstart"
R6V2_SUFFIX = ".r6v2"
CONFIGURATIONS_TABLE = "search_r6v2_configurations"
SELECTION_TABLE = "search_r6v2_selection"
RECENT_PURCHASE_DAYS = 30
TWOTOWER_SOURCE = "twotower"
CONFIGURATION_COLUMNS = (
    "channel", "name", "role", "statistic", "weekly", "new_article", "no_history",
    "rows_per_query", "unique_per_query",
)  # fmt: skip
SELECTION_COLUMNS_D = (
    "channel", "default", "selected", "measured_as", "statistic_default", "statistic_selected",
    "relative", "weeks_better", "still_selected",
)  # fmt: skip


@dataclass(frozen=True)
class PartDRun:
    """A job of part D.

    Attributes:
        search: The search's run (its paths: the search's state, read only here).
        stage2: The stage-2 state (written: the week's files and the tables).
        selected: configs/v2/recall_selected.yaml as read.
    """

    search: SearchRun
    stage2: RecallDiagnosisPaths
    selected: dict[str, Any]


def require_replacement(run: SearchRun) -> None:
    """Refuse unless the stage chain chose v2's R6.

    Raises:
        ValueError: If v1's R6 stays (or the chain stage has not run).
    """
    rows = read_table(run.paths.diagnosis_table_file(CHAIN_SELECTION_TABLE), SELECTION_COLUMNS)
    if rows[0]["chosen"] != V2_CHAIN:
        raise ValueError("v1's R6 stays (r6_chain_selection.csv): part D generates nothing")


def load_part_d(run: SearchRun) -> PartDRun:
    """The part-D job after the check that v2's R6 replaces v1's."""
    require_replacement(run)
    selected = yaml.safe_load(run.paths.recall_selected_file.read_text(encoding="utf-8"))
    return PartDRun(run, run.stage2, selected)


def selected_name(part: PartDRun, channel: str) -> str:
    """The configuration v2-s2-m0 selected for a channel (configs/v2/recall_selected.yaml)."""
    return str(part.selected["channels"][channel]["selected"])


def default_name(part: PartDRun, channel: str) -> str:
    """The channel's default configuration."""
    return str(part.selected["channels"][channel]["default"])


# ---------------------------------------------------------------- generate (one week)


def week_source(part: PartDRun, fold: str) -> tuple[Path, Path]:
    """(the model file, the vectors folder) of v2's R6 predicting `fold`, both checked."""
    run = part.search
    for key in chain_parts(run):
        week, source, option, epoch = key
        if week != fold:
            continue
        if source == SOURCE_BASE:
            folder = verified_folder(run.paths.r6_model_dir(option))
            vectors = run.paths.r6_vectors_dir(option, epoch, fold)
            return folder / checkpoint_name(epoch), verified_folder(vectors)
        if epoch != NO_EPOCH:
            raise ValueError(f"an update chain has no epoch, got {key}")
        models = verified_folder(run.paths.r6_update_dir(option))
        trained = previous_week(run, fold)
        return models / f"{trained}.pt", verified_folder(
            run.paths.r6_update_vectors_dir(option, fold)
        )
    raise ValueError(f"{fold} is not a week of v2's R6")


def previous_week(run: SearchRun, fold: str) -> str:
    """The week before `fold` among the search's weeks."""
    position = run.settings.folds.index(fold)
    return run.settings.folds[position - 1]


def copy_folder(files: list[Path], staged: Path, target: Path, fields: dict[str, Any]) -> None:
    """Copy files into a staging folder, then commit them as one output (record last)."""
    staged.mkdir(parents=True, exist_ok=False)
    for file in files:
        (staged / file.name).write_bytes(file.read_bytes())
    commit_folder(staged, target, fields)


def write_search_file(paths: RecallDiagnosisPaths, fold: str, name: str, staged: Path) -> None:
    """Move one staged parquet into search/{fold}/{name}.parquet and write its record last."""
    target = paths.search_output_file(fold, name)
    move_into_place(staged, target)
    write_record(paths.search_record_file(fold, name), {"files": file_hashes(target)})


def generate_week(part: PartDRun, fold: str) -> None:
    """The week's model, vectors, v2's R6 at 700 and R7's selected configuration again."""
    run, stage2 = part.search, part.stage2
    week_dir = stage2.search_week_dir(fold)
    staging = stage2.search_staging_dir(run.run_id) / fold
    model_file, vectors_dir = week_source(part, fold)
    if not output_is_done(week_dir / MODEL_FOLDER):
        copy_folder(
            [model_file], staging / "model", week_dir / MODEL_FOLDER, {"from": model_file.name}
        )
    if not output_is_done(week_dir / VECTORS_FOLDER):
        files = sorted(vectors_dir.iterdir())
        copy_folder(files, staging / "vectors", week_dir / VECTORS_FOLDER, {"fold": fold})
    vectors = load_vectors(verified_folder(week_dir / VECTORS_FOLDER), TWOTOWER_SOURCE, fold)
    queries = read_week_queries(stage2, fold)
    shared = load_shared_tables(run.paths, run.preprocess)
    inputs = build_recall_inputs(
        shared,
        run.manifest.get(fold),
        run.preprocess,
        load_catalog_config(run.paths.catalog_config_file),
    )
    settings = load_search_settings(run.paths.recall_search_config_file)
    if not stage2.search_record_file(fold, R6_V2).exists():
        chunks = twotower_chunks(run.base)
        quota = settings.max_cutoffs[R6_CHANNEL]
        candidates = candidates_from_vectors_torch(
            queries, vectors, inputs.active_pool, quota, chunks.score_queries, chunks.pairs,
            TWOTOWER_SPEC, torch.device("cpu"),
        )  # fmt: skip
        staged = staging / f"{R6_V2}.parquet"
        write_candidates(candidates, TWOTOWER_SPEC, quota, staged, overwrite=False)
        write_search_file(stage2, fold, R6_V2, staged)
    r7_name = selected_name(part, R7) + R6V2_SUFFIX
    if not stage2.search_record_file(fold, r7_name).exists():
        generate_r7(part, fold, vectors, settings, staging / f"{r7_name}.parquet")
        write_search_file(stage2, fold, r7_name, staging / f"{r7_name}.parquet")


def configuration(settings: SearchSettings, name: str) -> Configuration:
    """A configuration of the search by its name.

    Raises:
        ValueError: If there is none.
    """
    for item in search_configurations(settings):
        if item.name == name:
            return item
    raise ValueError(f"{name!r} is not a configuration of the recall search")


def generate_r7(
    part: PartDRun, fold: str, vectors: UserItemVectors, settings: SearchSettings, staged: Path
) -> None:
    """R7's selected configuration with v2's R6 vectors, written to `staged`."""
    run = part.search
    config = configuration(settings, selected_name(part, R7)).config
    if not isinstance(config, R7Config):
        raise ValueError(f"{selected_name(part, R7)} is not a configuration of R7")
    departments = departments_file(run)
    tables = load_v2_tables(run.paths, run.preprocess, departments)
    inputs = week_inputs(
        tables,
        run.manifest.get(fold),
        run.preprocess,
        load_catalog_config(run.paths.catalog_config_file),
    )
    paths = run.paths
    embeddings = load_content_embeddings(
        paths.image_embeddings_by_idx_file, paths.text_embeddings_by_idx_file,
        paths.image_embedding_mask_file, run.preprocess.embeddings, inputs.articles.height,
    )  # fmt: skip
    chunking = run.base.chunking
    channel = R7ColdStartChannel(
        config, embeddings, vectors, chunking.dense_score_query_chunk_size, "cpu",
        chunking.pair_chunk_size,
    )  # fmt: skip
    candidates = channel.generate(read_week_queries(part.stage2, fold), inputs)
    write_candidates(
        candidates, channel.output_spec, settings.max_cutoffs[R7], staged, overwrite=False
    )


def departments_file(run: SearchRun) -> Path:
    """The departments table of the inputs (configs/v2/article_departments_manifest.json)."""
    entries = read_data_manifest(run.paths.article_departments_manifest_file)
    if len(entries) != 1:
        raise ValueError("the departments manifest must list one file")
    return run.paths.inputs_file(entries[0].path)


# ---------------------------------------------------------------- evaluate


def measured_names(part: PartDRun) -> dict[str, tuple[str, str]]:
    """File name -> (channel, role) of everything measured: defaults and selected of R7-R11.

    R7's selected configuration is measured as its file with v2's vectors.
    """
    names: dict[str, tuple[str, str]] = {}
    for channel in (
        "r7_coldstart",
        "r8_category_pop",
        "r9_content_active",
        "r10_transition",
        "r11_trending",
    ):
        names[default_name(part, channel)] = (channel, "default")
        selected = selected_name(part, channel)
        if selected != default_name(part, channel):
            measured = selected + R6V2_SUFFIX if channel == R7 else selected
            names[measured] = (channel, "selected")
    return names


def measure_week_again(part: PartDRun, fold: str, settings: SearchSettings) -> WeekMeasures:
    """One week's labels (recorded first) and the measures with v2's R6 in the base."""
    run, stage2 = part.search, part.stage2
    paths, preprocess = run.paths, run.preprocess
    metadata = paths.processed_metadata_file
    transactions = scan_processed_parquet(paths.transactions_file, metadata, preprocess)
    catalog = build_catalog(scan_processed_parquet(paths.articles_file, metadata, preprocess))
    week = run.manifest.get(fold)
    answers = load_d_week_answers(
        transactions, catalog, week, run.manifest, preprocess.day_zero,
        load_queries_config(paths.queries_config_file).query_id_fold_offset,
        part_table_file(stage2, LABEL_ACCESS_TABLE, "r6v2"),
        {"run_id": run.run_id, "script": run.script, "git_commit": run.stamp.git_commit},
        purpose=R6_PART_D_LABELS_PURPOSE,
    )  # fmt: skip
    articles = article_freshness_slices(
        answers.labels, transactions, week.anchor, preprocess.day_zero, settings.new_article_days
    )
    users = user_history_slices(
        answers.queries, transactions, week.anchor, preprocess.day_zero, RECENT_PURCHASE_DAYS
    )
    labels = week_labels(answers.queries, answers.labels, articles, users)
    base_files = {channel: verified_step_file(stage2, fold, channel) for channel in ALL_CHANNELS}
    base_files[R6_CHANNEL] = verified_output(stage2, fold, R6_V2)
    files = {name: verified_output(stage2, fold, name) for name in measured_names(part)}
    return measure_week(
        labels,
        base_files,
        settings.reference_quotas,
        files,
        R6_CHANNEL,
        set(),
        settings.query_chunk_size,
    )


def run_evaluation_again(part: PartDRun) -> list[dict[str, str]]:
    """The evaluation of v2-s2-m0 again with v2's R6 in the base; returns the selection rows."""
    run = part.search
    started = time.perf_counter()
    settings = load_search_settings(run.paths.recall_search_config_file)
    rule = load_selection_rule(run.paths.selection_rule_file)
    # The search's weeks (D1-D4, the weeks of v2-s2-m0's evaluation).
    weeks = [measure_week_again(part, fold, settings) for fold in run.settings.folds]
    names = measured_names(part)
    values = {
        name: configuration_values(
            Configuration(name, channel, role, (), ""), weeks, settings.ladder(channel), False
        )
        for name, (channel, role) in names.items()
    }
    configuration_rows = [
        {"channel": names[name][0], "name": name, "role": names[name][1],
         "statistic": repr(value.pooled), "weekly": " ".join(repr(w) for w in value.weekly),
         "new_article": repr(value.new_article), "no_history": repr(value.no_history),
         "rows_per_query": repr(value.rows_per_query),
         "unique_per_query": repr(value.unique_per_query)}
        for name, value in values.items()
    ]  # fmt: skip
    selection_rows = []
    for channel in (
        "r7_coldstart",
        "r8_category_pop",
        "r9_content_active",
        "r10_transition",
        "r11_trending",
    ):
        default, selected = default_name(part, channel), selected_name(part, channel)
        if selected == default:
            continue
        measured = selected + R6V2_SUFFIX if channel == R7 else selected
        candidate, reference = values[measured], values[default]
        better = sum(c > d for c, d in zip(candidate.weekly, reference.weekly, strict=True))
        relative = (
            (candidate.pooled - reference.pooled) / reference.pooled
            if reference.pooled
            else float("nan")
        )
        selection_rows.append({
            "channel": channel, "default": default, "selected": selected, "measured_as": measured,
            "statistic_default": repr(reference.pooled),
            "statistic_selected": repr(candidate.pooled),
            "relative": repr(relative), "weeks_better": str(better),
            "still_selected": "yes" if beats(candidate, reference, rule) else "no",
        })  # fmt: skip
    write_new_table(
        part.stage2.diagnosis_table_file(CONFIGURATIONS_TABLE),
        CONFIGURATION_COLUMNS,
        configuration_rows,
    )
    write_new_table(
        part.stage2.diagnosis_table_file(SELECTION_TABLE), SELECTION_COLUMNS_D, selection_rows
    )
    LOGGER.info(
        "the evaluation again: %d channels in %.1f s",
        len(selection_rows),
        time.perf_counter() - started,
    )
    return selection_rows
