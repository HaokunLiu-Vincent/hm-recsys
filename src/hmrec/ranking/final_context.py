"""What a job of v2-s4-m3 holds (docs/proposal.md §5.13).

A job runs on m3's state (configs/v2/ranking_final.yaml: states/s4m3-final). It reads, never
writes, m0's state (the wide table, the samples, the baselines), m1's (S2-f1's models, records
and kept scores) and m2's (phase A's lgb600 and phase B's models, records and kept scores).

m3 runs m1's and phase B's code unchanged, through two views whose state root is m3's:

    lgb_view   m1's search context (hmrec.ranking.search_context.SearchRun) with m1's settings
               (configs/v2/ranking_search.yaml) and m3's label purpose: hmrec.ranking.lgb_search
               writes m1's tables and folders into m3's state
    dcn_view   phase B's context (hmrec.ranking.dcn_search_context.DcnSearchRun) with phase A's
               and phase B's settings and m3's label purpose: hmrec.ranking.dcn_search_job writes
               phase B's tables and folders into m3's state

Every label read is recorded first in m3's state (results/label_access_{part}.csv) with m3's
purpose.

This module imports neither torch nor lightgbm.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

from hmrec.cloud_costs import V2CloudConfig, load_v2_cloud_config
from hmrec.config import SelectionRule, load_selection_rule
from hmrec.eval.label_access import RANK_FINAL_LABELS_PURPOSE
from hmrec.frozen_candidates.job import committed_stamp
from hmrec.gpu_compute.settings import load_gpu_compute_settings
from hmrec.paths import ProjectPaths, RecallDiagnosisPaths
from hmrec.preranking.answers import WeekAnswers
from hmrec.preranking.context import other_paths
from hmrec.preranking.search_records import usd_per_hour
from hmrec.r6_search.records import output_record
from hmrec.ranking.answers import week_answers
from hmrec.ranking.context import RankingRun
from hmrec.ranking.dcn_context import DcnRun
from hmrec.ranking.dcn_search_context import DcnSearchRun
from hmrec.ranking.dcn_search_records import SearchBook
from hmrec.ranking.dcn_search_settings import DcnSearchSettings, load_dcn_search_settings
from hmrec.ranking.dcn_settings import load_dcn_settings
from hmrec.ranking.final_plan import FinalStatus, resolve
from hmrec.ranking.final_records import (
    MODEL_COLUMNS,
    MODELS,
    PART_COLUMNS,
    PARTS,
    finished_parts,
    load_final_book,
    table_file,
)
from hmrec.ranking.final_settings import FinalPart, FinalSettings, load_final_settings
from hmrec.ranking.job import ranking_run
from hmrec.ranking.records import write_once
from hmrec.ranking.search_context import SearchRun
from hmrec.ranking.search_settings import SearchSettings, load_search_settings
from hmrec.recall_diagnosis.context import V2Process, load_v2_process, new_run_id, use_local_inputs
from hmrec.run_records import RunStamp

RESULTS = "results"


@dataclass(frozen=True)
class FinalRun:
    """One job of m3.

    Attributes:
        paths: The inputs (the local copy) and m3's state root: everything the job writes.
        m0: m0's context on its own state (read only).
        settings: configs/v2/ranking_final.yaml.
        search: m1's settings (configs/v2/ranking_search.yaml).
        phase_b: phase B's settings (configs/v2/ranking_dcnv2_search.yaml, with phase A's).
        rule: configs/selection_rule.yaml.
        prices: configs/v2/cloud.yaml.
    """

    paths: RecallDiagnosisPaths
    m0: RankingRun
    settings: FinalSettings
    search: SearchSettings
    phase_b: DcnSearchSettings
    rule: SelectionRule
    prices: V2CloudConfig

    @property
    def results(self) -> Path:
        """{m3's state}/results/."""
        return self.paths.state_root / RESULTS

    @property
    def m1_paths(self) -> RecallDiagnosisPaths:
        """The inputs with m1's state root (read only)."""
        return other_paths(self.paths, self.settings.lgb_state)

    @property
    def m2_paths(self) -> RecallDiagnosisPaths:
        """The inputs with m2's state root (read only)."""
        return other_paths(self.paths, self.settings.dcn_state)

    @property
    def m0_results(self) -> Path:
        """{m0's state}/results/ (read only)."""
        return self.m0.paths.state_root / RESULTS

    @property
    def slices(self) -> tuple[str, ...]:
        """m1's slices (no-history, new-article)."""
        return self.search.measure.slices

    @property
    def usd_per_hour(self) -> float:
        """The price of the job's machine (configs/v2/cloud.yaml)."""
        return usd_per_hour(self.prices, self.m0.runtime)

    @property
    def lock_file(self) -> Path:
        """configs/v2/rank.lock.yaml (it exists once the lock is committed)."""
        return self.paths.project_root / self.settings.lock.file

    def lgb_view(self) -> SearchRun:
        """m1's search context on m3's state, with m3's label purpose."""
        settings = replace(self.search, state=self.settings.state,
                           label_purpose=self.settings.labels_purpose)  # fmt: skip
        return SearchRun(self.paths, self.m0, settings, self.rule, self.prices)

    def dcn_view(self) -> DcnSearchRun:
        """Phase B's context on m3's state, with m3's label purpose."""
        phase_a = replace(self.phase_b.phase_a, labels_purpose=self.settings.labels_purpose)
        dcn = DcnRun(self.paths, self.m0, self.m1_paths, phase_a, self.slices, self.prices)
        settings = replace(self.phase_b, phase_a=phase_a, state=self.settings.state,
                           labels_purpose=self.settings.labels_purpose)  # fmt: skip
        return DcnSearchRun(dcn, settings, self.rule)


def final_run(
    process: V2Process, paths: RecallDiagnosisPaths, stamp: RunStamp, ids: tuple[str, str]
) -> FinalRun:
    """The context of a job on `paths` (ids: the run id, the script).

    Raises:
        ValueError: If the state is not m3's, the label purpose is not hmrec.eval.label_access's,
            or phase B's settings are not the ones m3's sources name.
    """
    rule = load_selection_rule(paths.selection_rule_file)
    settings = load_final_settings(paths.ranking_final_file, paths.project_root, rule)
    if paths.state_root != paths.other_state_root(settings.state):
        raise ValueError(f"v2-s4-m3 runs on {settings.state}, not on {paths.state_root}")
    if settings.labels_purpose != RANK_FINAL_LABELS_PURPOSE:
        raise ValueError("the label purpose of configs/v2/ranking_final.yaml is not "
                         "hmrec.eval.label_access.RANK_FINAL_LABELS_PURPOSE")  # fmt: skip
    phase_b = load_dcn_search_settings(paths.project_root / settings.sources["dcnv2"].config,
                                       paths.project_root, rule)  # fmt: skip
    if phase_b.phase_a != load_dcn_settings(paths.ranking_dcn_file):
        raise ValueError("phase B's phase A settings differ from configs/v2/ranking_dcnv2.yaml")
    m0 = ranking_run(process, other_paths(paths, settings.ranking_state), stamp, ids)
    search = load_search_settings(paths.project_root / settings.sources["lightgbm"].config)
    return FinalRun(paths, m0, settings, search, phase_b, rule,
                    load_v2_cloud_config(paths.v2_cloud_config_file))  # fmt: skip


def start_final_job(
    project: ProjectPaths, environment: Mapping[str, str], part: str, script: str
) -> FinalRun:
    """Check the process, copy the inputs to the local disk, and build the job's context.

    Raises:
        RuntimeError: On uncommitted code.
        ValueError: If this is not a v2 process on m3's state.
    """
    process = load_v2_process(project, environment)
    stamp = committed_stamp(project)
    folder = load_gpu_compute_settings(project.gpu_compute_config_file).local_inputs_folder
    local, _ = use_local_inputs(process.paths, folder)
    return final_run(process, local, stamp, (new_run_id(part), script))


def final_book(run: FinalRun) -> SearchBook:
    """m2's and m3's DCNv2 tables."""
    return load_final_book(run.m2_paths.state_root / RESULTS, run.results)


def final_status(run: FinalRun) -> FinalStatus:
    """Where m3 stands, from m3's state (and m2's DCNv2 records)."""
    return resolve(run.settings, finished_parts(run.results), final_book(run),
                   (run.rule, run.lock_file.exists()))  # fmt: skip


def require_machine(run: FinalRun, part: FinalPart) -> None:
    """A part runs on its machine type and device.

    Raises:
        ValueError: If the job runs elsewhere.
    """
    runtime = run.m0.runtime
    if (runtime.machine_type, runtime.device) != (part.machine, part.device):
        raise ValueError(f"{part.name} runs on {part.machine} ({part.device}), not on "
                         f"{runtime.machine_type} ({runtime.device})")  # fmt: skip


def final_answers(run: FinalRun, part: str, target: str) -> WeekAnswers:
    """The target's labels and slices; the read recorded first in label_access_{part}.csv."""
    view = replace(run.m0, paths=run.paths)
    return week_answers(view, target, (part, run.settings.labels_purpose))


def write_models_and_part(run: FinalRun, part_name: str, output: str) -> None:
    """final_models (every committed file of the part with its sha256), then the parts row."""
    part = run.settings.part(part_name)
    models = []
    for target in part.targets:
        folder = run.paths.ranking_final_dir(part_name, target)
        for file, sha256 in sorted(output_record(folder)["files"].items()):
            size = (folder / file).stat().st_size
            models.append({"run": output, "target": target,
                           "folder": str(folder.relative_to(run.paths.state_root)), "file": file,
                           "sha256": sha256, "bytes": str(size)})  # fmt: skip
    write_once(table_file(run.results, MODELS, part_name), MODEL_COLUMNS, models)
    runtime = run.m0.runtime
    row = {
        "part": part_name, "runs": output, "targets": " ".join(part.targets),
        "configs": json.dumps({output: run.settings.lock.file}),
        "machine_type": runtime.machine_type, "device": runtime.device,
        "num_threads": str(run.m0.base.num_threads),
        "image_digest": runtime.image_digest, "git_commit": run.m0.stamp.git_commit,
        "finished_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
    }  # fmt: skip
    write_once(table_file(run.results, PARTS, part_name), PART_COLUMNS, [row])
