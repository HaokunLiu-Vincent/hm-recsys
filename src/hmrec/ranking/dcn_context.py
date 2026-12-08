"""What a job of phase A of DCNv2 holds (v2-s4-m2; docs/proposal.md §5.12).

A job runs on m2's state (configs/v2/ranking_dcnv2.yaml: state, states/s4m2-dcn). It reads, never
writes, m0's state (ranking_state: the wide table, the samples, the baselines) through m0's
context, and m1's state (lgb_state: S2-f1's models and records). The labels of a target are read
through hmrec.ranking.answers with a view of m0's context whose state root is m2's, so every read
is recorded first in m2's state (results/label_access_{part}.csv).

This module imports neither torch nor lightgbm.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from hmrec.cloud_costs import V2CloudConfig, load_v2_cloud_config
from hmrec.eval.label_access import RANK_DCN_LABELS_PURPOSE
from hmrec.frozen_candidates.job import committed_stamp
from hmrec.gpu_compute.settings import load_gpu_compute_settings
from hmrec.paths import ProjectPaths, RecallDiagnosisPaths
from hmrec.preranking.answers import WeekAnswers
from hmrec.preranking.context import other_paths
from hmrec.preranking.search_records import usd_per_hour
from hmrec.ranking.answers import week_answers
from hmrec.ranking.context import RankingRun
from hmrec.ranking.dcn_plan import DcnStatus, resolve
from hmrec.ranking.dcn_records import finished_parts
from hmrec.ranking.dcn_settings import DcnPart, DcnSettings, load_dcn_settings
from hmrec.ranking.job import ranking_run
from hmrec.ranking.search_settings import load_search_settings
from hmrec.recall_diagnosis.context import V2Process, load_v2_process, new_run_id, use_local_inputs
from hmrec.run_records import RunStamp

RESULTS = "results"


@dataclass(frozen=True)
class DcnRun:
    """One job of phase A.

    Attributes:
        paths: The inputs (the local copy) and m2's state root: everything the job writes.
        m0: m0's context on its own state (read only).
        m1_paths: The same inputs with m1's state root (read only).
        settings: configs/v2/ranking_dcnv2.yaml.
        slices: m1's slices (configs/v2/ranking_search.yaml: measure.slices).
        prices: configs/v2/cloud.yaml.
    """

    paths: RecallDiagnosisPaths
    m0: RankingRun
    m1_paths: RecallDiagnosisPaths
    settings: DcnSettings
    slices: tuple[str, ...]
    prices: V2CloudConfig

    @property
    def results(self) -> Path:
        """{m2's state}/results/: every table of phase A."""
        return self.paths.state_root / RESULTS

    @property
    def m0_results(self) -> Path:
        """{m0's state}/results/ (read only)."""
        return self.m0.paths.state_root / RESULTS

    @property
    def m1_results(self) -> Path:
        """{m1's state}/results/ (read only)."""
        return self.m1_paths.state_root / RESULTS

    @property
    def answers_view(self) -> RankingRun:
        """m0's context with m2's state root: a label read is recorded in m2's state."""
        return replace(self.m0, paths=self.paths)

    @property
    def usd_per_hour(self) -> float:
        """The price of the job's machine (configs/v2/cloud.yaml)."""
        return usd_per_hour(self.prices, self.m0.runtime)


def dcn_run(
    process: V2Process, paths: RecallDiagnosisPaths, stamp: RunStamp, ids: tuple[str, str]
) -> DcnRun:
    """The context of a job on `paths` (ids: the run id, the script).

    Raises:
        ValueError: If the state is not m2's, or the label purpose of the settings is not the
            one of hmrec.eval.label_access.
    """
    settings = load_dcn_settings(paths.ranking_dcn_file)
    if paths.state_root != paths.other_state_root(settings.state):
        raise ValueError(f"v2-s4-m2 runs on {settings.state}, not on {paths.state_root}")
    if settings.labels_purpose != RANK_DCN_LABELS_PURPOSE:
        raise ValueError("the label purpose of configs/v2/ranking_dcnv2.yaml is not "
                         "hmrec.eval.label_access.RANK_DCN_LABELS_PURPOSE")  # fmt: skip
    m0 = ranking_run(process, other_paths(paths, settings.ranking_state), stamp, ids)
    slices = load_search_settings(paths.ranking_search_file).measure.slices
    return DcnRun(paths, m0, other_paths(paths, settings.lgb_state), settings, slices,
                  load_v2_cloud_config(paths.v2_cloud_config_file))  # fmt: skip


def start_dcn_job(
    project: ProjectPaths, environment: Mapping[str, str], part: str, script: str
) -> DcnRun:
    """Check the process, copy the inputs to the local disk, and build the job's context.

    Raises:
        RuntimeError: On uncommitted code.
        ValueError: If this is not a v2 process on m2's state.
    """
    process = load_v2_process(project, environment)
    stamp = committed_stamp(project)
    folder = load_gpu_compute_settings(project.gpu_compute_config_file).local_inputs_folder
    local, _ = use_local_inputs(process.paths, folder)
    return dcn_run(process, local, stamp, (new_run_id(part), script))


def dcn_status(run: DcnRun) -> DcnStatus:
    """Where phase A stands, from m2's state's tables."""
    return resolve(run.settings, finished_parts(run.results))


def require_machine(run: DcnRun, part: DcnPart) -> None:
    """A part runs on its machine type and device.

    Raises:
        ValueError: If the job runs elsewhere.
    """
    runtime = run.m0.runtime
    if (runtime.machine_type, runtime.device) != (part.machine, part.device):
        raise ValueError(f"{part.name} runs on {part.machine} ({part.device}), not on "
                         f"{runtime.machine_type} ({runtime.device})")  # fmt: skip


def target_answers(run: DcnRun, part: str, target: str) -> WeekAnswers:
    """The target's labels and slices; the read recorded first in label_access_{part}.csv."""
    return week_answers(run.answers_view, target, (part, run.settings.labels_purpose))
