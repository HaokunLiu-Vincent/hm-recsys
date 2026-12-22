"""The weeks and folders of the score sources' history (configs/v2/score_sources.yaml, history).

The kept weeks lie in the states of stages 2 to 5, each with its own layout; the config names every
folder. The checks here hold the history's own rules:

    - the weeks follow one another in the fold manifest, so "the week before" is the one before;
    - they end before the pipeline's first week, so no week a tick judges is in its own limits;
    - the weeks whose labels are read are F and V weeks (hmrec.eval.fv_week_labels refuses others).

This module imports neither polars, torch nor lightgbm.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

from hmrec.data.folds import FoldManifest
from hmrec.tick_v2.score_sources import Definitions

LABELLED_PHASES = ("F", "V")
WEEK = timedelta(days=7)


@dataclass(frozen=True)
class HistorySettings:
    """The history section of configs/v2/score_sources.yaml.

    Attributes:
        state: The history job's own state.
        records: Where its tables are copied to (below the project root).
        weeks: The week before the first judged one, then the judged ones, in order.
        psi_weeks: The weeks with a PSI; each one's week before has a table too.
        strength_weeks: The weeks whose strength is measured (their labels are read).
        gain_weeks: The weeks whose models' gains are read.
        reference_week: The week whose deciles are the PSI's bin edges.
        raw: The section as written (the folder templates).
        phases: Week -> its phase in the fold manifest.
    """

    state: str
    records: str
    weeks: tuple[str, ...]
    psi_weeks: tuple[str, ...]
    strength_weeks: tuple[str, ...]
    gain_weeks: tuple[str, ...]
    reference_week: str
    raw: Mapping[str, Any]
    phases: Mapping[str, str]

    def before(self, week: str) -> str:
        """The week before a judged week."""
        return self.weeks[self.weeks.index(week) - 1]

    @property
    def table_weeks(self) -> tuple[str, ...]:
        """The weeks whose table is read: the PSI's and each one's week before, in order."""
        needed = {*self.psi_weeks, *(self.before(week) for week in self.psi_weeks)}
        return tuple(week for week in self.weeks if week in needed)

    def folder(self, templates: Mapping[str, str], week: str) -> str:
        """A week's folder from the templates by phase.

        Raises:
            ValueError: If the config names no folder for the week's phase.
        """
        phase = self.phases[week]
        if phase not in templates:
            raise ValueError(f"the config names no folder of {week}: {dict(templates)}")
        return str(templates[phase]).format(week=week)

    def vectors_folder(self, source: str, week: str) -> str:
        """A source's committed folder of a week, below the bucket."""
        return self.folder(self.raw["vectors"][source], week)

    def table_folder(self, week: str) -> str:
        """A week's pre-ranking table, below the bucket."""
        return self.folder(self.raw["tables"], week)

    def model_folder(self, model: str, week: str) -> str:
        """A model's committed folder of a week, below the bucket."""
        return self.folder(self.raw["models"][model], week)

    def r6_checkpoints(self) -> dict[str, str]:
        """Trained week -> the committed folder of R6's update on it, below the bucket."""
        folders = {}
        for template, weeks in self.raw["losses"]["r6_checkpoints"].items():
            folders.update({str(week): str(template).format(week=week) for week in weeks})
        return folders


def load_history_settings(
    definitions: Definitions, manifest: FoldManifest, pipeline_first_week: str
) -> HistorySettings:
    """The history's settings, checked (see the module docstring).

    Args:
        definitions: configs/v2/score_sources.yaml.
        manifest: The fold manifest.
        pipeline_first_week: The first week a tick of the pipeline opens (T4).

    Raises:
        ValueError: If a rule of the module docstring does not hold.
    """
    raw = definitions.raw["history"]
    weeks = (str(raw["first_week"]), *(str(week) for week in raw["weeks"]))
    anchors = [manifest.get(week).anchor for week in weeks]
    if any(later - earlier != WEEK for earlier, later in zip(anchors, anchors[1:], strict=False)):
        raise ValueError(f"the history's weeks {weeks} do not follow one another")
    if anchors[-1] >= manifest.get(pipeline_first_week).anchor:
        raise ValueError(f"the history ends with {weeks[-1]}, not before {pipeline_first_week}")
    settings = HistorySettings(
        state=str(raw["state"]),
        records=str(raw["records"]),
        weeks=weeks,
        psi_weeks=tuple(str(week) for week in raw["psi_weeks"]),
        strength_weeks=tuple(str(week) for week in definitions.raw["strength"]["weeks"]),
        gain_weeks=tuple(str(week) for week in definitions.raw["gain"]["weeks"]),
        reference_week=str(definitions.raw["psi"]["reference_week"]),
        raw=raw,
        phases={week: manifest.get(week).phase for week in weeks},
    )
    check_weeks(settings)
    return settings


def check_weeks(settings: HistorySettings) -> None:
    """Every week list lies in the history, with a folder; the labelled weeks are F or V weeks.

    Raises:
        ValueError: Otherwise.
    """
    judged = set(settings.weeks[1:])
    for name, weeks in (("psi", settings.psi_weeks), ("gain", settings.gain_weeks)):
        if not set(weeks) <= judged:
            raise ValueError(f"the {name} weeks {weeks} are not weeks of the history")
    if not set(settings.strength_weeks) <= set(settings.table_weeks):
        raise ValueError("a strength week has no table in the history")
    phases = {settings.phases[week] for week in settings.strength_weeks}
    if not phases <= set(LABELLED_PHASES):
        raise ValueError(f"the strengths read labels of F and V weeks only, not of {phases}")
    # Every folder a step will read has a name (a missing one raises here, not in the job).
    for week in settings.weeks:
        for source in settings.raw["vectors"]:
            settings.vectors_folder(source, week)
    for week in settings.table_weeks:
        settings.table_folder(week)
    for week in settings.gain_weeks:
        for model in settings.raw["models"]:
            settings.model_folder(model, week)
    if settings.reference_week not in settings.table_weeks:
        raise ValueError(f"{settings.reference_week}, the bins' week, has no table")
    # An update that predicts a week was trained on the week before it; the D weeks' losses are in
    # the tables of the searches of R6 and R12.
    trained = {settings.before(week) for week in settings.weeks[1:] if settings.phases[week] != "D"}
    if set(settings.r6_checkpoints()) != trained:
        raise ValueError(f"R6's checkpoints cover {sorted(settings.r6_checkpoints())}, "
                         f"not {sorted(trained)}")  # fmt: skip


def bucket_folder(state_root: Path, key: str) -> Path:
    """A folder of a frozen state from its key below the bucket ("states/<state>/...")."""
    return state_root.parent.parent / key
