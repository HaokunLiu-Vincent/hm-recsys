"""The settings of v2-s3-m2 (docs/proposal.md §5.9): configs/v2/prerank_panels.yaml.

m2 locks the configuration the user chose from v2-s3-m1 (run A at 50 trees, 2026-12-07) and
writes the top-300 panels of F1-F4. The file is committed before m2's first job; every run of
m2 is named by it or derived from it by hmrec.preranking.panel_plan.

This module imports neither polars, torch nor lightgbm.
"""

from dataclasses import dataclass
from pathlib import Path

import yaml

from hmrec.preranking.search_settings import AddedRun, SearchSettings
from hmrec.preranking.settings import positive_int


@dataclass(frozen=True)
class PanelSettings:
    """configs/v2/prerank_panels.yaml.

    Attributes:
        milestone: "v2-s3-m2".
        state: The state m2's runs write into (m1's kept state, under names of their own).
        source: The chosen run of v2-s3-m1 (an added run: its models are read, never changed).
        trees: The chosen number of trees (a reading point of the source run).
        chosen_on: The date of the user's choice.
        final_run: The name of the scoring of the source's models at `trees`.
        depth_prefix: The retraining at depth d is named {depth_prefix}{d}-A.
        panels_run: The name of the panels' run.
        machine: The machine type of every run (the source run's).
        cap_usd: m2's cost cap in USD.
    """

    milestone: str
    state: str
    source: str
    trees: int
    chosen_on: str
    final_run: str
    depth_prefix: str
    panels_run: str
    machine: str
    cap_usd: float

    def depth_run(self, depth: int) -> str:
        """The name of the source configuration trained again at `depth`, e.g. m2-depth800-A."""
        return f"{self.depth_prefix}{depth}-A"


def load_panel_settings(path: Path, search: SearchSettings) -> PanelSettings:
    """Read configs/v2/prerank_panels.yaml and check it against the search's settings.

    Raises:
        ValueError: If the state is not the search's, the source is not an added run of the
            search, the trees are not one of its reading points, or the machine is not
            LightGBM's machine of the search.
    """
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    choice, runs = raw["choice"], raw["runs"]
    settings = PanelSettings(
        milestone=str(raw["milestone"]), state=str(raw["state"]), source=str(choice["source"]),
        trees=positive_int(choice, "trees"), chosen_on=str(choice["chosen_on"]),
        final_run=str(runs["final"]), depth_prefix=str(runs["depth_prefix"]),
        panels_run=str(runs["panels"]), machine=str(raw["machine"]),
        cap_usd=float(raw["cap_usd"]),
    )  # fmt: skip
    source_run(settings, search)
    if settings.state != search.state:
        raise ValueError(f"m2 writes into the search's state {search.state}, not {settings.state}")
    if settings.machine != search.lightgbm.machine:
        raise ValueError(f"m2 runs on LightGBM's machine {search.lightgbm.machine}")
    return settings


def source_run(settings: PanelSettings, search: SearchSettings) -> AddedRun:
    """The chosen run's settings in the search (an added run).

    Raises:
        ValueError: If it is not an added run, or the trees are not one of its reading points.
    """
    for added in search.added:
        if added.name == settings.source:
            if settings.trees % added.read_every or settings.trees > added.max_trees:
                raise ValueError(f"{settings.trees} trees is not a reading point of {added.name}")
            return added
    raise ValueError(f"{settings.source} is not an added run of the search")
