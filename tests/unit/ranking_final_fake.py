"""A FinalRun of v2-s4-m3 on the tiny fake states (not a test).

Built on a DcnRun of ranking_dcn_fake (m0's fake state, m1's and m2's state roots): m3's state is
tmp_path/bucket/states/s4m3-final. The committed configs are used with small values: every part on
the CPU of c4-highcpu-16, LightGBM runs of 4 trees read every 2, seeds 42 and 43 (catt-unit 42,
catt-V1 43), and C replaced by phase B's B1-e3 of the fake (3 epochs at 0.001 with the fake's 2
cross layers), which phase B always trains. Nothing reads a real label. This module imports
neither torch nor lightgbm.
"""

from dataclasses import replace

from ranking_fake import PROJECT
from ranking_search_fake import small_settings

from hmrec.config import load_selection_rule
from hmrec.preranking.context import other_paths
from hmrec.ranking.dcn_context import DcnRun
from hmrec.ranking.dcn_search_settings import DcnConfig, DcnSearchSettings, load_dcn_search_settings
from hmrec.ranking.final_context import FinalRun
from hmrec.ranking.final_settings import FinalSettings, load_final_settings
from hmrec.ranking.search_settings import load_search_settings

C_STAND_IN = "B1-e3"


def small_final_settings(settings: FinalSettings, cross_layers: int) -> FinalSettings:
    """The committed config with small values (see the module docstring)."""
    parts = {}
    for name, part in settings.parts.items():
        seeds = {"catt-unit": (42,), "catt-V1": (43,)}.get(name, (42, 43) if part.seeds else ())
        parts[name] = replace(part, machine="c4-highcpu-16", device="cpu", seeds=seeds)
    runs = {name: replace(run, max_trees=4, read_every=2)
            for name, run in settings.lightgbm_runs.items()}  # fmt: skip
    sources = {**settings.sources, "dcnv2": replace(settings.sources["dcnv2"], run=C_STAND_IN)}
    return replace(
        settings, parts=parts, lightgbm_runs=runs, seeds=(42, 43), sources=sources,
        dcnv2_base=DcnConfig(3, 0.001, cross_layers, False, False),
        lock=replace(settings.lock, dcnv2_run=C_STAND_IN, lightgbm_trees=4),
    )  # fmt: skip


def fake_final_run(dcn: DcnRun, phase_b: DcnSearchSettings | None = None) -> FinalRun:
    """m3's run on the fake states (phase B's settings: the fake's, or the committed ones)."""
    rule = load_selection_rule(PROJECT.selection_rule_file)
    loaded = load_final_settings(PROJECT.ranking_final_file, PROJECT.project_root, rule)
    settings = small_final_settings(loaded, dcn.settings.model.cross_layers)
    if phase_b is None:
        committed = load_dcn_search_settings(PROJECT.ranking_dcn_search_file, PROJECT.project_root,
                                             rule)  # fmt: skip
        phase_b = replace(committed, phase_a=dcn.settings, seeds=(42, 43))
    search = small_settings(load_search_settings(PROJECT.ranking_search_file))
    paths = other_paths(dcn.m0.paths, settings.state)
    return FinalRun(paths, dcn.m0, settings, search, phase_b, rule, dcn.prices)
