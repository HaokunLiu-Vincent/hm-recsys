"""A DcnRun of v2-s4-m2 on m1's tiny fake m0 state (not a test).

m0's state is ranking_search_fake's (each week two parts of three queries with six rows, made-up
labels, m0's baselines of the V weeks). The run reads it from tmp_path/bucket/states/s4m0-ranking
and writes tmp_path/bucket/states/s4m2-dcn. Every part runs on the CPU of c4-highcpu-16 here, with
a small model, 2 epochs and 2 seeds, so a test trains in a second; the committed config is
otherwise unchanged. A code table of three codes per column is written to the inputs. Nothing
reads a real label. This module imports neither torch nor lightgbm.
"""

import json
from dataclasses import replace
from pathlib import Path

from ranking_fake import PROJECT
from ranking_search_fake import build_fake_m0, fake_search_run

from hmrec.preranking.answers import WeekAnswers
from hmrec.preranking.context import CATEGORY_CODES_KEY, other_paths
from hmrec.ranking.dcn_context import DcnRun
from hmrec.ranking.dcn_settings import DcnSettings, load_dcn_settings

CPU_MACHINE = "c4-highcpu-16"


def small_dcn_settings(settings: DcnSettings) -> DcnSettings:
    """The committed settings on the CPU with a small model, 2 epochs, 2 seeds, small blocks."""
    parts = {}
    for name, part in settings.parts.items():
        seeds = (42, 43) if part.seeds and len(part.seeds) > 1 else part.seeds
        epochs = min(part.epochs, 2)
        parts[name] = replace(part, machine=CPU_MACHINE, device="cpu", seeds=seeds, epochs=epochs)
    return replace(
        settings, parts=parts,
        inputs=replace(settings.inputs, read_block_rows=5),
        model=replace(settings.model, cross_layers=2, cross_rank=4, deep_dims=(8, 4)),
        training=replace(settings.training, epochs=2, batch_rows=16, seeds=(42, 43)),
        measure=replace(settings.measure, score_batch_rows=7),
    )  # fmt: skip


def write_codes(run: DcnRun) -> None:
    """A code table of three codes per article code column (the fake codes are 1-3)."""
    path = run.m0.paths.inputs_file(CATEGORY_CODES_KEY)
    path.parent.mkdir(parents=True, exist_ok=True)
    codes = {name: [1, 2, 3] for name in run.settings.inputs.categorical}
    path.write_text(json.dumps({"format_version": 1, "codes": codes}), encoding="utf-8")


def fake_dcn_run(tmp_path: Path) -> tuple[DcnRun, dict[str, WeekAnswers]]:
    """The run on the fake m0 state, and each week's made-up answers."""
    search = fake_search_run(tmp_path)
    answers = build_fake_m0(search, tmp_path)
    m0 = search.m0
    settings = small_dcn_settings(load_dcn_settings(PROJECT.ranking_dcn_file))
    paths, m1_paths = (
        other_paths(m0.paths, settings.state),
        other_paths(m0.paths, settings.lgb_state),
    )
    run = DcnRun(paths, m0, m1_paths, settings, ("no_history", "new_article"), search.prices)
    write_codes(run)
    return run, answers
