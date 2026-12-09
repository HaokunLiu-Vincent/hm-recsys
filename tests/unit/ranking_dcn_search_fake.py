"""A DcnSearchRun of phase B on the tiny fake m0 state, with phase A's parts run first (not a test).

Phase A runs on ranking_dcn_fake's run (a small model on the CPU, 2 epochs, seeds 42 and 43):
its unit parts and four ref parts give the first incumbent (ref-seed42, ref-seed43), lgb600's
kept scores are made up (fake_lgb600), and its gate gives the incumbent's blends. Phase B's
committed config is used with the same small phase A settings, seeds 42 and 43 (a3-unit seed 42,
a3-V1 seed 43), the incumbent's 2 epochs, an ID threshold of 5 rows and a history of 3
purchases, every part on the CPU.

The sources of the histories are fakes: each week's query list is the wide table's queries, the
customer of a query being query_id % 1000 (so a customer has a query every week; customers 1
and 11 never buy, as the fake's no-history slice says), and the transactions are made-up purchase
lines of the other customers, one a week before every anchor. The anchors are the fold
manifest's. Nothing reads a real label. Torch side (it runs phase A's job).
"""

from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import polars as pl
import pytest
from ranking_dcn_fake import fake_dcn_run
from ranking_dcn_parts_fake import fake_lgb600, patched
from ranking_fake import PROJECT

from hmrec.config import load_selection_rule
from hmrec.data.day_index import date_to_day_index
from hmrec.preranking.answers import WeekAnswers
from hmrec.ranking import dcn_gate, dcn_job
from hmrec.ranking import dcn_search_context as context
from hmrec.ranking.columns import QUERY_ID
from hmrec.ranking.dcn_search_context import DcnSearchRun
from hmrec.ranking.dcn_search_settings import DcnSearchSettings, load_dcn_search_settings
from hmrec.ranking.search_inputs import target_parts

PADDING = 100  # the fake's articles are 1-13 and 900-905 (labels outside every panel)
BUYERS = (0, 2, 10, 12)


def small_search_settings(settings: DcnSearchSettings, run_settings) -> DcnSearchSettings:
    """The committed config on the fake's small phase A settings (see the module docstring)."""
    parts = {}
    for name, part in settings.parts.items():
        seeds = {"a3-unit": (42,), "a3-V1": (43,)}.get(name, (42, 43) if part.candidates else ())
        parts[name] = replace(part, machine="c4-highcpu-16", device="cpu", seeds=seeds)
    return replace(
        settings, phase_a=run_settings, seeds=(42, 43), incumbent_runs=("ref-seed42", "ref-seed43"),
        incumbent_epochs=2, parts=parts, item_id=replace(settings.item_id, min_rows=5),
        history_length=3,
    )  # fmt: skip


def fake_queries(run: DcnSearchRun, week: str) -> pl.DataFrame:
    """The week's queries (from its wide parts) with customer = query_id % 1000."""
    ids = pl.concat([pl.read_parquet(path, columns=[QUERY_ID]) for path in
                     target_parts(run.dcn.m0, week)])[QUERY_ID].unique().sort()  # fmt: skip
    return pl.DataFrame({QUERY_ID: ids, "customer_idx": (ids % 1000).cast(pl.Int32)})


def fake_transactions(run: DcnSearchRun) -> pl.LazyFrame:
    """Made-up purchase lines: each buyer buys one article 2 days before every anchor."""
    day_zero = run.dcn.m0.stage3.preprocess.day_zero
    anchors = sorted({fold.anchor for fold in run.dcn.m0.stage3.manifest.folds})
    rows = []
    for position, anchor in enumerate(anchors):
        for customer in BUYERS:
            day = anchor - timedelta(days=2)
            rows.append(
                (customer, 1 + (customer + position) % 13, date_to_day_index(day, day_zero))
            )
    return pl.DataFrame(rows, schema={"customer_idx": pl.Int32, "article_idx": pl.Int32,
                                      "t_dat_day": pl.Int16}, orient="row").lazy()  # fmt: skip


def patch_sources(
    monkeypatch: pytest.MonkeyPatch, answers: dict[str, WeekAnswers], day_zero: date
) -> None:
    """The fakes in place of the label reads and of the histories' sources."""
    monkeypatch.setattr(context, "search_answers", lambda job, part, target: answers[target])
    monkeypatch.setattr(context, "week_query_customers", fake_queries)
    monkeypatch.setattr(context, "history_sources",
                        lambda job: (fake_transactions(job), PADDING, day_zero))  # fmt: skip


def fake_search_dcn_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[DcnSearchRun, dict[str, WeekAnswers]]:
    """Phase A run on the fake (its incumbent and lgb600), and phase B's run with its fakes."""
    run, answers = fake_dcn_run(tmp_path)
    patched(monkeypatch, answers)
    for name in ("unit-gpu", "unit-cpu", "ref-V1", "ref-V2", "ref-V3", "ref-V4"):
        dcn_job.run_dcn_part(run, name)
    fake_lgb600(run, answers, tmp_path)
    dcn_gate.run_gate(run)  # the first incumbent's blends (blend-seed42, blend-seed43)
    rule = load_selection_rule(PROJECT.selection_rule_file)
    loaded = load_dcn_search_settings(PROJECT.ranking_dcn_search_file, PROJECT.project_root, rule)
    search = DcnSearchRun(run, small_search_settings(loaded, run.settings), rule)
    patch_sources(monkeypatch, answers, run.m0.stage3.preprocess.day_zero)
    return search, answers
