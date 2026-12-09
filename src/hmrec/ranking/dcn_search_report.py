"""The report of phase B, from the downloaded tables (v2-s4-m2; docs/proposal.md §5.12).

On the laptop, from m2's tables (both phases, hmrec.ranking.dcn_search_records). It reads no label
and writes nothing; scripts/v2_rank_dcn_search_status.py prints its tables. Every candidate's
value is the mean of its three seeds; the first incumbent is phase A's reference.

    candidates  each candidate's mean and each seed, pooled over V1-V4, with the weeks and the
                two slices (the means of the seeds' slice values), after its last epoch
    epochs      each seed's reading after every epoch
    the ID      the vocabulary's size and the unknown shares per target (A2, A3, C)
    cost        the cost per week of one model, the parameters, the seconds of an epoch
    blends      per seed and as the mean of three, with the weeks and the slices, the Top-12
                overlap with S2-f1 at 600 trees; and the candidate with the highest mean blend

This module imports neither torch nor lightgbm.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from hmrec.preranking.search_rule import Value
from hmrec.ranking.dcn_records import blend_run_name, lgb_run_name
from hmrec.ranking.dcn_report import Row, cost_per_week, row_of
from hmrec.ranking.dcn_search_plan import Decisions, candidate_config, first_incumbent
from hmrec.ranking.dcn_search_records import SearchBook, blend_run, training_run
from hmrec.ranking.dcn_search_settings import DcnConfig, DcnSearchSettings


@dataclass(frozen=True)
class Ran:
    """A candidate that ran (or the first incumbent): its name, runs, configuration, blends."""

    name: str
    runs: tuple[str, ...]
    config: DcnConfig
    blends: tuple[str, ...]


def ran_candidates(
    settings: DcnSearchSettings, book: SearchBook, decisions: Decisions
) -> list[Ran]:
    """The first incumbent and every candidate with sums for all its runs, in the config's order."""
    targets = tuple(settings.phase_a.targets)
    first = first_incumbent(settings)
    out = [Ran(first.name, first.runs, first.config,
               tuple(blend_run_name(seed) for seed in settings.seeds))]  # fmt: skip
    for name, candidate in settings.candidates.items():
        if candidate.stage == "C" and decisions.c_config is None:
            continue
        try:
            config = candidate_config(settings, decisions, name)
        except ValueError:
            continue
        runs = tuple(training_run(name, seed) for seed in settings.seeds)
        point = config.epochs
        if all((run, target, point, "all") in book.sums for run in runs for target in targets):
            out.append(Ran(name, runs, config,
                           tuple(blend_run(name, seed) for seed in settings.seeds)))  # fmt: skip
    return out


def mean_row(book: SearchBook, item: Ran, targets: tuple[str, ...], slices: Sequence[str]) -> Row:
    """A candidate's mean of its seeds after its last epoch, with the slices' means."""
    value = book.mean_value(item.name, item.runs, targets, item.config.epochs)
    extra = [book.mean_value(item.name, item.runs, targets, item.config.epochs, name)
             for name in slices]  # fmt: skip
    return row_of(f"{item.name}: mean of 3", value, extra)


def seed_rows(
    book: SearchBook, item: Ran, targets: tuple[str, ...], slices: Sequence[str]
) -> list[Row]:
    """Each seed after the candidate's last epoch."""
    rows = []
    for run in item.runs:
        value = book.value(run, targets, item.config.epochs)
        extra = [book.value(run, targets, item.config.epochs, name) for name in slices]
        rows.append(row_of(run, value, extra))
    return rows


def epoch_rows(book: SearchBook, item: Ran, targets: tuple[str, ...]) -> list[Row]:
    """Each seed's reading after every epoch (pooled and weekly)."""
    return [row_of(f"{run}, epoch {epoch}", book.value(run, targets, epoch), [])
            for run in item.runs for epoch in range(1, item.config.epochs + 1)]  # fmt: skip


def blend_rows(
    book: SearchBook, item: Ran, targets: tuple[str, ...], slices: Sequence[str]
) -> list[Row]:
    """The candidate's blends with S2-f1 at 600 trees: each seed's, then the mean of three."""
    if not all((run, target, 0, "all") in book.sums for run in item.blends for target in targets):
        return []
    rows = [row_of(run, book.value(run, targets, 0),
                   [book.value(run, targets, 0, name) for name in slices])
            for run in item.blends]  # fmt: skip
    mean = book.mean_value(f"{item.name}: blend, mean of 3", item.blends, targets, 0)
    extra = [book.mean_value(item.name, item.blends, targets, 0, name) for name in slices]
    return [*rows, row_of(mean.name, mean, extra)]


def lgb600_value(book: SearchBook, settings: DcnSearchSettings) -> Value:
    """S2-f1 at 600 trees (phase A's lgb600)."""
    arm = settings.phase_a.lightgbm_arm
    return book.value(lgb_run_name(arm.run, arm.trees), tuple(settings.phase_a.targets), arm.trees)


def overlap_mean(book: SearchBook, item: Ran, settings: DcnSearchSettings) -> tuple[float, float]:
    """(the mean shared Top-12 articles a query, the share of identical lists) over the seeds."""
    entries = []
    for seed, run in zip(settings.seeds, item.runs, strict=True):
        for target in settings.phase_a.targets:
            key = (run, target)
            entry = book.search_overlap.get(key) if item.name != "ref" else book.overlap.get(
                (seed, target)
            )  # fmt: skip
            if entry is not None:
                entries.append(entry)
    queries = sum(entry[0] for entry in entries)
    if not queries:
        return 0.0, 0.0
    return (sum(entry[1] for entry in entries) / queries,
            sum(entry[2] for entry in entries) / queries)  # fmt: skip


def cost_row(book: SearchBook, item: Ran, settings: DcnSearchSettings) -> tuple[float, int, float]:
    """(the mean cost per week of one model, its parameters, the mean seconds of an epoch)."""
    targets = tuple(settings.phase_a.targets)
    costs = [cost_per_week(book, run, targets, item.config.epochs) for run in item.runs]
    rows = [book.timing[(run, target, epoch)] for run in item.runs for target in targets
            for epoch in range(1, item.config.epochs + 1)]  # fmt: skip
    seconds = [float(row["epoch_seconds"]) for row in rows]
    return sum(costs) / len(costs), int(rows[0]["parameters"]), sum(seconds) / len(seconds)


def highest_blend(book: SearchBook, ran: Sequence[Ran], targets: tuple[str, ...]) -> Value | None:
    """The candidate (or the first incumbent) with the highest mean blend."""
    best: Value | None = None
    for item in ran:
        if not all((run, target, 0, "all") in book.sums for run in item.blends
                   for target in targets):  # fmt: skip
            continue
        value = book.mean_value(item.name, item.blends, targets, 0)
        if best is None or value.pooled > best.pooled:
            best = value
    return best
