"""Small sums rows for the tests of v2-s3-m2's plan and lock (no IO; torch-free).

Every week has 100 queries, a union recall of 0.5, 100 new-article labels of which the union
holds 50, and 10 no-history queries with a union recall sum of 5. With Recall@300 = 0.3 the
retention is 0.3 / 0.5 = 0.6; 30 new-article hits give a slice retention of 30 / 50 = 0.6, a
ratio of 1.0; 20 hits give 0.4 / 0.6 = 0.667, below the gate of 0.8.
"""

from hmrec.config import load_selection_rule
from hmrec.paths import get_paths
from hmrec.preranking.panel_plan import LockedModel, PanelInputs
from hmrec.preranking.panel_settings import load_panel_settings
from hmrec.preranking.search_records import run_result
from hmrec.preranking.search_settings import load_search_settings
from hmrec.preranking.settings import load_prerank_settings

PROJECT = get_paths()
SEARCH = load_search_settings(
    PROJECT.preranking_search_file,
    load_prerank_settings(PROJECT.preranking_config_file).sample_weeks,
)
PANEL = load_panel_settings(PROJECT.prerank_panels_file, SEARCH)
RULE = load_selection_rule(PROJECT.selection_rule_file)
WEEKS = list(SEARCH.targets)
FINAL, SOURCE = PANEL.final_run, PANEL.source


def sums_rows(run: str, depth: int, recall: float, new_hits: int = 30) -> list[dict[str, str]]:
    """One row per week at (the chosen trees, depth, 300); the slices as in the docstring."""
    return [{
        "run": run, "point": str(PANEL.trees), "week": week, "order": "lightgbm",
        "depth": str(depth), "k": "300", "queries": "100", "labels": "200",
        "new_labels": "100", "nohist_queries": "10", "recall_sum": repr(recall * 100),
        "union_recall_sum": "50.0", "new_hits": str(new_hits), "new_union_hits": "50",
        "nohist_recall_sum": "3.0", "nohist_union_sum": "5.0",
    } for week in WEEKS]  # fmt: skip


def inputs(rows: dict[str, list[dict[str, str]]], lock: LockedModel | None = None) -> PanelInputs:
    """The plan's inputs: the source finished, and the runs of `rows`."""
    results = {name: run_result(name, value, WEEKS) for name, value in rows.items()}
    done = {SOURCE, *rows}
    return PanelInputs(PANEL, SEARCH, RULE, results, done, rows, 0.8, lock)


def final_rows(recalls: tuple[float, ...], new_hits: int = 30) -> list[dict[str, str]]:
    """The scoring's rows at the four depths (800, 1,000, 1,200, 1,500)."""
    depths = SEARCH.measure.final_depths
    return [row for depth, recall in zip(depths, recalls, strict=True)
            for row in sums_rows(FINAL, depth, recall, new_hits)]  # fmt: skip
