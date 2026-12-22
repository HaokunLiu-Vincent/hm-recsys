"""The import rules of hmrec.preranking (v2-s3-m0; AGENTS.md §5).

    - The plain modules load neither torch nor lightgbm nor a torch-side module; the torch side
      (sources, week, cold_mlp, cold_timing) never loads lightgbm; the LightGBM side
      (lgb_timing) never loads torch or a torch-side module. No module loads the Ranker, the
      weekly pipeline, a module that tunes, or a label entry of M6-M9.
    - Only answers.py reads label sets, through hmrec.eval.df_week_labels (D and F weeks only,
      each read recorded first), and nothing else imports that entry. No module builds a
      week's query list (hmrec.data.queries): the lists are the frozen candidates'.
    - Only the milestone's scripts import the package; the week script imports the torch side
      only inside a step process.
A new module of the package must be added to its lists below.
"""

from pathlib import Path

from test_recall_search_code_rules import FORBIDDEN
from test_weekly_code_rules import imported_modules, uses

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src" / "hmrec"
PACKAGE = SRC / "preranking"
PLAIN = (
    "__init__.py", "answers.py", "columns.py", "context.py", "job.py", "lookups.py",
    "measure.py", "pairs.py", "r4_source.py", "samples.py", "settings.py", "steps.py",
    "table.py", "tables.py", "training_rows.py",
    # v2-s3-m1: the search
    "search_context.py", "search_inputs.py", "search_job.py", "search_measure.py",
    "search_plan.py", "search_records.py", "search_rule.py", "search_settings.py",
    # v2-s3-m2: the lock and the panels
    "panel_context.py", "panel_plan.py", "panel_settings.py", "prerank_lock.py",
)  # fmt: skip
TORCH_SIDE = ("cold_mlp.py", "cold_timing.py", "sources.py", "week.py", "cold_search.py",
              "cold_check.py", "draw.py")  # fmt: skip
LIGHTGBM_SIDE = ("lgb_timing.py", "lgb_search.py", "lgb_check.py", "lgb_panels.py")
SCRIPTS = {
    REPO / "scripts" / name
    for name in (
        "v2_prerank_chain.py",
        "v2_prerank_week.py",
        "v2_prerank_tables.py",
        "v2_prerank_lgb_timing.py",
        "v2_prerank_cold_timing.py",
        "v2_prerank_search.py",
        "v2_prerank_search_status.py",
        "v2_prerank_panels.py",
        "v2_prerank_lock.py",
    )  # fmt: skip
}
TORCH_MODULES = (
    "torch",
    "hmrec.recall.twotower",
    "hmrec.gpu_compute.device",
    "hmrec.gpu_compute.scoring",
    "hmrec.frozen_candidates.chains",
    "hmrec.frozen_candidates.models",
    "hmrec.frozen_candidates.week",
    "hmrec.recall_v2.sequential",
    *(f"hmrec.preranking.{name.removesuffix('.py')}" for name in TORCH_SIDE),
)
LABEL_ENTRIES = (
    "hmrec.eval.d_week_labels",
    "hmrec.eval.monitor",
    "hmrec.eval.ranker_eval",
    "hmrec.eval.final_eval",
    "hmrec.eval.diagnostic_labels",
    "hmrec.eval.t_eval_labels",
    "hmrec.eval.pipeline_labels",
)
STAGE3_LABELS = "hmrec.eval.df_week_labels"


def test_the_module_lists_are_complete() -> None:
    names = sorted(path.name for path in PACKAGE.glob("*.py"))
    assert names == sorted(PLAIN + TORCH_SIDE + LIGHTGBM_SIDE)


def test_each_side_loads_only_its_library() -> None:
    for name in (*PLAIN, *TORCH_SIDE, *LIGHTGBM_SIDE):
        imports = imported_modules(PACKAGE / name)
        for module in FORBIDDEN:
            if name in LIGHTGBM_SIDE and module == "lightgbm":
                continue
            assert not uses(imports, module), f"{name} imports {module}"
    for name in (*PLAIN, *LIGHTGBM_SIDE):
        imports = imported_modules(PACKAGE / name)
        for module in TORCH_MODULES:
            assert not uses(imports, module), f"{name} imports {module}"
    for name in LIGHTGBM_SIDE:
        assert uses(imported_modules(PACKAGE / name), "lightgbm"), name


def test_only_answers_reads_label_sets_and_nothing_builds_a_query_list() -> None:
    for name in (*PLAIN, *TORCH_SIDE, *LIGHTGBM_SIDE):
        imports = imported_modules(PACKAGE / name)
        for module in LABEL_ENTRIES:
            assert not uses(imports, module), (name, module)
        assert uses(imports, STAGE3_LABELS) == (name == "answers.py"), name
        assert not uses(imports, "hmrec.data.queries"), name
    entry = imported_modules(SRC / "eval" / "df_week_labels.py")
    assert not uses(entry, "hmrec.eval.d_week_labels") and uses(entry, "hmrec.data.queries")
    for path in [*SRC.rglob("*.py"), *(REPO / "scripts").glob("*.py")]:
        if path in (PACKAGE / "answers.py", SRC / "eval" / "df_week_labels.py"):
            continue
        assert not uses(imported_modules(path), STAGE3_LABELS), path


def test_only_the_milestones_scripts_and_stage_4_import_the_package() -> None:
    # v2-s4-m0: stage 4 reuses stage 3's code by import (the user's answer 3 of 2026-12-08).
    # v2-s5-m0: stage 5 reuses it by import too (AGENTS.md §5).
    stage4, stage5 = SRC / "ranking", SRC / "final_test"
    for path in [*SRC.rglob("*.py"), *(REPO / "scripts").glob("*.py")]:
        if PACKAGE in path.parents or path in SCRIPTS or stage4 in path.parents:
            continue
        # v2-s5-m2, v2-s5-m3 and stage 6: they reuse stage 5's path, and stage 3's code with it.
        reusers = (stage5, SRC / "kaggle", SRC / "depth_followup", SRC / "tick_v2",
                   SRC / "kept_weeks")  # fmt: skip
        if any(stage in path.parents for stage in reusers):
            continue
        if path.name.startswith(("v2_rank_", "v2_final_", "v2_kaggle", "v2_depth")):
            continue
        assert not uses(imported_modules(path), "hmrec.preranking"), path


def test_the_scripts_load_one_side_each() -> None:
    week = imported_modules(REPO / "scripts" / "v2_prerank_week.py", top_level_only=True)
    assert not uses(week, "hmrec.preranking.week") and not uses(week, "torch")
    lgb = imported_modules(REPO / "scripts" / "v2_prerank_lgb_timing.py")
    for module in TORCH_MODULES:
        assert not uses(lgb, module), module
    tables = imported_modules(REPO / "scripts" / "v2_prerank_tables.py")
    for module in (*TORCH_MODULES, "lightgbm"):
        assert not uses(tables, module), module
    # The search's job imports its run's side inside the job only; its status script neither.
    search = imported_modules(REPO / "scripts" / "v2_prerank_search.py", top_level_only=True)
    status = imported_modules(REPO / "scripts" / "v2_prerank_search_status.py")
    for module in (*TORCH_MODULES, "lightgbm", "hmrec.preranking.lgb_search",
                   "hmrec.preranking.lgb_check"):  # fmt: skip
        assert not uses(search, module), module
        assert not uses(status, module), module


def test_m2s_scripts_load_lightgbm_only_or_nothing() -> None:
    # The panels' job runs on the LightGBM side only; the laptop's lock script loads neither.
    panels = imported_modules(REPO / "scripts" / "v2_prerank_panels.py")
    for module in TORCH_MODULES:
        assert not uses(panels, module), module
    lock = imported_modules(REPO / "scripts" / "v2_prerank_lock.py")
    for module in (*TORCH_MODULES, "lightgbm", "hmrec.preranking.lgb_search",
                   "hmrec.preranking.lgb_panels"):  # fmt: skip
        assert not uses(lock, module), module
