"""The import rules of hmrec.ranking (v2-s4-m0; AGENTS.md §5).

    - The plain modules load neither torch nor lightgbm nor a torch-side module; the torch side
      (chain, week, wide) never loads lightgbm; the LightGBM side (prerank_lgb, timing) never
      loads torch or a torch-side module. No module loads the weekly pipeline, a module that
      tunes or selects, or a label entry of M6-M9 or of stages 2 and 3. Of v1's Ranker only
      hmrec.ranker.sampling (v1's draw, no LightGBM) is imported by a plain module, and only
      timing (v2-s4-m0) and lgb_search (v2-s4-m1) import hmrec.ranker.v2_entry (the user's
      answer 3 and approval 5 of 2026-12-08).
    - Only answers.py reads label sets, through hmrec.eval.fv_week_labels (F and V weeks only,
      each read recorded first), and nothing else imports that entry. No module builds a
      week's query list: the lists are the frozen candidates'.
    - Only the milestone's scripts import the package; the week script imports the torch side
      only inside a step process.
A new module of the package must be added to its lists below.
"""

from pathlib import Path

from test_preranking_code_rules import LABEL_ENTRIES, TORCH_MODULES
from test_weekly_code_rules import imported_modules, uses

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src" / "hmrec"
PACKAGE = SRC / "ranking"
PLAIN = (
    "__init__.py", "answers.py", "baselines.py", "check.py", "columns.py", "context.py",
    "f3.py", "job.py", "labels_job.py", "records.py", "samples.py", "settings.py", "steps.py",
    "vpath.py",
    # v2-s6-m3: which checkpoint a table's features came from.
    "trace.py",
    # v2-s4-m1: the search of the LightGBM ranker.
    "search_context.py", "search_inputs.py", "search_measure.py", "search_plan.py",
    "search_records.py", "search_rule.py", "search_settings.py",
    # v2-s4-m2: phase A of DCNv2 (its settings, walk, records, context, gate job and report).
    "dcn_settings.py", "dcn_plan.py", "dcn_records.py", "dcn_context.py", "dcn_gate.py",
    "dcn_report.py",
    # v2-s4-m2: phase B of DCNv2 (its settings, rule, walk, records, context, blends job and
    # report; the item ID's vocabulary and the attention's histories).
    "dcn_search_settings.py", "dcn_search_rule.py", "dcn_search_plan.py",
    "dcn_search_records.py", "dcn_search_context.py", "dcn_search_blends.py",
    "dcn_search_report.py", "dcn_ids.py", "dcn_history.py",
    # v2-s4-m3: the arms side by side and the lock (its settings, records, walk, context, lock,
    # arms job, lock-blend job and report).
    "final_settings.py", "final_records.py", "final_plan.py", "final_context.py",
    "final_lock.py", "final_arms.py", "final_lock_blend.py", "final_report.py",
)  # fmt: skip
TORCH_SIDE = (
    "chain.py", "week.py", "wide.py",
    # v2-s4-m2: DCNv2 (the model, its inputs, order, training, scoring and job).
    "dcn_model.py", "dcn_inputs.py", "dcn_order.py", "dcn_train.py", "dcn_score.py",
    "dcn_job.py",
    # v2-s4-m2: phase B's training parts.
    "dcn_search_job.py",
    # v2-s4-m3: the added DCNv2 runs and lock-dcn.
    "final_dcn.py",
)  # fmt: skip
LIGHTGBM_SIDE = (
    "prerank_lgb.py", "timing.py", "lgb_search.py", "lgb_rescore.py",
    # v2-s4-m3: the LightGBM runs and lock-lgb.
    "final_lgb.py",
)  # fmt: skip
SCRIPTS = {
    REPO / "scripts" / f"v2_rank_{name}.py"
    for name in (
        "chain",
        "week",
        "prerank",
        "wide",
        "labels",
        "timing",
        "search",
        "search_status",
        "dcn",
        "dcn_status",
        "dcn_search",
        "dcn_search_status",
        "final",
        "final_status",
        "lock",
    )
}
RANKING_TORCH = (*TORCH_MODULES, *(f"hmrec.ranking.{n.removesuffix('.py')}" for n in TORCH_SIDE))
NEVER = (
    "hmrec.weekly", "hmrec.hpo", "hmrec.final", "hmrec.diagnostics", "hmrec.t_eval",
    "hmrec.calibration", "hmrec.tracking", "hmrec.deepfm", "hmrec.recall_search.select",
    "hmrec.eval.df_week_labels", *LABEL_ENTRIES,
)  # fmt: skip
STAGE4_LABELS = "hmrec.eval.fv_week_labels"
V2_ENTRY = "hmrec.ranker.v2_entry"


def test_the_module_lists_are_complete() -> None:
    names = sorted(path.name for path in PACKAGE.glob("*.py"))
    assert names == sorted(PLAIN + TORCH_SIDE + LIGHTGBM_SIDE)


def test_each_side_loads_only_its_library() -> None:
    for name in (*PLAIN, *TORCH_SIDE, *LIGHTGBM_SIDE):
        imports = imported_modules(PACKAGE / name)
        for module in NEVER:
            assert not uses(imports, module), f"{name} imports {module}"
        if name not in LIGHTGBM_SIDE:
            assert not uses(imports, "lightgbm"), name
            ranker = {module for module in imports if module.startswith("hmrec.ranker.")}
            assert ranker <= {"hmrec.ranker.sampling", "hmrec.ranker.sampling.negative_orders"}
    for name in (*PLAIN, *LIGHTGBM_SIDE):
        imports = imported_modules(PACKAGE / name)
        for module in RANKING_TORCH:
            assert not uses(imports, module), f"{name} imports {module}"
    for name in LIGHTGBM_SIDE:
        assert uses(imported_modules(PACKAGE / name), "lightgbm"), name


def test_only_timing_and_lgb_search_import_the_v2_entry_of_v1s_ranker() -> None:
    for name in (*PLAIN, *TORCH_SIDE, *LIGHTGBM_SIDE):
        expected = name in ("timing.py", "lgb_search.py")
        assert uses(imported_modules(PACKAGE / name), V2_ENTRY) == expected, name


def test_only_answers_reads_label_sets_and_nothing_builds_a_query_list() -> None:
    for name in (*PLAIN, *TORCH_SIDE, *LIGHTGBM_SIDE):
        imports = imported_modules(PACKAGE / name)
        assert uses(imports, STAGE4_LABELS) == (name == "answers.py"), name
        assert not uses(imports, "hmrec.data.queries"), name
    entry = imported_modules(SRC / "eval" / "fv_week_labels.py")
    assert uses(entry, "hmrec.data.queries") and not uses(entry, "hmrec.eval.d_week_labels")
    for path in [*SRC.rglob("*.py"), *(REPO / "scripts").glob("*.py")]:
        if path in (PACKAGE / "answers.py", SRC / "eval" / "fv_week_labels.py"):
            continue
        assert not uses(imported_modules(path), STAGE4_LABELS), path


def test_only_the_milestones_scripts_import_the_package() -> None:
    # v2-s5-m0: stage 5 reuses stage 4's code by import (AGENTS.md §5).
    stage5 = SRC / "final_test"
    for path in [*SRC.rglob("*.py"), *(REPO / "scripts").glob("*.py")]:
        if PACKAGE in path.parents or path in SCRIPTS or stage5 in path.parents:
            continue
        # v2-s5-m2, v2-s5-m3 and stage 6: they reuse stage 5's path, and stage 4's code with it.
        reusers = (SRC / "kaggle", SRC / "depth_followup", SRC / "tick_v2", SRC / "kept_weeks")
        if any(stage in path.parents for stage in reusers):
            continue
        if path.name.startswith(("v2_final_", "v2_kaggle", "v2_depth")):
            continue
        if path.name == "v2_drill_results.py":
            # v2-s6-m4: the drills' tables are written once with stage 4's writer, nothing else.
            used = {name for name in imported_modules(path) if name.startswith("hmrec.ranking")}
            assert used <= {"hmrec.ranking.records", "hmrec.ranking.records.write_once"}, used
            continue
        assert not uses(imported_modules(path), "hmrec.ranking"), path


def test_the_scripts_load_one_side_each() -> None:
    week = imported_modules(REPO / "scripts" / "v2_rank_week.py", top_level_only=True)
    assert not uses(week, "hmrec.ranking.week") and not uses(week, "torch")
    for name in ("prerank", "timing"):
        imports = imported_modules(REPO / "scripts" / f"v2_rank_{name}.py")
        for module in RANKING_TORCH:
            assert not uses(imports, module), (name, module)
    for name in ("chain", "wide", "labels"):
        assert not uses(imported_modules(REPO / "scripts" / f"v2_rank_{name}.py"), "lightgbm")
    # v2-s4-m1: the search's job imports the LightGBM side only inside the job; the status
    # script on the laptop never does.
    search = imported_modules(REPO / "scripts" / "v2_rank_search.py", top_level_only=True)
    assert not uses(search, "hmrec.ranking.lgb_search") and not uses(search, "lightgbm")
    status = imported_modules(REPO / "scripts" / "v2_rank_search_status.py")
    assert not uses(status, "hmrec.ranking.lgb_search") and not uses(status, "lightgbm")
    # v2-s4-m2: the DCNv2 job imports its part's side only inside the job; the status script
    # loads neither side.
    dcn = imported_modules(REPO / "scripts" / "v2_rank_dcn.py", top_level_only=True)
    for module in (*RANKING_TORCH, "hmrec.ranking.lgb_rescore", "lightgbm", "torch"):
        assert not uses(dcn, module), module
    dcn_status = imported_modules(REPO / "scripts" / "v2_rank_dcn_status.py")
    for module in (*RANKING_TORCH, "hmrec.ranking.lgb_rescore", "lightgbm", "torch"):
        assert not uses(dcn_status, module), module
    # Phase B: the job imports the torch side only inside the job (the blends part loads
    # neither side); the status script loads neither side.
    search = imported_modules(REPO / "scripts" / "v2_rank_dcn_search.py", top_level_only=True)
    for module in (*RANKING_TORCH, "lightgbm", "torch"):
        assert not uses(search, module), module
    search_status = imported_modules(REPO / "scripts" / "v2_rank_dcn_search_status.py")
    for module in (*RANKING_TORCH, "lightgbm", "torch"):
        assert not uses(search_status, module), module
    # v2-s4-m3: the job imports its part's side only inside the job; the status and lock
    # scripts on the laptop load neither side.
    final = imported_modules(REPO / "scripts" / "v2_rank_final.py", top_level_only=True)
    for module in (*RANKING_TORCH, "hmrec.ranking.final_lgb", "lightgbm", "torch"):
        assert not uses(final, module), module
    for name in ("v2_rank_final_status.py", "v2_rank_lock.py"):
        imports = imported_modules(REPO / "scripts" / name)
        for module in (*RANKING_TORCH, "hmrec.ranking.final_lgb", "lightgbm", "torch"):
            assert not uses(imports, module), (name, module)
