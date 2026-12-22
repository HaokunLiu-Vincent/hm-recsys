"""The import rules of hmrec.recall_v2 and hmrec.recall_search (v2-s2-m0; AGENTS.md §5).

    - Only content, r7_coldstart and r9_content_active of recall_v2, and generate of
      recall_search, load torch; no module loads lightgbm, the Ranker, the weekly pipeline,
      a label entry of M6-M9 or a module that tunes.
    - recall_v2 reads no label and imports nothing of recall_search.
    - Only recall_search.evaluate reads labels (hmrec.eval.d_week_labels, D weeks only).
    - Only the milestone's scripts import the packages (recall_v2 also by recall_search and
      by the infra test's folder constant).
A new module of either package must be added to its lists below.
"""

from pathlib import Path

from test_weekly_code_rules import LIGHTGBM_MODULES, imported_modules, uses

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src" / "hmrec"
CHANNELS = SRC / "recall_v2"
SEARCH = SRC / "recall_search"
CHANNEL_PLAIN = (
    "__init__.py",
    "histories.py",
    "inputs.py",
    "r8_category_pop.py",
    "r10_transition.py",
    "r11_trending.py",
    "settings.py",
)
CHANNEL_TORCH = ("content.py", "r7_coldstart.py", "r9_content_active.py")
SEARCH_PLAIN = (
    "__init__.py",
    "evaluate.py",
    "measure.py",
    "records.py",
    "select.py",
    "settings.py",
)
SEARCH_TORCH = ("generate.py",)
FORBIDDEN = (
    *LIGHTGBM_MODULES,
    "hmrec.ranker",
    "hmrec.weekly",
    "hmrec.hpo",
    "hmrec.final",
    "hmrec.diagnostics",
    "hmrec.t_eval",
    "hmrec.calibration",
    "hmrec.tracking",
    "hmrec.eval.final_eval",
    "hmrec.eval.diagnostic_labels",
    "hmrec.eval.t_eval_labels",
    "hmrec.eval.pipeline_labels",
    "hmrec.eval.monitor",
    "hmrec.eval.ranker_eval",
)
SCRIPTS = {
    REPO / "scripts" / "v2_search_generate.py",
    REPO / "scripts" / "v2_search_evaluate.py",
    REPO / "scripts" / "v2_departments.py",
    REPO / "scripts" / "v2_search_selected.py",
}


def python_files() -> list[Path]:
    return [*SRC.rglob("*.py"), *(REPO / "scripts").glob("*.py")]


def test_the_module_lists_are_complete() -> None:
    assert sorted(p.name for p in CHANNELS.glob("*.py")) == sorted(CHANNEL_PLAIN + CHANNEL_TORCH)
    assert sorted(p.name for p in SEARCH.glob("*.py")) == sorted(SEARCH_PLAIN + SEARCH_TORCH)


def test_no_module_loads_lightgbm_and_only_the_torch_side_loads_torch() -> None:
    for folder, plain, torch_side in (
        (CHANNELS, CHANNEL_PLAIN, CHANNEL_TORCH),
        (SEARCH, SEARCH_PLAIN, SEARCH_TORCH),
    ):
        for name in (*plain, *torch_side):
            imports = imported_modules(folder / name)
            for module in FORBIDDEN:
                assert not uses(imports, module), f"{name} imports {module}"
        for name in plain:
            imports = imported_modules(folder / name)
            for module in ("torch", "hmrec.recall_search.generate", "hmrec.recall_v2.content"):
                assert not uses(imports, module), f"{name} imports {module}"
    # The parents of the jobs start the steps; torch is imported only in a step process.
    for script in ("v2_search_generate.py", "v2_search_evaluate.py"):
        top = imported_modules(REPO / "scripts" / script, top_level_only=True)
        assert not uses(top, "torch") and not uses(top, "hmrec.recall_search.generate"), script


def test_only_the_evaluation_reads_labels_and_the_channels_never() -> None:
    for name in (*CHANNEL_PLAIN, *CHANNEL_TORCH):
        imports = imported_modules(CHANNELS / name)
        assert not uses(imports, "hmrec.eval"), name
        assert not uses(imports, "hmrec.recall_search"), name
    for name in (*SEARCH_PLAIN, *SEARCH_TORCH):
        reads = uses(imported_modules(SEARCH / name), "hmrec.eval.d_week_labels")
        assert reads == (name == "evaluate.py"), name


def test_only_the_milestones_code_imports_the_packages() -> None:
    allowed_channels = {*SCRIPTS, REPO / "tests"}
    # v2-s2-m1: the search of R6 measures with this search's statistic and records
    # (hmrec.recall_search.measure, .select, .records, .settings); only its part D generates
    # R7 again (tests/unit/test_r6_search_code_rules.py).
    # v2-s2-m2: the search of R12 uses R12 (hmrec.recall_v2.sequential) and this search's
    # measurement and records (tests/unit/test_r12_search_code_rules.py).
    # v2-s2-m3: the union search measures with this search's labels and records too, and
    # part C generates R7-R11 with the lock's configurations and writes this search's records.
    searches = (
        SRC / "r6_search",
        SRC / "r12_search",
        SRC / "union_search",
        SRC / "frozen_candidates",
    )
    for path in python_files():
        if SEARCH in path.parents or CHANNELS in path.parents or path in SCRIPTS:
            continue
        if any(search in path.parents for search in searches):
            continue
        imports = imported_modules(path)
        if SRC / "preranking" in path.parents:
            # v2-s3-m0: the week's labels as arrays (measure), R11's statistic and settings,
            # and R12's vectors (infer) only; no channel is generated.
            used = {m for m in imports if m.startswith(("hmrec.recall_search", "hmrec.recall_v2"))}
            allowed = ("hmrec.recall_search.measure", "hmrec.recall_v2.r11_trending",
                       "hmrec.recall_v2.settings", "hmrec.recall_v2.sequential.infer")  # fmt: skip
            assert all(module.startswith(allowed) for module in used), (path, used)
            continue
        reusers = (SRC / "final_test", SRC / "kaggle", SRC / "depth_followup", SRC / "tick_v2",
                   SRC / "kept_weeks")  # fmt: skip
        if any(stage in path.parents for stage in reusers):
            # v2-s5-m0, v2-s5-m2, v2-s5-m3: the week's labels as arrays (measure) and R12's vectors
            # (infer) only.
            used = {m for m in imports if m.startswith(("hmrec.recall_search", "hmrec.recall_v2"))}
            allowed = ("hmrec.recall_search.measure", "hmrec.recall_v2.sequential.infer")
            assert all(module.startswith(allowed) for module in used), (path, used)
            continue
        if SRC / "ranking" in path.parents:
            # v2-s4-m0: the week's labels as arrays (measure), R12's vectors (infer), and R8's
            # and R10's own code for F3's pair scores (no channel adds a pair).
            used = {m for m in imports if m.startswith(("hmrec.recall_search", "hmrec.recall_v2"))}
            allowed = ("hmrec.recall_search.measure", "hmrec.recall_v2.settings",
                       "hmrec.recall_v2.sequential.infer", "hmrec.recall_v2.r8_category_pop",
                       "hmrec.recall_v2.r10_transition")  # fmt: skip
            assert all(module.startswith(allowed) for module in used), (path, used)
            continue
        assert not uses(imports, "hmrec.recall_search"), path
        assert not uses(imports, "hmrec.recall_v2"), (path, allowed_channels)
