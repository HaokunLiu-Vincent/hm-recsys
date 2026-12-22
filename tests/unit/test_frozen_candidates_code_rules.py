"""The import rules of hmrec.frozen_candidates (v2-s2-m3, parts B and C; AGENTS.md §5).

    - The plain modules load neither torch nor a torch-side module; no module loads lightgbm,
      the Ranker, the weekly pipeline, a label entry of M6-M9 or a module that tunes.
    - No module reads a label set: none imports a label entry (hmrec.eval.d_week_labels
      included). Only week.py builds a week's query list (hmrec.data.queries, its label sets
      dropped) and records that read first; only chains.py records the reads of a week's
      purchases for an update.
    - Only the milestone's scripts import the package, and part B's check
      (hmrec.union_search.lock_check) its lock module. Stage 3 (hmrec.preranking and its
      scripts, v2-s3-m0) reuses part C's code by import: the lock, the settings, the context,
      the job's stamp, the chains, the models, the steps and the week's channels.
A new module of the package must be added to its lists below.
"""

from pathlib import Path

from test_recall_search_code_rules import FORBIDDEN
from test_weekly_code_rules import imported_modules, uses

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src" / "hmrec"
PACKAGE = SRC / "frozen_candidates"
PLAIN = (
    "__init__.py", "check.py", "context.py", "job.py", "lock.py", "lock_inputs.py",
    "settings.py", "steps.py",
)  # fmt: skip
TORCH_SIDE = ("chains.py", "models.py", "week.py")
SCRIPTS = {
    REPO / "scripts" / name
    for name in (
        "v2_frozen_chain.py",
        "v2_frozen_week.py",
        "v2_frozen_check.py",
        "v2_recall_lock.py",
        "v2_lock_check.py",
    )  # fmt: skip
}
LOCK_READERS = {SRC / "union_search" / "lock_check.py"}
STAGE3 = SRC / "preranking"
# Stage 4 (hmrec.ranking, v2-s4-m0) reuses the same modules as stage 3 (the user's answer 3 of
# 2026-12-08: hmrec.ranking may import hmrec.preranking, which builds on these).
STAGE4 = SRC / "ranking"
# Stage 5 (hmrec.final_test, v2-s5-m0) reuses the same modules (AGENTS.md §5).
STAGE5 = SRC / "final_test"
KAGGLE = SRC / "kaggle"  # v2-s5-m2 reuses stage 5's path, and these modules, by import
DEPTH = SRC / "depth_followup"  # v2-s5-m3 reuses stage 5's path the same way
TICK = SRC / "tick_v2"  # v2-s6-m1: the tick reuses stage 5's path the same way
KEPT = SRC / "kept_weeks"  # v2-s6-m3: R12's repeats run stage 5's path on V4 the same way
STAGE3_ALLOWED = tuple(
    f"hmrec.frozen_candidates.{name}"
    for name in ("lock", "settings", "context", "job", "chains", "models", "steps", "week")
)
TORCH_MODULES = (
    "torch",
    "hmrec.recall.twotower",
    "hmrec.gpu_compute.scoring",
    "hmrec.gpu_compute.device",
    "hmrec.r6_search.models",
    "hmrec.recall_v2.sequential.model",
    "hmrec.recall_v2.sequential.train",
    "hmrec.recall_v2.sequential.infer",
    "hmrec.recall_v2.sequential.chain",
    *(f"hmrec.frozen_candidates.{name.removesuffix('.py')}" for name in TORCH_SIDE),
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


def test_the_module_lists_are_complete() -> None:
    assert sorted(path.name for path in PACKAGE.glob("*.py")) == sorted(PLAIN + TORCH_SIDE)


def test_no_module_loads_lightgbm_and_only_the_torch_side_loads_torch() -> None:
    for name in (*PLAIN, *TORCH_SIDE):
        imports = imported_modules(PACKAGE / name)
        for module in FORBIDDEN:
            assert not uses(imports, module), f"{name} imports {module}"
    for name in PLAIN:
        imports = imported_modules(PACKAGE / name)
        for module in TORCH_MODULES:
            assert not uses(imports, module), f"{name} imports {module}"


def test_no_module_reads_a_label_set_and_each_read_is_recorded() -> None:
    for name in (*PLAIN, *TORCH_SIDE):
        imports = imported_modules(PACKAGE / name)
        for module in LABEL_ENTRIES:
            assert not uses(imports, module), (name, module)
        assert uses(imports, "hmrec.data.queries") == (name == "week.py"), name
    week = imported_modules(PACKAGE / "week.py")
    assert "hmrec.eval.label_access.FV_QUERY_LIST_PURPOSE" in week
    chains = imported_modules(PACKAGE / "chains.py")
    assert "hmrec.eval.label_access.CHAIN_ROWS_PURPOSE" in chains


def test_only_the_milestones_scripts_import_the_package() -> None:
    for path in [*SRC.rglob("*.py"), *(REPO / "scripts").glob("*.py")]:
        if PACKAGE in path.parents or path in SCRIPTS:
            continue
        imports = imported_modules(path)
        if (
            STAGE3 in path.parents
            or STAGE4 in path.parents
            or STAGE5 in path.parents
            or KAGGLE in path.parents
            or DEPTH in path.parents
            or TICK in path.parents
            or KEPT in path.parents
            or path.name.startswith(
                ("v2_prerank_", "v2_rank_", "v2_final_", "v2_kaggle", "v2_depth")
            )
        ):
            frozen = {module for module in imports if module.startswith("hmrec.frozen_candidates")}
            assert all(module.startswith(STAGE3_ALLOWED) for module in frozen), path
            continue
        if path in LOCK_READERS:
            frozen = {module for module in imports if module.startswith("hmrec.frozen_candidates")}
            assert all(module.startswith("hmrec.frozen_candidates.lock") for module in frozen)
            continue
        assert not uses(imports, "hmrec.frozen_candidates"), path
