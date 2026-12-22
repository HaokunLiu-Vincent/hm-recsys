"""The import rules of R12 and of the search of R12 (v2-s2-m2; AGENTS.md §5).

    hmrec.recall_v2.sequential (R12, ported from the reference repository):
      - settings loads neither torch nor polars; no module loads lightgbm, the Ranker, the
        weekly pipeline, a label entry or anything of the search;
      - R6's loss, category encoding and item tower are imported from v1's two-tower code,
        never copied: no module defines a loss, a CategoryEncoder or an ItemTower;
      - no customer field: nothing of v1's customer profile is imported.
    hmrec.r12_search:
      - the plain modules load neither torch nor a torch-side module; no module loads
        lightgbm, the Ranker, the weekly pipeline, a label entry of M6-M9 or a module that
        tunes;
      - only measure reads label sets (hmrec.eval.d_week_labels, D weeks only); update
        records its reads of a D week's purchases (hmrec.eval.label_access) first;
      - only the milestone's scripts import it, and only it and its scripts import R12.
A new module of either package must be added to its lists below.
"""

from pathlib import Path

from test_recall_search_code_rules import FORBIDDEN
from test_weekly_code_rules import imported_modules, uses

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src" / "hmrec"
CHANNEL = SRC / "recall_v2" / "sequential"
SEARCH = SRC / "r12_search"
FROZEN = SRC / "frozen_candidates"  # v2-s2-m3, part C
STAGE3 = SRC / "preranking"  # v2-s3-m0
STAGE4 = SRC / "ranking"  # v2-s4-m0
STAGE5 = SRC / "final_test"  # v2-s5-m0
CHANNEL_PLAIN = ("__init__.py", "settings.py")
CHANNEL_TORCH = ("chain.py", "data.py", "infer.py", "model.py", "train.py")
SEARCH_PLAIN = ("__init__.py", "context.py", "records.py", "select.py", "settings.py", "stages.py")
SEARCH_TORCH = ("job.py", "measure.py", "part_d.py", "timing.py", "train.py", "update.py")
SCRIPTS = {
    REPO / "scripts" / name
    for name in (
        "v2_r12_train.py",
        "v2_r12_measure.py",
        "v2_r12_select.py",
        "v2_r12_update.py",
        "v2_r12_part_d.py",
        "v2_r12_selected.py",
        "v2_r12_timing.py",
    )
}
TORCH_MODULES = (
    "torch",
    "hmrec.recall.twotower",
    "hmrec.gpu_compute.scoring",
    "hmrec.gpu_compute.device",
    "hmrec.r6_search.measure",
    *(f"hmrec.recall_v2.sequential.{name.removesuffix('.py')}" for name in CHANNEL_TORCH),
    *(f"hmrec.r12_search.{name.removesuffix('.py')}" for name in SEARCH_TORCH),
)


def python_files() -> list[Path]:
    return [*SRC.rglob("*.py"), *(REPO / "scripts").glob("*.py")]


def test_the_module_lists_are_complete() -> None:
    assert sorted(p.name for p in CHANNEL.glob("*.py")) == sorted(CHANNEL_PLAIN + CHANNEL_TORCH)
    assert sorted(p.name for p in SEARCH.glob("*.py")) == sorted(SEARCH_PLAIN + SEARCH_TORCH)


def test_no_module_loads_lightgbm_and_only_the_torch_side_loads_torch() -> None:
    for folder, plain, torch_side in (
        (CHANNEL, CHANNEL_PLAIN, CHANNEL_TORCH),
        (SEARCH, SEARCH_PLAIN, SEARCH_TORCH),
    ):
        for name in (*plain, *torch_side):
            imports = imported_modules(folder / name)
            for module in FORBIDDEN:
                assert not uses(imports, module), f"{name} imports {module}"
        for name in plain:
            imports = imported_modules(folder / name)
            for module in (*TORCH_MODULES, "polars"):
                if name == "settings.py" or module != "polars":
                    assert not uses(imports, module), f"{folder.name}/{name} imports {module}"


def test_r12_reads_no_label_and_uses_r6s_loss_and_encoding_by_import() -> None:
    for name in (*CHANNEL_PLAIN, *CHANNEL_TORCH):
        imports = imported_modules(CHANNEL / name)
        for module in ("hmrec.eval", "hmrec.r12_search", "hmrec.r6_search", "hmrec.recall_search"):
            assert not uses(imports, module), (name, module)
        # No customer field: v1's profile builder and columns are never read.
        for name_of_profile in ("PROFILE_COLUMNS", "build_customer_profiles", "UserTower"):
            assert not any(module.endswith(name_of_profile) for module in imports), name
        text = (CHANNEL / name).read_text(encoding="utf-8")
        for definition in (
            "class ItemTower",
            "class CategoryEncoder",
            "def multi_positive_logq_loss",
            "def article_log_q",
            "def build_samples",
        ):
            assert definition not in text, (name, definition)
    model = imported_modules(CHANNEL / "model.py")
    assert {
        "hmrec.recall.twotower.model.ItemTower",
        "hmrec.recall.twotower.model.CategoryEncoder",
    } <= model
    train = imported_modules(CHANNEL / "train.py")
    assert "hmrec.recall.twotower.loss.multi_positive_logq_loss" in train


def test_only_measure_reads_label_sets_and_update_records_its_reads() -> None:
    for name in (*SEARCH_PLAIN, *SEARCH_TORCH):
        reads = uses(imported_modules(SEARCH / name), "hmrec.eval.d_week_labels")
        assert reads == (name == "measure.py"), name
    update = imported_modules(SEARCH / "update.py")
    assert "hmrec.eval.label_access.record_label_access" in update
    assert "hmrec.eval.label_access.R12_UPDATE_ROWS_PURPOSE" in update


def test_only_the_milestones_code_imports_the_packages() -> None:
    for path in python_files():
        if SEARCH in path.parents or CHANNEL in path.parents or path in SCRIPTS:
            continue
        imports = imported_modules(path)
        if FROZEN in path.parents:
            # v2-s2-m3, part C: R12's chain is continued and scored with R12 itself and the
            # search's settings (the configuration of the lock's base and update) only.
            used = {
                module.split(".")[2] for module in imports if module.startswith("hmrec.r12_search.")
            }
            assert used <= {"settings"}, (path, used)
            continue
        assert not uses(imports, "hmrec.r12_search"), path
        stages = (STAGE3, STAGE4, STAGE5, SRC / "kaggle", SRC / "tick_v2", SRC / "kept_weeks")
        if any(stage in path.parents for stage in stages):
            # v2-s3-m0, v2-s4-m0, v2-s5-m0 (and v2-s5-m2's hmrec.kaggle, v2-s6-m1's tick and its
            # chain comparison): R12's continued chain is scored into vectors (infer only),
            # through part C's code; nothing of R12 is trained here (the chain is part C's code).
            used = {module for module in imports if module.startswith("hmrec.recall_v2.sequential")}
            assert all(module.startswith("hmrec.recall_v2.sequential.infer") for module in used)
            continue
        if path == SRC / "union_search" / "ceiling_generate.py":
            # v2-s2-m3, part A's second run: R12's committed vectors are read and scored
            # (hmrec.recall_v2.sequential.infer only: nothing is trained).
            used = {module for module in imports if module.startswith("hmrec.recall_v2.sequential")}
            assert all(module.startswith("hmrec.recall_v2.sequential.infer") for module in used)
            continue
        assert not uses(imports, "hmrec.recall_v2.sequential"), path
