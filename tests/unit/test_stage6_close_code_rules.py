"""The import rules of hmrec.stage6_close (v2-s6-m4; AGENTS.md §5, §13; docs/mlops_v2.md §13).

    - every module loads neither polars, torch nor lightgbm (checked by importing them in a fresh
      process): the lists and the bill are made on the laptop from small tables;
    - the package imports only the standard library, its own modules, hmrec.config and
      hmrec.stage5_close, whose reading and comparing of the bill it reuses;
    - no module holds a word that deletes: these are lists;
    - no other code imports the package, except its script and hmrec.stage7_cleanup with its script
      (v2-s7-m0), whose lists are made by the same rules of the keep set.

A newly written module of the package must be added to MODULES.
"""

import subprocess
import sys
from pathlib import Path

from test_weekly_code_rules import imported_modules, uses

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src" / "hmrec"
PACKAGE = SRC / "stage6_close"
MODULES = ("__init__.py", "settings.py", "bucket.py", "images.py", "resources.py", "bill.py")
SCRIPT = REPO / "scripts" / "v2_stage6_close.py"
ALLOWED = ("hmrec.config", "hmrec.stage5_close", "hmrec.stage6_close")
# Who may read these modules beside the script (AGENTS.md §5).
READER = SRC / "stage7_cleanup"
READERS_SCRIPT = REPO / "scripts" / "v2_stage7_cleanup.py"


def test_every_module_is_listed() -> None:
    assert sorted(path.name for path in PACKAGE.glob("*.py")) == sorted(MODULES)


def test_no_module_loads_polars_torch_or_lightgbm() -> None:
    names = [f"hmrec.stage6_close.{name.removesuffix('.py')}" for name in MODULES[1:]]
    program = ("import sys\n" + "".join(f"import {name}\n" for name in names)
               + "print('polars' in sys.modules, 'torch' in sys.modules,"
               " 'lightgbm' in sys.modules)\n")  # fmt: skip
    result = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True,
                            check=True)  # fmt: skip
    assert result.stdout.split() == ["False", "False", "False"]


def test_the_package_imports_only_the_config_stage_5s_close_and_itself() -> None:
    for name in MODULES:
        for module in imported_modules(PACKAGE / name):
            if module.startswith("hmrec"):
                assert any(uses({module}, allowed) for allowed in ALLOWED), (name, module)


def test_nothing_of_it_deletes() -> None:
    for path in [*(PACKAGE / name for name in MODULES), SCRIPT]:
        text = path.read_text(encoding="utf-8")
        assert not any(word in text for word in ("unlink", "rmtree", "os.remove", "rmdir")), path


def test_only_the_script_and_stage_7s_clean_up_import_the_package() -> None:
    for path in [*SRC.rglob("*.py"), *(REPO / "scripts").glob("*.py")]:
        if {PACKAGE, READER} & set(path.parents) or path in (SCRIPT, READERS_SCRIPT):
            continue
        assert not uses(imported_modules(path), "hmrec.stage6_close"), path
