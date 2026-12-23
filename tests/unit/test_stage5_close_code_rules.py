"""The import rules of hmrec.stage5_close (v2-s5-m4; AGENTS.md §5, §13; docs/proposal.md §5.14).

    - every module loads neither polars, torch nor lightgbm (checked by importing them in a fresh
      process): m4 runs on the laptop and computes from small tables;
    - the package imports only the standard library, its own modules, hmrec.config and
      hmrec.csv_records: no label door, no metric, no stage's package;
    - no other code imports the package, except its script and, from v2-s6-m4 on, the close of
      stage 6 (hmrec.stage6_close and its script), which reads and compares the bill with it.

A newly written module of the package must be added to MODULES.
"""

import subprocess
import sys
from pathlib import Path

from test_weekly_code_rules import imported_modules, uses

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src" / "hmrec"
PACKAGE = SRC / "stage5_close"
MODULES = ("__init__.py", "settings.py", "records.py", "position.py", "billing.py", "compare.py",
           "storage.py")  # fmt: skip
SCRIPT = REPO / "scripts" / "v2_stage5_close.py"
STAGE6 = SRC / "stage6_close"
STAGE6_SCRIPT = REPO / "scripts" / "v2_stage6_close.py"
ALLOWED = ("hmrec.config", "hmrec.csv_records", "hmrec.stage5_close")


def test_every_module_is_listed() -> None:
    assert sorted(path.name for path in PACKAGE.glob("*.py")) == sorted(MODULES)


def test_no_module_loads_polars_torch_or_lightgbm() -> None:
    names = [f"hmrec.stage5_close.{name.removesuffix('.py')}" for name in MODULES[1:]]
    program = ("import sys\n" + "".join(f"import {name}\n" for name in names)
               + "print('polars' in sys.modules, 'torch' in sys.modules,"
               " 'lightgbm' in sys.modules)\n")  # fmt: skip
    result = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True,
                            check=True)  # fmt: skip
    assert result.stdout.split() == ["False", "False", "False"]


def test_the_package_imports_only_the_config_the_csv_records_and_itself() -> None:
    for name in MODULES:
        for module in imported_modules(PACKAGE / name):
            if module.startswith("hmrec"):
                assert any(uses({module}, allowed) for allowed in ALLOWED), (name, module)


def test_only_the_script_and_the_close_of_stage_6_import_the_package() -> None:
    for path in [*SRC.rglob("*.py"), *(REPO / "scripts").glob("*.py")]:
        if {PACKAGE, STAGE6} & set(path.parents) or path in (SCRIPT, STAGE6_SCRIPT):
            continue
        assert not uses(imported_modules(path), "hmrec.stage5_close"), path
