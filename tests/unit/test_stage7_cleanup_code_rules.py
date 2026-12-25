"""The import rules of hmrec.stage7_cleanup (v2-s7-m0; AGENTS.md §5, §13; docs/mlops_v2.md §13.6).

    - every module loads neither polars, torch nor lightgbm (checked by importing them in a fresh
      process): the lists are made on the laptop from small tables;
    - the package imports only the standard library, its own modules, hmrec.config,
      hmrec.csv_records and hmrec.stage6_close, whose rules of the keep set it applies again;
    - no module calls a command or a service, and none removes a file: what deletes in the cloud is
      infra/operate.sh and infra/delete_images.sh, for this milestone only;
    - no other code imports the package, except its script.

A newly written module of the package must be added to MODULES.
"""

import subprocess
import sys
from pathlib import Path

from test_weekly_code_rules import imported_modules, uses

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src" / "hmrec"
PACKAGE = SRC / "stage7_cleanup"
MODULES = (
    "__init__.py",
    "after.py",
    "deletion.py",
    "differences.py",
    "images.py",
    "judge.py",
    "lists.py",
    "mirror.py",
    "records.py",
    "resources.py",
    "retention.py",
    "settings.py",
    "steps.py",
    "versions.py",
)
SCRIPT = REPO / "scripts" / "v2_stage7_cleanup.py"
ALLOWED = ("hmrec.config", "hmrec.csv_records", "hmrec.stage6_close", "hmrec.stage7_cleanup")
# What would call a command, a service or remove something. PROBE of mirror.py is a text that is
# run in the sandbox without a network, by the script.
CALLS = ("subprocess", "urllib.request", "http", "socket", "requests", "google", "shutil")
REMOVES = ("unlink", "rmtree", "os.remove", "rmdir")


def test_every_module_is_listed() -> None:
    assert sorted(path.name for path in PACKAGE.glob("*.py")) == sorted(MODULES)


def test_no_module_loads_polars_torch_or_lightgbm() -> None:
    names = [f"hmrec.stage7_cleanup.{name.removesuffix('.py')}" for name in MODULES[1:]]
    program = ("import sys\n" + "".join(f"import {name}\n" for name in names)
               + "print('polars' in sys.modules, 'torch' in sys.modules,"
               " 'lightgbm' in sys.modules)\n")  # fmt: skip
    result = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True,
                            check=True)  # fmt: skip
    assert result.stdout.split() == ["False", "False", "False"]


def test_the_package_imports_only_what_its_lists_need_and_calls_nothing() -> None:
    for name in MODULES:
        for module in imported_modules(PACKAGE / name):
            if module.startswith("hmrec"):
                assert any(uses({module}, allowed) for allowed in ALLOWED), (name, module)
            assert not any(uses({module}, call) for call in CALLS), (name, module)


def test_nothing_of_it_removes_a_file() -> None:
    for path in [*(PACKAGE / name for name in MODULES), SCRIPT]:
        text = path.read_text(encoding="utf-8")
        assert not any(word in text for word in REMOVES), path


def test_only_the_script_imports_the_package() -> None:
    for path in [*SRC.rglob("*.py"), *(REPO / "scripts").glob("*.py")]:
        if PACKAGE in path.parents or path == SCRIPT:
            continue
        assert not uses(imported_modules(path), "hmrec.stage7_cleanup"), path
