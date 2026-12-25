"""Run the unit tests in parts, side by side (`make test-fast`; v2-s6-m3).

torch and LightGBM never share a process (tests/conftest.py), so the fast suite was two pytest
processes, one after the other: 152 s and 44 s on the laptop when v2-s6-m3 began, against a target
of one minute (AGENTS.md §7). Here each side's test files are split into parts, every part is a
pytest process of its own side, and the parts run at the same time.

    uv run python tests/run_parts.py            every part of both sides
    uv run python tests/run_parts.py --parts 1  one part per side, still side by side

What it keeps: every test file is in exactly one part and every part's result counts, so the run
fails if any test fails, if a part is stopped, or if a part collects nothing. A failing part's
whole output is printed. What it does not replace: CI runs `make test-torch-side` and
`make test-lightgbm-side`, one process each, and so can anyone.

The parts are balanced by SLOW_SECONDS, measured on the laptop on 2026-12-22 while the eight parts
ran. A file that is not named there counts DEFAULT_SECONDS; a wrong number costs time, never a test.
"""

import argparse
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from suite_sides import LIGHTGBM_OPTION, is_lightgbm_side

UNIT_TESTS = Path(__file__).resolve().parent / "unit"
TORCH_PARTS, LIGHTGBM_PARTS = 6, 2
DEFAULT_SECONDS = 0.4
SLOW_SECONDS = {
    "test_ranking_final_dcn.py": 21.4,
    "test_ranking_dcn_search_job.py": 14.8,
    "test_stage7_cleanup_commands.py": 14.6,
    "test_deepfm_study.py": 10.0,
    "test_deepfm_trial.py": 7.8,
    "test_weekly_driver.py": 7.4,
    "test_ranker_weekly_steps.py": 7.0,
    "test_r12_search_run.py": 6.3,
    "test_deepfm_extension.py": 5.4,
    "test_stage7_cleanup_image_script.py": 5.1,
    "test_diag_run.py": 5.4,
    "test_t_eval_gate.py": 4.6,
    "test_infra_rules.py": 4.2,
    "test_ranking_dcn_job.py": 4.2,
    "test_deepfm_cache.py": 4.1,
    "test_deepfm_rescore.py": 3.8,
    "test_depth_followup_code_rules.py": 3.8,
    "test_kaggle_code_rules.py": 3.8,
    "test_ranker_ranking_search.py": 3.7,
    "test_t_eval_code_rules.py": 3.5,
    "test_tick_v2_code_rules.py": 3.5,
    "test_final_test_code_rules.py": 3.3,
    "test_t_eval_trial.py": 3.2,
    "test_git_state.py": 3.1,
    "test_platform_report.py": 3.1,
    "test_calibration_r6_repeatability.py": 3.0,
    "test_r6_search_run.py": 3.0,
    "test_kept_weeks_code_rules.py": 2.8,
    "test_t_eval_run.py": 2.8,
    "test_ranker_runtime.py": 2.6,
    "test_final_process.py": 2.5,
    "test_pipeline_trial_code_rules.py": 2.5,
    "test_final_run.py": 2.4,
    "test_ranking_code_rules.py": 2.4,
    "test_calibration_code_rules.py": 2.1,
    "test_preranking_code_rules.py": 2.1,
}


@dataclass(frozen=True)
class Part:
    """One pytest process.

    Attributes:
        name: "torch side 1 of 6".
        lightgbm: True for the LightGBM side.
        files: Its test files.
    """

    name: str
    lightgbm: bool
    files: tuple[Path, ...]


def balanced(files: Sequence[Path], parts: int) -> list[tuple[Path, ...]]:
    """The files in `parts` groups of about the same time: the slowest first, to the least loaded.

    A group is never empty: there are at most as many groups as files.
    """
    groups: list[list[Path]] = [[] for _ in range(min(parts, len(files)))]
    loads = [0.0] * len(groups)
    ordered = sorted(files, key=lambda path: (-SLOW_SECONDS.get(path.name, DEFAULT_SECONDS), path))
    for path in ordered:
        lightest = loads.index(min(loads))
        groups[lightest].append(path)
        loads[lightest] += SLOW_SECONDS.get(path.name, DEFAULT_SECONDS)
    return [tuple(sorted(group)) for group in groups]


def plan(files: Sequence[Path], torch_parts: int, lightgbm_parts: int) -> list[Part]:
    """Every part of both sides; each file in exactly one."""
    parts = []
    for side, lightgbm, count in (("torch side", False, torch_parts),
                                  ("LightGBM side", True, lightgbm_parts)):  # fmt: skip
        own = [path for path in files if is_lightgbm_side(path) == lightgbm]
        groups = balanced(own, count)
        parts += [Part(f"{side} {number} of {len(groups)}", lightgbm, group)
                  for number, group in enumerate(groups, start=1)]  # fmt: skip
    return parts


def command(part: Part) -> list[str]:
    """The part's pytest call. No cache is written: the parts would overwrite one another's."""
    options = [LIGHTGBM_OPTION] if part.lightgbm else []
    return [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *options,
            *map(str, part.files)]  # fmt: skip


def say(line: str) -> None:
    """One line of the run's report, at once."""
    sys.stdout.write(f"{line}\n")
    sys.stdout.flush()


def run(parts: Sequence[Part]) -> list[str]:
    """Run every part at once; the names of the parts that failed (a failure's output printed)."""
    failed = []
    with tempfile.TemporaryDirectory() as folder:
        started = time.perf_counter()
        running = []
        for number, part in enumerate(parts):
            output = Path(folder) / f"{number}.txt"
            with output.open("wb") as handle:
                process = subprocess.Popen(command(part), stdout=handle, stderr=subprocess.STDOUT)
            running.append((part, output, process))
        for part, output, process in running:
            status = process.wait()
            text = output.read_text(encoding="utf-8", errors="replace")
            if status != 0:
                failed.append(part.name)
                say(text)
            lines = [line for line in text.splitlines() if " in " in line and line[:1].isdigit()]
            say(f"{part.name}: {lines[-1] if lines else 'no summary'} (status {status})")
        say(f"{len(parts)} parts in {time.perf_counter() - started:.1f} s; failed: {failed}")
    return failed


def main() -> int:
    """0 if every part passed, else 1."""
    parser = argparse.ArgumentParser(description="Run the unit tests in parts, side by side.")
    parser.add_argument("--parts", type=int, default=0, help="parts per side (default: 6 and 2)")
    asked = parser.parse_args().parts
    files = sorted(UNIT_TESTS.glob("test_*.py"))
    return 1 if run(plan(files, asked or TORCH_PARTS, asked or LIGHTGBM_PARTS)) else 0


if __name__ == "__main__":
    raise SystemExit(main())
