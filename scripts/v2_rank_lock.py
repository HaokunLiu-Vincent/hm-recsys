"""CLI for v2-s4-m3: write or check the lock of the ranker, configs/v2/rank.lock.yaml (laptop).

    uv run python scripts/v2_rank_lock.py write    # once, from committed tables and configs
    uv run python scripts/v2_rank_lock.py check    # every source still has its sha256

write refuses an existing lock (it is written once and never replaced), and refuses to write if
an added DCNv2 run beats C (m3 stops before the lock). Reads no label.

Exit code 0: the lock is written, or checked.
"""

import argparse
import logging
import sys

from hmrec.config import load_selection_rule
from hmrec.logging_utils import get_logger, setup_logging
from hmrec.paths import get_paths
from hmrec.ranking.dcn_search_settings import load_dcn_search_settings
from hmrec.ranking.final_lock import build_lock, read_lock, write_lock
from hmrec.ranking.final_settings import load_final_settings

LOGGER = get_logger("scripts.v2_rank_lock")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Write or check the lock of the ranker.")
    parser.add_argument("action", choices=("write", "check"))
    return parser.parse_args()


def main() -> int:
    """Write or check the lock."""
    args = parse_args()
    setup_logging(logging.INFO)
    project = get_paths()
    rule = load_selection_rule(project.selection_rule_file)
    settings = load_final_settings(project.ranking_final_file, project.project_root, rule)
    path = project.project_root / settings.lock.file
    if args.action == "write":
        phase_b = load_dcn_search_settings(project.project_root / settings.sources["dcnv2"].config,
                                           project.project_root, rule)  # fmt: skip
        lock = build_lock(project.project_root, settings, phase_b, rule)
        write_lock(path, lock)
        LOGGER.info("lock written: serve %s; decision %s", lock["serve"], lock["decision"])
    else:
        lock = read_lock(project.project_root, path)
        LOGGER.info("lock checked: serve %s; %d sources unchanged", lock["serve"],
                    len(lock["sources"]))  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
