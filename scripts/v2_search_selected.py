"""CLI for v2-s2-m0: write configs/v2/recall_selected.yaml from the search's selection table.

    uv run python scripts/v2_search_selected.py \
        --user-choice r11_trending=r11_trending.momentum_3d.global

Reads results/v2_s2_m0/search_selection.csv (a copy of the evaluation job's table) and the
grids of configs/v2/recall_search.yaml; writes the selected configuration of every searched
channel, with all its fields (hmrec.recall_search.select.selected_document). A channel the
rule left to the user takes the configuration named by --user-choice (the user's decision,
recorded in docs/decisions.md; hmrec.recall_search.select.apply_user_choices); the table
itself is not changed. Runs on the laptop; reads no label. The file is written once; it is
not a lock (v2-s2-m2 writes the lock).
"""

import argparse
import sys

import yaml

from hmrec.csv_records import read_rows
from hmrec.logging_utils import get_logger, setup_logging
from hmrec.paths import get_paths
from hmrec.recall_search.evaluate import SELECTION_COLUMNS
from hmrec.recall_search.records import SELECTION_TABLE
from hmrec.recall_search.select import apply_user_choices, selected_document
from hmrec.recall_search.settings import load_search_settings, search_configurations

LOGGER = get_logger("scripts.v2_search_selected")
RECORDS = "v2_s2_m0"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Write configs/v2/recall_selected.yaml.")
    parser.add_argument(
        "--user-choice",
        action="append",
        default=[],
        metavar="CHANNEL=NAME",
        help="the user's choice for a channel the rule left to the user (repeatable)",
    )
    return parser.parse_args()


def parse_choices(values: list[str]) -> dict[str, str]:
    """CHANNEL=NAME pairs into a dict; a malformed or repeated channel is an error."""
    choices: dict[str, str] = {}
    for value in values:
        channel, separator, name = value.partition("=")
        if not separator or not channel or not name:
            raise ValueError(f"--user-choice {value!r}: expected CHANNEL=NAME")
        if channel in choices:
            raise ValueError(f"--user-choice names {channel!r} twice")
        choices[channel] = name
    return choices


def main() -> int:
    """Write the selected configurations once."""
    args = parse_args()
    setup_logging()
    choices = parse_choices(args.user_choice)
    paths = get_paths()
    target = paths.recall_selected_file
    if target.exists():
        LOGGER.error("%s exists; it is written once", target)
        return 1
    table_rows = read_rows(paths.v2_table_file(RECORDS, SELECTION_TABLE), SELECTION_COLUMNS)
    rows = apply_user_choices(table_rows, choices)
    settings = load_search_settings(paths.recall_search_config_file)
    document = selected_document(search_configurations(settings), rows)
    header = (
        "# Written by scripts/v2_search_selected.py from results/v2_s2_m0/ (v2-s2-m0).\n"
        "# A channel chosen by the user: the decision is in docs/decisions.md.\n"
    )
    target.write_text(header + yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    LOGGER.info("wrote %s (%d channels)", target, len(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
