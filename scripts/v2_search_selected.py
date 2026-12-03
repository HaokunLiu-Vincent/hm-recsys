"""CLI for v2-s2-m0: write configs/v2/recall_selected.yaml from the search's selection table.

    uv run python scripts/v2_search_selected.py

Reads results/v2_s2_m0/search_selection.csv (a copy of the evaluation job's table) and the
grids of configs/v2/recall_search.yaml; writes the selected configuration of every searched
channel, with all its fields (hmrec.recall_search.select.selected_document). Runs on the
laptop; reads no label. The file is written once; it is not a lock (v2-s2-m2 writes the lock).
"""

import sys

import yaml

from hmrec.csv_records import read_rows
from hmrec.logging_utils import get_logger, setup_logging
from hmrec.paths import get_paths
from hmrec.recall_search.evaluate import SELECTION_COLUMNS
from hmrec.recall_search.records import SELECTION_TABLE
from hmrec.recall_search.select import selected_document
from hmrec.recall_search.settings import load_search_settings, search_configurations

LOGGER = get_logger("scripts.v2_search_selected")
RECORDS = "v2_s2_m0"


def main() -> int:
    """Write the selected configurations once."""
    setup_logging()
    paths = get_paths()
    target = paths.recall_selected_file
    if target.exists():
        LOGGER.error("%s exists; it is written once", target)
        return 1
    rows = read_rows(paths.v2_table_file(RECORDS, SELECTION_TABLE), SELECTION_COLUMNS)
    settings = load_search_settings(paths.recall_search_config_file)
    document = selected_document(search_configurations(settings), rows)
    header = "# Written by scripts/v2_search_selected.py from results/v2_s2_m0/ (v2-s2-m0).\n"
    target.write_text(header + yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    LOGGER.info("wrote %s (%d channels)", target, len(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
