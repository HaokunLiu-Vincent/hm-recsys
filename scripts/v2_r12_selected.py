"""CLI for v2-s2-m2: add R12 to configs/v2/recall_selected.yaml (on the laptop).

    uv run python scripts/v2_r12_selected.py

Reads the copies of the two selection tables in results/v2_s2_m2/ (r12_base_selection.csv,
r12_update_selection.csv) and adds R12's entry: the base, the update, their settings and
where the kept files are (hmrec.r12_search.stages.r12_entry). The entry is added once. Reads
no label. Not a lock, and not the inclusion of R12 in the union: both are v2-s2-m3's.
"""

import sys

import yaml

from hmrec.csv_records import read_rows
from hmrec.logging_utils import get_logger, setup_logging
from hmrec.paths import get_paths
from hmrec.r6_search.stages import SELECTION_COLUMNS
from hmrec.r12_search.select import R12
from hmrec.r12_search.settings import load_r12_search_settings
from hmrec.r12_search.stages import (
    BASE_SELECTION_TABLE,
    UPDATE_SELECTION_TABLE,
    r12_entry,
)

LOGGER = get_logger("scripts.v2_r12_selected")
RECORDS = "v2_s2_m2"


def main() -> int:
    """Add R12 once."""
    setup_logging()
    paths = get_paths()
    base_rows, update_rows = (
        read_rows(paths.v2_table_file(RECORDS, table), SELECTION_COLUMNS)
        for table in (BASE_SELECTION_TABLE, UPDATE_SELECTION_TABLE)
    )
    if not base_rows or not update_rows:
        LOGGER.error("the two selection tables of %s are not in results/ yet", RECORDS)
        return 1
    settings = load_r12_search_settings(paths.r12_search_config_file)
    target = paths.recall_selected_file
    text = target.read_text(encoding="utf-8")
    header = "".join(line + "\n" for line in text.splitlines() if line.startswith("#"))
    document = yaml.safe_load(text)
    if R12 in document["channels"]:
        LOGGER.error("%s already names R12; it is added once", target)
        return 1
    document["channels"][R12] = r12_entry(settings, base_rows, update_rows)
    note = "# R12: added by scripts/v2_r12_selected.py from results/v2_s2_m2/ (v2-s2-m2).\n"
    target.write_text(header + note + yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    LOGGER.info("added R12 to %s", target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
