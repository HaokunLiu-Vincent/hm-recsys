"""CLI for v2-s2-m1: add v2's R6 to configs/v2/recall_selected.yaml (on the laptop).

    uv run python scripts/v2_r6_selected.py

Only if part D's rule chose v2's R6: reads the copies of the three selection tables in
results/v2_s2_m1/ (r6_base_selection.csv, r6_update_selection.csv, r6_chain_selection.csv)
and adds `model` to R6's entry: the base, the update and where the files are
(hmrec.r6_search.stages.r6_model_entry). If v1's R6 stays, nothing is written. The entry is
added once. Reads no label. Not a lock (v2-s2-m3 writes the lock).
"""

import sys

import yaml

from hmrec.csv_records import read_rows
from hmrec.logging_utils import get_logger, setup_logging
from hmrec.paths import get_paths
from hmrec.r6_search.stages import (
    BASE_SELECTION_TABLE,
    CHAIN_SELECTION_TABLE,
    SELECTION_COLUMNS,
    UPDATE_SELECTION_TABLE,
    r6_model_entry,
)

LOGGER = get_logger("scripts.v2_r6_selected")
RECORDS = "v2_s2_m1"
R6 = "r6_twotower"


def main() -> int:
    """Add R6's model once, if v2's R6 replaces v1's."""
    setup_logging()
    paths = get_paths()
    tables = [
        read_rows(paths.v2_table_file(RECORDS, table), SELECTION_COLUMNS)
        for table in (BASE_SELECTION_TABLE, UPDATE_SELECTION_TABLE, CHAIN_SELECTION_TABLE)
    ]
    if not all(tables):
        LOGGER.error("the three selection tables of %s are not in results/ yet", RECORDS)
        return 1
    entry = r6_model_entry(*tables)
    if entry is None:
        LOGGER.info("v1's R6 stays (r6_chain_selection.csv): nothing is written")
        return 0
    target = paths.recall_selected_file
    text = target.read_text(encoding="utf-8")
    header = "".join(line + "\n" for line in text.splitlines() if line.startswith("#"))
    document = yaml.safe_load(text)
    if "model" in document["channels"][R6]:
        LOGGER.error("%s already names R6's model; it is added once", target)
        return 1
    document["channels"][R6]["model"] = entry
    note = "# R6's model: added by scripts/v2_r6_selected.py from results/v2_s2_m1/ (v2-s2-m1).\n"
    target.write_text(header + note + yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    LOGGER.info("added R6's model to %s: %s", target, entry)
    return 0


if __name__ == "__main__":
    sys.exit(main())
