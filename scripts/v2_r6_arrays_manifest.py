"""CLI for v2-s2-m1: write the manifest of v1's base training arrays (on the laptop).

    uv run python scripts/v2_r6_arrays_manifest.py

Hashes the six arrays of artifacts/twotower/data/base/ (the arrays v1's base model was
trained on; not in git) and writes configs/v2/r6_v1_arrays_manifest.json: path, size, sha256
and md5 of each (the format of configs/data_manifest.json). The cloud job that builds the
arrays of v1's settings again compares its files with this manifest (hmrec.r6_search.arrays).
The arrays' metadata.json is not listed: it records the commit and time of v1's build.
Reads no label and no transaction; writes the manifest once.
"""

import sys
from dataclasses import fields

from hmrec.data_manifest import file_entry, write_data_manifest
from hmrec.logging_utils import get_logger, setup_logging
from hmrec.paths import get_paths
from hmrec.recall.twotower.data import TrainingArrays

LOGGER = get_logger("scripts.v2_r6_arrays_manifest")
BASE_WINDOW_NAME = "base"


def main() -> int:
    """Write the manifest once."""
    setup_logging()
    paths = get_paths()
    target = paths.r6_v1_arrays_manifest_file
    if target.exists():
        LOGGER.error("%s exists; it is written once", target)
        return 1
    folder = paths.twotower_data_dir(BASE_WINDOW_NAME)
    relative = folder.relative_to(paths.project_root).as_posix()
    entries = [
        file_entry(paths.project_root, f"{relative}/{field.name}.npy")
        for field in fields(TrainingArrays)
    ]
    write_data_manifest(target, sorted(entries, key=lambda entry: entry.path))
    LOGGER.info("wrote %s (%d arrays)", target, len(entries))
    return 0


if __name__ == "__main__":
    sys.exit(main())
