"""CLI for the map of the code, docs/code_map.md, on the laptop (hmrec.code_map; v2-s7-m3).

    ... write    writes the map from configs/code_map.yaml and from the files themselves
    ... check    writes nothing; ends with 1 if the committed map is not what `write` would make

`make code-map` runs `write`. The map is never edited by hand. The code is read as text and never
imported, so the command needs neither PyTorch nor LightGBM.
"""

import argparse
import logging
import sys

from hmrec.code_map.page import map_text
from hmrec.code_map.settings import load_map_settings
from hmrec.logging_utils import setup_logging
from hmrec.paths import PROJECT_ROOT

logger = logging.getLogger("code_map")


def main() -> int:
    """Write the map, or compare it with the committed one."""
    as_written = argparse.RawDescriptionHelpFormatter
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=as_written)
    parser.add_argument("command", choices=("write", "check"))
    command = parser.parse_args().command
    setup_logging()
    settings = load_map_settings(PROJECT_ROOT)
    file, text = PROJECT_ROOT / settings.file, map_text(PROJECT_ROOT, settings)
    if command == "write":
        file.write_text(text, encoding="utf-8")
        logger.info("%s: %d lines", settings.file, text.count("\n"))
        return 0
    if file.is_file() and file.read_text(encoding="utf-8") == text:
        logger.info("%s is what the files say", settings.file)
        return 0
    logger.error("%s is out of date: run make code-map", settings.file)
    return 1


if __name__ == "__main__":
    sys.exit(main())
