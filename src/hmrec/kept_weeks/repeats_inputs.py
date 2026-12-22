"""What a variant of R12's repeats takes from the frozen states (v2-s6-m3, part C3).

R4's source and the lookups of V4 do not depend on R12: they are copied from V4's record into the
variant's state, where the table's step reads them, each file checked by its recorded sha256 before
the copy and after it (hmrec.tick_v2.bootstrap). The control also gets the kept checkpoint. The
candidates, R5's factors and R6's vectors are read where part C wrote them.

This module imports neither torch nor lightgbm.
"""

from pathlib import PurePosixPath

from hmrec.kept_weeks.repeats_context import RepeatRun
from hmrec.kept_weeks.repeats_settings import NO_UPDATE
from hmrec.logging_utils import get_logger
from hmrec.tick_v2.bootstrap import copy_entries
from hmrec.tick_v2.settings import FrozenEntry

LOGGER = get_logger("kept_weeks.repeats_inputs")


def copied_entries(run: RepeatRun, variant: str) -> list[FrozenEntry]:
    """The committed folders a variant's state starts from."""
    settings = run.settings
    entries = [FrozenEntry(settings.record.state, path, False) for path in settings.record.copied]
    if settings.variants[variant].update == NO_UPDATE:
        state, _, file = settings.kept_checkpoint.partition("/")
        frozen_state = run.views[variant].settings.read_states[state]
        entries.append(FrozenEntry(frozen_state, str(PurePosixPath(file).parent), False))
    return entries


def run_inputs(run: RepeatRun, variant: str) -> None:
    """Copy the variant's inputs; a file already in place with its recorded sha256 is kept."""
    target = run.views[variant].paths.state_root
    copied = copy_entries(copied_entries(run, variant), target.parent.parent, target)
    size = sum(entry.size for entry in copied)
    LOGGER.info("%s: %d files (%.1f MB) copied and checked", variant, len(copied), size / 1e6)
