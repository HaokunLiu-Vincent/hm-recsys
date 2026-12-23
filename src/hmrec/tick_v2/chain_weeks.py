"""The week a chain's checkpoint names itself, and the tick's refusal of another (v2-s6-m5).

docs/mlops_v2.md §8.5. A weekly update writes into the file it saves the week it was trained
on (R12: "trained_week"; R6: "fold"). The record beside the file says the same, but a record can be
written for any file: in m4's drill 9b an older checkpoint stood under the update's name, every
record named it, and the release was published. So the FILE is asked, wherever a task of the tick
opens one:

    c4-chain-*    the parent before the update; the new file after it; the bootstrap's file before
                  the first tick copies it, and the copy; and the file of a task that is skipped
                  because it was finished before
    o5-shard      both chains' files before the shard's first step, and each one again in the step
                  that opens it (the step runs in a process of its own)
    o8-publish    both files, for the release check `chains`

Which week is expected: the last week of the tick's training window. After an update that is the
closed week; on a state's first tick it is the bootstrap's last week. An update's parent must name
the week before. Both come from the same view of the fold manifest that names the update's week, so
the file and the tick use one word for a week in every mode and state; a shard is never one of them.

A file that names another week, or none (a base model: no weekly update wrote it), is refused with
CheckpointWeekError. The task fails like any other, and nothing is computed from the file.

What this check cannot see: an update trained on the wrong rows under the right name, and a file
whose own metadata were changed. This module imports neither torch nor lightgbm.
"""

from pathlib import Path

from hmrec.checkpoint_metadata import read_checkpoint_metadata
from hmrec.data.folds import FoldManifest
from hmrec.tick_v2.settings import TickSettings
from hmrec.tick_v2.view import TickView, chain_week, tick_manifest, window_of

# The field of a checkpoint's metadata that holds the week of its last update.
WEEK_FIELD = {"r6": "fold", "r12": "trained_week"}


class CheckpointWeekError(ValueError):
    """A chain's checkpoint names another week than the tick expects of it, or none."""


def checkpoint_name(chain: str, file: Path) -> str:
    """The checkpoint in a message: by its place in the state, never by the mount's path."""
    return f"{chain}'s checkpoint {'/'.join(file.parts[-4:])}"


def named_week(chain: str, file: Path) -> str:
    """The week of the update that wrote the file, as the file says; "" if it names none.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If it is no checkpoint (hmrec.checkpoint_metadata).
    """
    if not file.is_file():
        raise FileNotFoundError(f"{checkpoint_name(chain, file)} does not exist")
    return str(read_checkpoint_metadata(file).get(WEEK_FIELD[chain], ""))


def says_week(chain: str, named: str, expected: str) -> str:
    """What the release check `chains` says of one file, also when it passes."""
    return f"{chain}'s file names {named or 'no week'}, expected {expected}"


def week_problem(chain: str, file: Path, expected: str) -> str:
    """What is wrong with the week a checkpoint names; "" if it is the expected one."""
    named = named_week(chain, file)
    if named == expected:
        return ""
    says = f"names the week {named}" if named else "names no week (no weekly update wrote it)"
    return f"{checkpoint_name(chain, file)} {says}, and the tick expects {expected}"


def require_checkpoint(chain: str, file: Path, expected: str) -> None:
    """The checkpoint names the expected week itself.

    Raises:
        CheckpointWeekError: Otherwise.
    """
    problem = week_problem(chain, file, expected)
    if problem:
        raise CheckpointWeekError(f"{problem}: nothing is computed from it")


def checkpoint_file(work_root: Path, chain: str, week: str) -> Path:
    """chains/<chain>/<week>/<week>.pt of a work state."""
    return work_root / "chains" / chain / week / f"{week}.pt"


def require_own(view: TickView, chain: str) -> None:
    """The work state's checkpoint that predicts the tick's week names the week it should.

    Raises:
        CheckpointWeekError: Otherwise.
    """
    week = chain_week(view, chain)
    require_checkpoint(chain, checkpoint_file(view.paths.state_root, chain, week), week)


def require_parent(view: TickView, chain: str) -> None:
    """The checkpoint an update starts from names the week before the closed one.

    Raises:
        CheckpointWeekError: Otherwise.
    """
    state, relative = view.settings.chains[chain].start.split("/", 1)
    before = view.settings.windows[view.tick.week][-2]
    require_checkpoint(chain, view.state(state).state_root / relative, before)


def require_finished(
    settings: TickSettings, manifest: FoldManifest, tick: tuple[Path, str], chain: str
) -> None:
    """The checkpoint of a chain's task that was finished before, checked before it is skipped.

    Args:
        settings: configs/v2/tick.yaml.
        manifest: configs/fold_manifest.yaml.
        tick: (the root of the attempt's work state, the week the tick predicts).
        chain: The chain.

    Raises:
        CheckpointWeekError: If the file names another week than the tick expects.
    """
    work_root, week = tick
    expected = window_of(tick_manifest(settings, manifest, week), week)[-1]
    require_checkpoint(chain, checkpoint_file(work_root, chain, expected), expected)
