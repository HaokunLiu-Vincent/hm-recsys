"""Where a tick's files are (docs/mlops_v2.md §6.1, as built in v2-s6-m1).

A pipeline state is one v2 state root (configs/v2/tick.yaml, states): the pipeline's own records.
The functions of stages 2-5 run on a state root of their own, which lies directly in the state
folder of the v2 bucket (they resolve every other state as `state_root.parent.parent / key`,
hmrec.paths.RecallDiagnosisPaths.other_state_root). So the outputs of one attempt of a tick are
written into a WORK STATE next to the pipeline state, and the bootstrap into a BOOTSTRAP STATE:

    states/<pipeline>/                               the pipeline's state
        pointer/current.json                         replaced only by o8-publish (and m2's
                                                     rollback and withdrawal)
        releases/<release id>/manifest.json          written once
        weeks/<anchor>/a<n>/attempt.json             the attempt: written once by guard
        weeks/<anchor>/a<n>/<unit>/task.json         a task's record, written LAST: the task is
                                                     finished iff it exists
        weeks/<anchor>/a<n>/.started/<unit>.<k>.json a try began (written before its work;
                                                     v2-s6-m3)
        weeks/<anchor>/a<n>/.failed/<unit>.<k>.json  the record of a failed or killed try, kept
        results/                                     the tables (ticks, tasks, monitoring,
                                                     pointer moves, checks)
    states/<pipeline>-<yyyymmdd>-a<n>/               the work state of attempt n at that anchor:
                                                     stage 5's layout (the tick's transactions,
                                                     query list, R5's fit, candidates, tables,
                                                     panels, wide tables, models, scores, Top-12s,
                                                     the chains' checkpoints, the closed week's
                                                     samples) and stage 5's own tables
    states/<pipeline>-boot/                          the bootstrap: copies of frozen files in
                                                     their stage-5 layout, each checked by sha256

A unit is a task, or a shard's task ("o5-shard-S01"). A release id is "<anchor>-a<n>". Every name
is a plain lower-case name that fits a v2 state name (a-z, 0-9 and "-", at most 41 characters).

This module imports only the standard library.
"""

import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

POINTER_DIR, POINTER_FILE = "pointer", "current.json"
RELEASES_DIR, MANIFEST_FILE = "releases", "manifest.json"
WEEKS_DIR, ATTEMPT_FILE, TASK_FILE = "weeks", "attempt.json", "task.json"
STARTED_DIR, FAILED_DIR = ".started", ".failed"
# The phase of a full-customer shard in its view of the fold manifest (configs/v2/tick.yaml,
# modes.full-customer.shard_phase; hmrec.tick_v2.settings checks that the two are the same).
SHARD_PHASE = "S"
RESULTS_DIR = "results"
BOOTSTRAP_SUFFIX = "boot"
# The folders of stage 5's models and scores below final_test/ (hmrec.final_test.lgb and .dcn,
# which load lightgbm and torch: the plain modules of the tick name them here; a test on each side
# checks they are stage 5's).
LGB_MODEL_DIR, LGB_SCORES_DIR = "lgb_model", "lgb_scores"
DCN_MODEL_DIR, DCN_SCORES_DIR = "dcn_model", "dcn_scores"
# A v2 state name (infra/operate.sh require_v2_state): a-z, 0-9 and "-", at most 41 characters.
STATE_NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,40}$")
UNIT = re.compile(r"^[a-z0-9][a-z0-9-]{0,40}$")


def plain_state_name(name: str) -> str:
    """A v2 state name, unchanged.

    Raises:
        ValueError: If it is not one (see STATE_NAME).
    """
    if not STATE_NAME.match(name):
        raise ValueError(f"{name!r} is not a v2 state name (a-z, 0-9, -; at most 41 characters)")
    return name


def anchor_text(anchor: date) -> str:
    """The anchor as a folder name: 2020-09-16."""
    return anchor.isoformat()


def release_id(anchor: date, attempt: int) -> str:
    """The release of attempt n at an anchor: "2020-09-16-a1"."""
    if attempt < 1:
        raise ValueError(f"an attempt is numbered from 1, got {attempt}")
    return f"{anchor_text(anchor)}-a{attempt}"


RELEASE_ID = re.compile(r"^(\d{4}-\d{2}-\d{2})-a([1-9][0-9]*)$")


def release_attempt(release: str) -> tuple[date, int]:
    """The anchor and the attempt of a release id: "2020-09-16-a3" -> (2020-09-16, 3).

    Raises:
        ValueError: If the id is not "<yyyy-mm-dd>-a<n>".
    """
    match = RELEASE_ID.match(release)
    if match is None:
        raise ValueError(f"a release id is <yyyy-mm-dd>-a<n>, not {release!r}")
    return date.fromisoformat(match.group(1)), int(match.group(2))


@dataclass(frozen=True)
class StateNames:
    """The names of a pipeline state and of the states next to it.

    Attributes:
        folder: The state folder of the v2 bucket ("states").
        pipeline: The pipeline state's name ("s6m1-rehearsal").
    """

    folder: str
    pipeline: str

    def pipeline_key(self) -> str:
        """The pipeline state's key, e.g. states/s6m1-rehearsal."""
        return f"{self.folder}/{plain_state_name(self.pipeline)}"

    def bootstrap_key(self) -> str:
        """The bootstrap state's key, e.g. states/s6m1-rehearsal-boot."""
        return f"{self.folder}/{plain_state_name(f'{self.pipeline}-{BOOTSTRAP_SUFFIX}')}"

    def check_key(self) -> str:
        """The state of the exact check of docs/mlops_v2.md §7, e.g. states/s6m2-pipeline-check."""
        return f"{self.folder}/{plain_state_name(f'{self.pipeline}-check')}"

    def work_key(self, anchor: date, attempt: int) -> str:
        """The work state of an attempt, e.g. states/s6m1-rehearsal-20200916-a1."""
        if attempt < 1:
            raise ValueError(f"an attempt is numbered from 1, got {attempt}")
        name = f"{self.pipeline}-{anchor.strftime('%Y%m%d')}-a{attempt}"
        return f"{self.folder}/{plain_state_name(name)}"


@dataclass(frozen=True)
class PipelineState:
    """The files of one pipeline state (see the module docstring).

    Attributes:
        root: The pipeline state's root (a folder of the mounted bucket, or a test folder).
    """

    root: Path

    @property
    def results(self) -> Path:
        """{state}/results/."""
        return self.root / RESULTS_DIR

    @property
    def pointer_file(self) -> Path:
        """{state}/pointer/current.json."""
        return self.root / POINTER_DIR / POINTER_FILE

    def release_dir(self, release: str) -> Path:
        """{state}/releases/<release id>/."""
        return self.root / RELEASES_DIR / release

    def manifest_file(self, release: str) -> Path:
        """{state}/releases/<release id>/manifest.json."""
        return self.release_dir(release) / MANIFEST_FILE

    def week_dir(self, anchor: date) -> Path:
        """{state}/weeks/<anchor>/."""
        return self.root / WEEKS_DIR / anchor_text(anchor)

    def attempt_dir(self, anchor: date, attempt: int) -> Path:
        """{state}/weeks/<anchor>/a<n>/."""
        if attempt < 1:
            raise ValueError(f"an attempt is numbered from 1, got {attempt}")
        return self.week_dir(anchor) / f"a{attempt}"

    def attempt_file(self, anchor: date, attempt: int) -> Path:
        """{state}/weeks/<anchor>/a<n>/attempt.json."""
        return self.attempt_dir(anchor, attempt) / ATTEMPT_FILE

    def task_file(self, anchor: date, attempt: int, unit: str) -> Path:
        """{state}/weeks/<anchor>/a<n>/<unit>/task.json."""
        if not UNIT.match(unit):
            raise ValueError(f"{unit!r} is not a unit's name")
        return self.attempt_dir(anchor, attempt) / unit / TASK_FILE

    def started_file(self, anchor: date, attempt: int, unit: str, try_key: str) -> Path:
        """{state}/weeks/<anchor>/a<n>/.started/<unit>.<try key>.json."""
        return self.attempt_dir(anchor, attempt) / STARTED_DIR / f"{unit}.{try_key}.json"

    def started_files(self, anchor: date, attempt: int) -> list[Path]:
        """Every start record of the attempt, by name ([] for an attempt of before v2-s6-m3)."""
        return sorted((self.attempt_dir(anchor, attempt) / STARTED_DIR).glob("*.json"))

    def failed_file(self, anchor: date, attempt: int, unit: str, try_key: str) -> Path:
        """{state}/weeks/<anchor>/a<n>/.failed/<unit>.<try key>.json."""
        return self.attempt_dir(anchor, attempt) / FAILED_DIR / f"{unit}.{try_key}.json"

    def attempts(self, anchor: date) -> list[int]:
        """The attempts that exist at an anchor (their attempt.json is there), in order."""
        week = self.week_dir(anchor)
        if not week.exists():
            return []
        numbers = []
        for folder in week.iterdir():
            numbered = folder.name.startswith("a") and folder.name[1:].isdigit()
            if numbered and (folder / ATTEMPT_FILE).exists():
                numbers.append(int(folder.name[1:]))
        return sorted(numbers)

    def releases(self) -> list[str]:
        """The release ids whose manifest exists, sorted."""
        folder = self.root / RELEASES_DIR
        if not folder.exists():
            return []
        names = [path.name for path in folder.iterdir() if (path / MANIFEST_FILE).exists()]
        # By (anchor, attempt), not as text: "…-a10" comes after "…-a9".
        return sorted(names, key=release_attempt)


def state_root_of(any_state_root: Path, key: str) -> Path:
    """The root of the state `key` ("states/<name>") next to a state root of the same bucket.

    This is how hmrec.paths resolves another state (other_state_root): the bucket's mount is two
    folders above a state root.

    Raises:
        ValueError: If the key is not "<folder>/<name>" with a plain v2 state name.
    """
    parts = Path(key).parts
    if len(parts) != 2:
        raise ValueError(f"a state is <folder>/<name>, got {key!r}")
    plain_state_name(parts[1])
    return any_state_root.parent.parent / key
