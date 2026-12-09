"""The gate of the one evaluation of T1-T4 (configs/v2/final_eval.yaml, gate; §5.14).

v1's M9 gate (hmrec.t_eval.gate) is its model. The evaluation's door to the labels of a T week,
hmrec.eval.t_final_labels, needs a FinalTestPermit, and only open_t_evaluation creates one,
after it has checked, in this order, before anything of a T week is read:

    1. this process is a job of m1: HMREC_V2_MILESTONE (set by infra/operate.sh v2-submit, read
       through hmrec.v2_runtime.read_v2_milestone) is the config's runs.t.milestone; no job of
       m0 can therefore open a T week's labels
    2. the latest row of the rehearsal table in m0's state says "passed", and its fingerprint
       (the code tree of src/, scripts/ and configs/) is this process's: a rehearsal of other
       code or configs proves nothing about this code
    3. every frozen prediction file of T1-T4 in m0's state has the sha256 of its row in
       frozen_predictions.csv
    4. the evaluation's result table does not exist yet in m1's state: it is written once; a
       job that stopped before writing it may run again, with the same fingerprint
    5. a row is appended FIRST to the access table of m1's state (time, the image's commit and
       digest, the fingerprint, purpose, script); only then is the permit given

This module imports neither polars, torch nor lightgbm.
"""

from collections.abc import Mapping
from pathlib import Path

from hmrec.csv_records import append_row, read_rows
from hmrec.eval.t_final_labels import FinalTestPermit
from hmrec.final_test.eval_settings import EvalSettings
from hmrec.final_test.plan import PASSED, REHEARSAL_COLUMNS
from hmrec.final_test.records import FROZEN, FROZEN_COLUMNS, file_sha256, now_utc
from hmrec.v2_runtime import read_v2_milestone

ACCESS_COLUMNS = (
    "event", "recorded_at", "purpose", "script", "git_commit", "image_digest", "fingerprint",
    "rehearsal_checked_at",
)  # fmt: skip
FIRST, RESUMED = "t_labels_read_for_the_final_test", "t_labels_read_for_the_final_test_resumed"


class FinalTestRefused(RuntimeError):
    """The gate refuses to open the T weeks (the message says which condition failed)."""


def require_milestone(evaluation: EvalSettings, environment: Mapping[str, str] | None) -> str:
    """Condition 1: this process is a job of m1.

    Raises:
        FinalTestRefused: Otherwise.
    """
    milestone = read_v2_milestone(environment)
    if milestone != evaluation.t.milestone:
        raise FinalTestRefused(f"the T weeks are opened only by a job of {evaluation.t.milestone}"
                               f"; this job's milestone is {milestone or 'none'}")  # fmt: skip
    return milestone


def passed_rehearsal(
    m0_results: Path, evaluation: EvalSettings, fingerprint: str
) -> Mapping[str, str]:
    """Condition 2: the latest rehearsal row passed with this fingerprint.

    Raises:
        FinalTestRefused: Otherwise.
    """
    table = m0_results / Path(evaluation.gate.rehearsal_table).name
    rows = read_rows(table, REHEARSAL_COLUMNS) if table.exists() else []
    if not rows:
        raise FinalTestRefused("no rehearsal of the evaluation is recorded in m0's state")
    latest = rows[-1]
    if latest["status"] != PASSED:
        raise FinalTestRefused(f"the latest rehearsal is {latest['status']}, not {PASSED}")
    if latest["fingerprint"] != fingerprint:
        raise FinalTestRefused(
            f"the rehearsal passed with the code and configs "
            f"{latest['fingerprint']}, this process has {fingerprint}"
        )
    return latest


def check_frozen(m0_state: Path, weeks: tuple[str, ...]) -> int:
    """Condition 3: every frozen prediction file of the weeks has its recorded sha256.

    Raises:
        FinalTestRefused: If the manifest is missing a week or a file differs.
    """
    rows = [row for row in read_rows(m0_state / "results" / f"{FROZEN}.csv", FROZEN_COLUMNS)
            if row["week"] in weeks]  # fmt: skip
    if sorted({row["week"] for row in rows}) != sorted(weeks):
        raise FinalTestRefused(f"the frozen predictions do not cover {weeks}")
    for row in rows:
        found = file_sha256(m0_state / row["folder"] / row["file"])
        if found != row["sha256"]:
            raise FinalTestRefused(f"{row['folder']}/{row['file']} has sha256 {found}, its "
                                   f"record {row['sha256']}")  # fmt: skip
    return len(rows)


def open_t_evaluation(
    evaluation: EvalSettings,
    states: tuple[Path, Path],
    identity: tuple[str, str, str],
    environment: Mapping[str, str] | None = None,
) -> FinalTestPermit:
    """Check conditions 1-4, append the access row (5), and give the permit.

    Args:
        evaluation: configs/v2/final_eval.yaml.
        states: (m0's state root, m1's state root).
        identity: (the fingerprint of this process, its commit, its image digest).
        environment: The environment (None: os.environ).

    Raises:
        FinalTestRefused: If a condition fails (nothing of a T week has been read then).
    """
    m0_state, m1_state = states
    fingerprint, commit, digest = identity
    milestone = require_milestone(evaluation, environment)
    rehearsal = passed_rehearsal(m0_state / "results", evaluation, fingerprint)
    check_frozen(m0_state, evaluation.t.weeks)
    results = m1_state / "results"
    if (results / Path(evaluation.gate.result_table).name).exists():
        raise FinalTestRefused("the evaluation's result table exists: the T weeks were evaluated")
    access = results / Path(evaluation.gate.access_table).name
    earlier = read_rows(access, ACCESS_COLUMNS) if access.exists() else []
    if any(row["fingerprint"] != fingerprint for row in earlier):
        raise FinalTestRefused("an evaluation started with other code is continued with it only")
    recorded_at = now_utc()
    append_row(access, ACCESS_COLUMNS, {
        "event": RESUMED if earlier else FIRST, "recorded_at": recorded_at,
        "purpose": evaluation.gate.purpose, "script": "scripts/v2_final_eval.py",
        "git_commit": commit, "image_digest": digest, "fingerprint": fingerprint,
        "rehearsal_checked_at": rehearsal["checked_at"],
    })  # fmt: skip
    return FinalTestPermit(milestone, fingerprint, rehearsal["checked_at"], recorded_at,
                           evaluation.gate.purpose)  # fmt: skip
