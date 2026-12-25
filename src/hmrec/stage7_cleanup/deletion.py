"""The checks and the record of a deleting run (v2-s7-m0; infra/operate.sh v2-delete-listed).

The command deletes whole keys of a committed list and nothing else. This module decides which keys
those are, before the first request, and writes down what came of each:

    plan      the list's sha256 is the one of the user's word (hmrec.stage7_cleanup.settings); no
              key of it is on the keep list, outside states/ and scratch/, or holds a wildcard; then
              the keys of ONE key, of ONE folder, or all of them, taken from the list by comparing
              names. The cloud is never asked for a folder, a prefix or a pattern.
    requests  one address per key, in files of a few thousand, without the bucket's name: the
              command puts it in.
    record    the time, and the keys asked for, deleted, already gone and failed: a row per run, and
              a row for every key that this run did not delete itself.

Nothing here calls the cloud or removes a file. This module imports neither polars, torch nor
lightgbm.
"""

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from urllib.parse import quote

from hmrec.csv_records import append_row
from hmrec.stage7_cleanup.lists import DELETABLE_KEY, Listed, folder_of, total_bytes, write_table

RUNS_FILE = "deletions.csv"
RUN_COLUMNS = (
    "run",
    "list",
    "list_sha256",
    "what",
    "started_at_utc",
    "ended_at_utc",
    "asked",
    "deleted",
    "already_gone",
    "failed",
    "not_answered",
)
KEY_COLUMNS = ("key", "answer")
DRY_RUN_COLUMNS = ("folder", "objects", "bytes")
PLAN_FILE = "plan.json"
# Stands for the address of the bucket's objects in the request files; the command replaces it.
OBJECTS = "@OBJECTS@"
KEYS_PER_REQUEST_FILE = 5000
DELETED, GONE, FAILED, NO_ANSWER = "deleted", "already gone", "failed", "not answered"
EVERYTHING = "the whole list"


def check_deletable(goes: Sequence[Listed], stays: Sequence[Listed]) -> None:
    """No key of the list is kept, repeated, outside states/ and scratch/, or a pattern.

    Raises:
        ValueError: If one is.
    """
    keys = [one.key for one in goes]
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("the list is empty, or names a key twice")
    kept = sorted(set(keys) & {one.key for one in stays})
    if kept:
        raise ValueError(f"{len(kept)} keys are on the keep list, the first: {kept[0]}")
    wrong = [key for key in keys if DELETABLE_KEY.fullmatch(key) is None or ".." in key]
    if wrong:
        raise ValueError(f"{len(wrong)} keys may not be deleted, the first: {wrong[0]!r}")


def select(goes: Sequence[Listed], key: str = "", folder: str = "") -> tuple[str, list[Listed]]:
    """(what is asked for, in words; its objects): one key, one folder of the list, or all of it.

    Raises:
        ValueError: If both are given, or the list holds no such key or folder.
    """
    if key and folder:
        raise ValueError("give a key or a folder, not both")
    if not key and not folder:
        return EVERYTHING, list(goes)
    found = [one for one in goes if (one.key == key if key else folder_of(one.key) == folder)]
    if not found:
        raise ValueError(f"the list holds no object of {key or folder!r}")
    return key or f"the folder {folder}", found


def dry_run_rows(chosen: Sequence[Listed]) -> list[dict[str, str]]:
    """What a run would delete: the objects and the bytes per folder, and in all."""
    folders: dict[str, list[Listed]] = {}
    for one in chosen:
        folders.setdefault(folder_of(one.key), []).append(one)
    rows = [("in all", chosen), *sorted(folders.items())]
    return [
        {"folder": name, "objects": str(len(objects)), "bytes": str(total_bytes(objects))}
        for name, objects in (*rows[1:], rows[0])
    ]


def request_lines(keys: Sequence[str]) -> str:
    """Config lines of curl for some keys: an address each, whose answer's text is thrown away.

    Every character of a key but letters, digits and _ . - ~ is encoded, a slash too: so the address
    names one object, also where the key ends with a slash (the marker of a folder).
    """
    return "".join(
        f'url = "{OBJECTS}{quote(key, safe="")}"\noutput = "/dev/null"\n' for key in keys
    )


def write_plan(folder: Path, about: Mapping[str, str], keys: Sequence[str]) -> int:
    """The plan of a run (what it is, and its keys in the order of the requests); the files.

    Args:
        folder: A new folder outside the repository.
        about: run, list, list_sha256, what, started_at_utc.
        keys: The keys to delete.
    """
    parts = [
        keys[start : start + KEYS_PER_REQUEST_FILE]
        for start in range(0, len(keys), KEYS_PER_REQUEST_FILE)
    ]
    for number, part in enumerate(parts):
        (folder / f"requests-{number:03d}").write_text(request_lines(part), encoding="utf-8")
    plan = {**about, "parts": [list(part) for part in parts]}
    (folder / PLAN_FILE).write_text(json.dumps(plan), encoding="utf-8")
    return len(parts)


def answer_of(status: str) -> str:
    """What an HTTP status of a deletion says; 000 is curl's word for no answer."""
    if status in ("200", "204"):
        return DELETED
    if status == "404":
        return GONE
    return NO_ANSWER if status == "000" else FAILED


def read_answers(folder: Path, parts: Sequence[Sequence[str]]) -> dict[str, str]:
    """Key -> what came of it ("failed 403" with the status of a failure).

    The command writes a line per answer into answers-<number> of the request file: the position of
    the address in the file and the HTTP status. A key without a line was not answered: the run was
    stopped, and the key may be gone or not. The next run finds out.

    Raises:
        ValueError: If a line names no key of its file.
    """
    answers = {key: NO_ANSWER for part in parts for key in part}
    for number, part in enumerate(parts):
        path = folder / f"answers-{number:03d}"
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if len(fields) != 2 or not fields[0].isdigit() or int(fields[0]) >= len(part):
                raise ValueError(f"answers-{number:03d} holds the line {line!r}")
            word = answer_of(fields[1])
            answers[part[int(fields[0])]] = f"{word} {fields[1]}" if word == FAILED else word
    return answers


def record_run(plan_folder: Path, records: Path, ended_at: str) -> dict[str, str]:
    """Write a run's record: its row, and the keys it did not delete itself; the row.

    Args:
        plan_folder: The folder of write_plan, with the answers.
        records: results/v2_s7_m0/.
        ended_at: When the run ended, in UTC.
    """
    plan = json.loads((plan_folder / PLAN_FILE).read_text(encoding="utf-8"))
    answers = read_answers(plan_folder, plan["parts"])
    counts = Counter(FAILED if word.startswith(FAILED) else word for word in answers.values())
    about = {name: plan[name] for name in ("run", "list", "list_sha256", "what", "started_at_utc")}
    row = {
        **about,
        "ended_at_utc": ended_at,
        "asked": str(len(answers)),
        "deleted": str(counts[DELETED]),
        "already_gone": str(counts[GONE]),
        "failed": str(counts[FAILED]),
        "not_answered": str(counts[NO_ANSWER]),
    }
    others = [{"key": key, "answer": word} for key, word in answers.items() if word != DELETED]
    if others:
        write_table(records / f"deletion_{plan['run']}.csv", KEY_COLUMNS, others)
    append_row(records / RUNS_FILE, RUN_COLUMNS, row)
    return row
