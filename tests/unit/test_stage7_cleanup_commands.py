"""The commands of v2-s7-m0 that delete, fetch and restore objects, run against a made-up bucket.

Each test runs the shell functions of infra/operate.sh with the real curl against a small web
server on this machine, which answers like Cloud Storage and writes down every request; gcloud and
git are stand-ins, and the Python script works on a made-up project folder. No cloud API is called.
What must hold (the task of 2026-12-25, point 8): only whole keys of the committed delete list are
asked for; nothing is sent without the user's word for exactly this list; a dry run sends nothing;
a key that is gone is counted, not an error; every run leaves its record, also one that is stopped.

infra/ is not in a container image (.dockerignore), so each test has a branch for that case.
"""

import csv
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from subprocess import CompletedProcess
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

import pytest
from test_drills_commands import _command
from test_infra_rules import INFRA, REPO, _function, _in_image

from hmrec.stage7_cleanup.lists import (
    DELETE_COLUMNS,
    DELETE_FILE,
    KEEP_COLUMNS,
    KEEP_FILE,
    write_table,
)
from hmrec.stage7_cleanup.settings import WORD_CONFIG, file_sha256

V2_BUCKET, V1_BUCKET, TOKEN = "made-up-v2-bucket", "made-up-bucket", "token-1"
FUNCTIONS = ("v2_object_requests", "v2_require_own_bucket", "v2_require_committed",
             "v2_delete_listed", "v2_end_deletion", "v2_read_object", "v2_restore_listed",
             "v2_rest", "v2_mask", "v2_outside_folder")  # fmt: skip
OBJECTS = f"/storage/v1/b/{V2_BUCKET}/o/"
# The delete list of the made-up project: two folders and a marker. The keep list: one file.
GONE = ("scratch/", "scratch/a/one.json", "scratch/a/two.json", "states/b/c/three=3.csv")
KEPT = "states/b/kept.json"
# Runs the real script on the made-up project: its paths are the only thing that is replaced.
DRIVER = """
import runpy, sys
from pathlib import Path
import hmrec.paths, hmrec.stage7_cleanup.deletion as deletion
real, root = hmrec.paths.get_paths, Path(sys.argv[1])
hmrec.paths.get_paths = lambda: real(root / "configs" / "base.yaml")
deletion.KEYS_PER_REQUEST_FILE = 2
sys.argv = sys.argv[2:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""
STAND_INS = f"""
PROJECT_ID=made-up-project EXPERIMENT_BUCKET={V2_BUCKET} V2_PROJECT_NUMBER=123456789012
BUCKET=${{MADE_UP_V1_BUCKET:-{V1_BUCKET}}} V2_OBJECT_REQUESTS=3 V2_OBJECT_LIMIT_SECONDS=20
V2_LOCATION_URL=http://127.0.0.1:9
g() {{ echo "g $*" >> "$WORK/calls"; echo {TOKEN}; }}
git() {{ echo "git $*" >> "$WORK/calls"; [ ! -e "$WORK/uncommitted" ]; }}
date() {{ echo "run-$RANDOM$RANDOM"; }}
curl() {{ echo "curl $*" >> "$WORK/calls"; command curl "$@"; }}
uv() {{ shift 3; "$PYTHON" "$WORK/driver.py" "$WORK/project" "{REPO}/$1" "${{@:2}}"; }}
"""


@dataclass
class Bucket:
    """The made-up bucket: what it answers to a key, and every request it got."""

    url: str = ""
    # key -> the HTTP status of a deletion; a list is used up answer by answer.
    statuses: dict[str, list[int]] = field(default_factory=dict)
    contents: dict[str, bytes] = field(default_factory=dict)
    listing: dict[str, Any] = field(default_factory=dict)
    seconds: float = 0.0
    requests: list[tuple[str, str]] = field(default_factory=list)
    tokens: set[str] = field(default_factory=set)

    def asked(self, method: str) -> list[str]:
        """The keys that were asked for by a method, in the order of their names."""
        return sorted(key for name, key in self.requests if name == method)


@pytest.fixture
def bucket() -> Iterator[Bucket]:
    """A bucket on this machine for one test."""
    made = Bucket()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def answer(self, status: int, content: bytes = b"") -> None:
            self.send_response(status)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def seen(self) -> str:
            path = urlsplit(self.path).path
            key = unquote(path.removeprefix(OBJECTS)) if path.startswith(OBJECTS) else path
            made.requests.append((self.command, key))
            made.tokens.add(self.headers.get("Authorization", ""))
            time.sleep(made.seconds)
            return key

        def do_DELETE(self) -> None:
            left = made.statuses.get(self.seen(), [204])
            self.answer(left.pop(0) if len(left) > 1 else left[0])

        def do_GET(self) -> None:
            key, query = self.seen(), parse_qs(urlsplit(self.path).query)
            if key in made.contents and query.get("alt") == ["media"]:
                self.answer(200, made.contents[key])
            elif "prefix" in query:
                which = "deleted" if query.get("softDeleted") == ["true"] else "live"
                self.answer(200, json.dumps(made.listing[which]).encode())
            else:
                self.answer(404)

        def do_POST(self) -> None:
            self.seen()
            made.requests.append(("query", urlsplit(self.path).query))
            self.answer(200, json.dumps({"name": "restored"}).encode())

        def log_message(self, format: str, *args: object) -> None:
            """No line per request in the output of the tests."""

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    made.url = f"http://127.0.0.1:{server.server_address[1]}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield made
    server.shutdown()
    server.server_close()


def project(work: Path, goes: tuple[str, ...] = GONE, word: bool | str = True) -> Path:
    """A project folder with the two lists, and the user's word for the delete list; its records.

    Args:
        work: The folder of the test.
        goes: The keys of the delete list.
        word: True for a word that names the list, False for none, or the sha256 it names.
    """
    configs, records = work / "project" / "configs", work / "project" / "results" / "v2_s7_m0"
    (configs / "v2").mkdir(parents=True)
    shutil.copy(REPO / "configs" / "base.yaml", configs / "base.yaml")
    rows = [{"key": key, "bytes": "3", "crc32c": "AAAAAA=="} for key in goes]
    write_table(records / DELETE_FILE, DELETE_COLUMNS, rows)
    kept = {"key": KEPT, "bytes": "4", "md5": "CY9rzUYh03PK3k6DJie09g==", "crc32c": "hqBywA=="}
    write_table(records / KEEP_FILE, KEEP_COLUMNS, [kept])
    if word:
        sha256 = word if isinstance(word, str) else file_sha256(records / DELETE_FILE)
        text = f'given_at: 2026-12-27\nwords: go\nlists:\n  {DELETE_FILE}: "{sha256}"\n'
        (configs / "v2" / WORD_CONFIG).write_text(text, encoding="utf-8")
    (work / "driver.py").write_text(DRIVER, encoding="utf-8")
    (work / "calls").write_text("", encoding="utf-8")
    return records


def program(bucket: Bucket, call: str) -> str:
    """The bash program that runs one call of the script's functions with the stand-ins."""
    # v2_rest takes a whole address only with https://; the bucket on this machine has none.
    functions = "".join(_function(name) for name in FUNCTIONS).replace("https://*)", "http*)")
    return f"set -euo pipefail\nV2_STORAGE_API={bucket.url}\n{functions}{STAND_INS}{call}\n"


def environment(work: Path, **more: str) -> dict[str, str]:
    """The environment of a run: TMPDIR is the test's, so what a run leaves behind can be seen."""
    (work / "tmp").mkdir(exist_ok=True)
    return {**os.environ, "WORK": str(work), "PYTHON": sys.executable,
            "TMPDIR": str(work / "tmp"), **more}  # fmt: skip


def run(work: Path, bucket: Bucket, call: str, **more: str) -> CompletedProcess[str]:
    """Run one call and wait for its end."""
    return subprocess.run(["bash", "-c", program(bucket, call)], capture_output=True, text=True,
                          check=False, env=environment(work, **more), timeout=60)  # fmt: skip


def runs(records: Path) -> list[dict[str, str]]:
    """The rows of deletions.csv."""
    path = records / "deletions.csv"
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_a_run_asks_for_exactly_the_keys_of_the_list_and_leaves_its_record(
    tmp_path: Path, bucket: Bucket
) -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    records = project(tmp_path)
    bucket.statuses["scratch/a/two.json"] = [404]
    result = run(tmp_path, bucket, "v2_delete_listed --delete")
    assert result.returncode == 0, result.stderr
    # Every key once, whole, in the v2 bucket: also the marker, whose name ends with a slash.
    assert bucket.requests and {method for method, _ in bucket.requests} == {"DELETE"}
    assert bucket.asked("DELETE") == sorted(GONE)
    row = runs(records)[0]
    assert (row["asked"], row["deleted"], row["already_gone"]) == ("4", "3", "1")
    assert (row["failed"], row["not_answered"]) == ("0", "0")
    assert row["list_sha256"] == file_sha256(records / DELETE_FILE)
    # The key that this run did not delete itself is named.
    others = (records / f"deletion_{row['run']}.csv").read_text(encoding="utf-8")
    assert others == "key,answer\nscratch/a/two.json,already gone\n"
    # The token reaches curl on its standard input only, and nothing is left behind.
    calls = (tmp_path / "calls").read_text(encoding="utf-8")
    assert bucket.tokens == {f"Bearer {TOKEN}"}
    assert TOKEN not in calls and TOKEN not in result.stdout + result.stderr
    assert list((tmp_path / "tmp").iterdir()) == []

    # Run again: everything is gone already, which is no error.
    bucket.statuses = {key: [404] for key in GONE}
    again = run(tmp_path, bucket, "v2_delete_listed --delete")
    assert again.returncode == 0, again.stderr
    assert (runs(records)[1]["deleted"], runs(records)[1]["already_gone"]) == ("0", "4")


def test_a_dry_run_says_what_would_go_and_sends_nothing(tmp_path: Path, bucket: Bucket) -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    records = project(tmp_path, word=False)
    result = run(tmp_path, bucket, "v2_delete_listed")
    assert result.returncode == 0, result.stderr
    assert "scratch/a  2  6" in result.stdout and "in all  4  12" in result.stdout
    assert "nothing was deleted" in result.stdout
    assert bucket.requests == [] and runs(records) == []
    assert (tmp_path / "calls").read_text(encoding="utf-8") == ""


def test_nothing_is_sent_without_the_users_word_for_this_very_list(
    tmp_path: Path, bucket: Bucket
) -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    for number, word in enumerate((False, "0" * 64)):
        work = tmp_path / str(number)
        work.mkdir()
        records = project(work, word=word)
        result = run(work, bucket, "v2_delete_listed --delete")
        assert result.returncode != 0 and "the user's word" in result.stderr
        assert bucket.requests == [] and runs(records) == []
    # A list that is not committed as it stands is refused before the script is asked.
    (tmp_path / "1" / "uncommitted").touch()
    result = run(tmp_path / "1", bucket, "v2_delete_listed --delete")
    assert result.returncode != 0 and "is not committed" in result.stderr
    assert bucket.requests == []


@pytest.mark.parametrize(
    "key", [KEPT, "inputs/data/x.parquet", "states/../inputs/x", "scratch/a/*", "pipelines/x"]
)
def test_a_list_with_a_key_that_may_not_go_is_refused_as_a_whole(
    tmp_path: Path, bucket: Bucket, key: str
) -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    project(tmp_path, goes=(*GONE, key))
    for call in ("v2_delete_listed", "v2_delete_listed --delete"):
        result = run(tmp_path, bucket, call)
        assert result.returncode != 0 and key.split("*")[0] in result.stderr
    assert bucket.requests == []


def test_one_key_or_one_folder_of_the_list_and_never_a_pattern(
    tmp_path: Path, bucket: Bucket
) -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    project(tmp_path)
    assert run(tmp_path, bucket, "v2_delete_listed --folder scratch/a --delete").returncode == 0
    assert bucket.asked("DELETE") == ["scratch/a/one.json", "scratch/a/two.json"]
    bucket.requests.clear()
    assert run(tmp_path, bucket, f"v2_delete_listed --key {GONE[3]} --delete").returncode == 0
    assert bucket.asked("DELETE") == [GONE[3]]
    bucket.requests.clear()
    for wrong in ("--key 'scratch/a/*'", "--folder scratch", "--key scratch/a", f"--key {KEPT}",
                  "--key scratch/a/one.json --folder scratch/a", "--list ../x.csv"):  # fmt: skip
        result = run(tmp_path, bucket, f"v2_delete_listed {wrong} --delete")
        assert result.returncode != 0, wrong
    assert bucket.requests == []


def test_a_refusal_stops_the_run_after_its_part_and_is_recorded(
    tmp_path: Path, bucket: Bucket
) -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    records = project(tmp_path)
    bucket.statuses["scratch/"] = [403]
    result = run(tmp_path, bucket, "v2_delete_listed --delete")
    # Two keys a part here: the second part was never sent.
    assert result.returncode == 1 and "stopped" in result.stderr
    assert bucket.asked("DELETE") == sorted(GONE[:2])
    row = runs(records)[0]
    assert [row[name] for name in ("asked", "deleted", "already_gone", "failed", "not_answered")]\
        == ["4", "1", "0", "1", "2"]  # fmt: skip
    others = (records / f"deletion_{row['run']}.csv").read_text(encoding="utf-8").splitlines()
    assert others[1] == "scratch/,failed 403" and others[2].endswith(",not answered")


def test_a_fault_of_the_service_is_tried_again_and_counted_once(
    tmp_path: Path, bucket: Bucket
) -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    records = project(tmp_path)
    bucket.statuses["scratch/a/one.json"] = [503, 204]
    assert run(tmp_path, bucket, "v2_delete_listed --delete").returncode == 0
    assert bucket.asked("DELETE") == sorted((*GONE, "scratch/a/one.json"))
    assert (runs(records)[0]["asked"], runs(records)[0]["deleted"]) == ("4", "4")


def test_a_run_that_is_stopped_leaves_its_record_too(tmp_path: Path, bucket: Bucket) -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    records = project(tmp_path)
    bucket.seconds = 0.6
    started = subprocess.Popen(["bash", "-c", program(bucket, "v2_delete_listed --delete")],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                               env=environment(tmp_path))  # fmt: skip
    deadline = time.monotonic() + 30
    while not bucket.requests and time.monotonic() < deadline:
        time.sleep(0.02)
    started.send_signal(signal.SIGTERM)
    started.communicate(timeout=30)
    assert started.returncode == 130
    # The part that was under way was answered; the second one was never sent.
    row = runs(records)[0]
    assert (row["asked"], row["deleted"], row["not_answered"]) == ("4", "2", "2")
    assert list((tmp_path / "tmp").iterdir()) == []


def test_one_name_for_both_buckets_stops_every_command_that_writes(
    tmp_path: Path, bucket: Bucket
) -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    project(tmp_path)
    for call in ("v2_delete_listed --delete", f"v2_restore_listed {KEPT}"):
        result = run(tmp_path, bucket, call, MADE_UP_V1_BUCKET=V2_BUCKET)
        assert result.returncode != 0 and "not a bucket of its own" in result.stderr
    assert bucket.requests == []


def test_a_fetch_takes_the_files_of_the_lists_only_and_compares_them(
    tmp_path: Path, bucket: Bucket
) -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    project(tmp_path)
    bucket.contents = {KEPT: b"test"}  # its md5 and its crc32c are in the made-up keep list
    fetch = (INFRA / "operate.sh").read_text(encoding="utf-8")
    fetch = fetch[fetch.index("\n  v2-fetch-listed)\n") :]
    block = fetch[: fetch.index("\n    ;;\n") + 7]
    ready = 'require_v2_pipeline() { :; }\nset -- "$KEYS" "$TARGET"\n'
    fetch = f"{ready}case v2-fetch-listed in{block}esac"
    keys, target = tmp_path / "keys", tmp_path / "mirror"
    target.mkdir()
    keys.write_text(f"{KEPT}\n", encoding="utf-8")
    names = {"KEYS": str(keys), "TARGET": str(target)}
    result = run(tmp_path, bucket, fetch, **names)
    assert result.returncode == 0, result.stderr
    assert (target / KEPT).read_bytes() == b"test"
    assert bucket.requests == [("GET", KEPT)]
    # A file that is there is not fetched again; one with another content is told.
    assert run(tmp_path, bucket, fetch, **names).returncode == 0
    assert bucket.requests == [("GET", KEPT)]
    (target / KEPT).write_bytes(b"tesT")
    assert run(tmp_path, bucket, fetch, **names).returncode != 0
    for wrong in ("states/b/other.json", "scratch/"):
        keys.write_text(f"{wrong}\n", encoding="utf-8")
        assert run(tmp_path, bucket, fetch, **names).returncode != 0
    assert bucket.requests == [("GET", KEPT)]


def version(key: str, generation: int, size: int = 3, crc32c: str = "AAAAAA==") -> dict[str, str]:
    """An object of a listing, as Cloud Storage writes it."""
    return {"name": key, "size": str(size), "crc32c": crc32c, "generation": str(generation),
            "hardDeleteTime": "2027-01-02T00:00:00Z"}  # fmt: skip


def test_a_restore_brings_back_the_listed_version_and_replaces_nothing(
    tmp_path: Path, bucket: Bucket
) -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    project(tmp_path)
    key = GONE[1]
    # Three deleted versions of the key, the newest with another content; another key beside them.
    deleted = [version(key, 7), version(key, 8), version(key, 9, size=5), version(f"{key}.x", 10)]
    bucket.listing = {"live": {}, "deleted": {"items": deleted}}
    result = run(tmp_path, bucket, f"v2_restore_listed {key}")
    assert result.returncode == 0, result.stderr
    assert ("POST", f"{key}/restore") in bucket.requests
    query = next(text for name, text in bucket.requests if name == "query")
    assert parse_qs(query)["generation"] == ["8"] and parse_qs(query)["ifGenerationMatch"] == ["0"]
    # The listed object is live: nothing to restore. Another one is live, and the key is not kept.
    bucket.requests.clear()
    for live in (version(key, 11), version(key, 11, size=9)):
        bucket.listing["live"] = {"items": [live]}
        assert run(tmp_path, bucket, f"v2_restore_listed {key}").returncode != 0
    # No version with the bytes and the hash of the list is left.
    bucket.listing = {"live": {}, "deleted": {"items": deleted[2:]}}
    assert run(tmp_path, bucket, f"v2_restore_listed {key}").returncode != 0
    assert bucket.asked("POST") == []


def test_a_kept_object_that_changed_is_replaced_by_the_listed_version(
    tmp_path: Path, bucket: Bucket
) -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    project(tmp_path)
    bucket.listing = {
        "live": {"items": [version(KEPT, 12, size=9)]},
        "deleted": {"items": [version(KEPT, 6, size=4, crc32c="hqBywA==")]},
    }
    assert run(tmp_path, bucket, f"v2_restore_listed {KEPT}").returncode == 0
    query = next(text for name, text in bucket.requests if name == "query")
    assert parse_qs(query)["generation"] == ["6"] and parse_qs(query)["ifGenerationMatch"] == ["12"]


def test_the_two_small_commands_ask_the_committed_table_first(tmp_path: Path) -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    (tmp_path / "rest").write_text("", encoding="utf-8")
    result, calls = _command(tmp_path, "v2-delete-drill-service")
    assert result.returncode == 0, result.stderr
    assert "goes --kind Cloud Run service --name v2's drill service" in calls[0]
    assert calls[1:] == [
        "g [run] [services] [delete] [made-up-v2-drill] [--region] [here] [--quiet]"
    ]
    result, calls = _command(tmp_path, "v2-delete-bq-table", "one_table")
    assert result.returncode == 0 and "goes --kind BigQuery table --name one_table" in calls[0]
    assert calls[1].startswith("rest DELETE ") and calls[1].endswith("/tables/one_table")
    # The table does not say that it goes, or the user's word is missing: nothing is deleted.
    refusing = 'uv() { echo "uv $*" >> "$WORK/calls"; return 1; }\n'
    for name, argument in (("v2-delete-drill-service", ""), ("v2-delete-bq-table", "articles")):
        result, calls = _command(tmp_path, name, argument, after=refusing)
        assert result.returncode != 0 and len(calls) == 1


def test_only_the_new_functions_send_a_deletion_to_the_v2_bucket() -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    text = (INFRA / "operate.sh").read_text(encoding="utf-8")
    code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    # One place sends DELETE requests to objects, and one function calls it with that method.
    assert code.count("v2_object_requests DELETE") == 1
    assert "v2_object_requests DELETE" in _function("v2_delete_listed")
    sender = _function("v2_object_requests")
    assert "--globoff" in sender and "${EXPERIMENT_BUCKET}" in sender
    for word in ("${BUCKET}", "--recursive", "storage rm", "rsync"):
        assert word not in sender + _function("v2_delete_listed"), word
