"""The drill commands of infra/operate.sh (v2-s6-m4, m5; docs/mlops_v2.md §15), run with stand-ins.

Each test runs a command's own bash source with stand-ins for gcloud (function g), for the listing
of a state and for uv; no cloud API is called. What must hold (the task of 2026-12-23): a drill
command writes only into a drill state (below states/s6m4-drill- or, from m5 on,
states/s6m5-drill-), never into an existing state, and never replaces or deletes an object; what it
fetches or uploads lies outside the repository.

infra/ is not in a container image (.dockerignore), so each test has a branch for that case.
"""

import json
import os
import subprocess
from pathlib import Path
from subprocess import CompletedProcess

import pytest
from test_infra_rules import INFRA, REPO, _code_lines, _function, _in_image

from hmrec.drills.settings import PREFIXES

PREFIX = "states/s6m4-drill-"
DIGEST = "sha256:" + "a" * 64
# Split: the publication tests refuse a bucket URL in any code file, a made-up one too.
BUCKET = "gs://" + "made-up-bucket"
FUNCTIONS = ("require_v2_state", "is_v2_drill_state", "require_v2_drill_state",
             "v2_outside_folder", "require_digest",
             "v2_service_flags", "v2_mask", "v2_limited", "v2_read_again", "v2_write_once",
             "v2_dry_run_once")  # fmt: skip
NAMES = ("V2_STATES_FOLDER", "V2_SCRATCH_FOLDER", "V2_DRILL_PREFIXES", "V2_SERVICE_STATE_MOUNT",
         "V2_LISTING_LIMIT_SECONDS", "V2_COPY_LIMIT_SECONDS", "V2_UPLOAD_LIMIT_SECONDS",
         "V2_UPLOAD_BYTES_A_SECOND")  # fmt: skip
# gcloud's words for a write that the precondition refuses: the object exists.
REFUSED = "ERROR: HTTPError 412: At least one of the pre-conditions you specified did not hold.\n"
# gcloud, a state's listing and uv: each call adds a line to `calls`, its answer is a file. A call
# that matches `fail` fails every time, with the words of `refusal`; one that matches `fail_once`
# the first time only.
STAND_INS = """
sleep() { :; }
PROJECT_ID=made-up-project EXPERIMENT_BUCKET=made-up-bucket V2_PROJECT_NUMBER=123456789012
REGION=here IMAGE_REPOSITORY=repo/image V2_SERVICE_NAME=made-up-v2 IMAGE_UID=7
SERVICE_NAME=made-up JOB_NAME=made-up-weekly BQ_DATASET=made_up_dataset
V2_DRILL_SERVICE_NAME=made-up-v2-drill V2_SERVICE_RUNTIME_SERVICE_ACCOUNT_NAME=reader
SERVICE_CPU=1 SERVICE_MEMORY=1Gi SERVICE_PORT=8080 SERVICE_POLL_SECONDS=60
require_v2() { :; }
require_v2_pipeline() { :; }
g() {
  printf 'g' >> "$WORK/calls"; printf ' [%s]' "$@" >> "$WORK/calls"; echo >> "$WORK/calls"
  case " $* " in *" --dry-run "*) cat "$WORK/dry_run" ;; esac
  case "$*" in "storage ls "*) cat "$WORK/ls_$(basename "$3")" || return 1 ;; esac
  case "$*" in "logging read "*) cat "$WORK/log" 2>/dev/null || true ;; esac
  if [ -e "$WORK/fail_once" ] && grep -q -- "$(cat "$WORK/fail_once")" <<< " $* "; then
    rm "$WORK/fail_once"
    return 1
  fi
  [ -e "$WORK/fail" ] && grep -q -- "$(cat "$WORK/fail")" <<< " $* " || return 0
  cat "$WORK/refusal" 2>/dev/null
  return 1
}
v2_state_listing() {
  echo "listing $1" >> "$WORK/calls"
  [ "$(cat "$WORK/listing_fails" 2>/dev/null)" != "$1" ] || return 1
  cat "$WORK/listing/${1#states/}" 2>/dev/null || true
}
v2_rest() { echo "rest $*" >> "$WORK/calls"; cat "$WORK/rest"; }
uv() {
  echo "uv $*" >> "$WORK/calls"
  case " $* " in
    *" copies "*) cat "$WORK/copies" ;;
    *" note "*) echo "provoked on purpose" ;;
    *" resource-rows "*) cat "$WORK/rows" ;;
    *" rule-check "*) cat "${@: -1}" > "$WORK/keys"; [ ! -e "$WORK/rule_fails" ] || return 1 ;;
    *" written "*) [ ! -e "$WORK/written_fails" ] || return 1 ;;
  esac
}
"""


def _names() -> str:
    """The lines of infra/operate.sh that define the folders the commands use."""
    lines = _code_lines(INFRA / "operate.sh")
    return "\n".join(line for line in lines if line.split("=")[0] in NAMES) + "\n"


def _command(
    folder: Path, name: str, *arguments: str, cwd: Path = REPO, after: str = ""
) -> tuple[CompletedProcess[str], list[str]]:
    """Run one command of infra/operate.sh with the stand-ins: its result and their calls.

    `after` is bash text that comes after the script's own functions, so it can replace one.
    """
    text = (INFRA / "operate.sh").read_text(encoding="utf-8")
    block = text[text.index(f"\n  {name})\n") :]
    block = block[: block.index("\n    ;;\n") + 7]
    program = "".join(
        ["set -euo pipefail\n", _names(), STAND_INS, *(_function(one) for one in FUNCTIONS), after,
         f"case {name} in{block}esac\n"]
    )  # fmt: skip
    (folder / "calls").write_text("", encoding="utf-8")
    result = subprocess.run(
        ["bash", "-c", program, "operate.sh", *arguments], capture_output=True, text=True,
        check=False, cwd=cwd, env={**os.environ, "WORK": str(folder)},
    )  # fmt: skip
    return result, (folder / "calls").read_text(encoding="utf-8").splitlines()


def _listing(folder: Path, state: str, text: str) -> None:
    (folder / "listing").mkdir(exist_ok=True)
    (folder / "listing" / state).write_text(text, encoding="utf-8")


def _copies(folder: Path) -> None:
    """Two copies, the first with a pattern and the second with none."""
    lines = [f"states/source\t{PREFIX}3\t\\A(?:a|b/.*)\\Z", f"states/source-boot\t{PREFIX}3-boot\t"]
    (folder / "copies").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _listing(folder, "source", "states/source/x,1,m,c\n")
    _listing(folder, "source-boot", "states/source-boot/y,1,m,c\n")
    (folder / "dry_run").write_text("", encoding="utf-8")


def test_a_copy_goes_into_new_drill_states_only_and_is_then_checked(tmp_path: Path) -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    _copies(tmp_path)
    result, calls = _command(tmp_path, "v2-drill-copy", "3", "1")
    assert result.returncode == 0, result.stderr
    kinds = [call.split()[0] + (" sync" if "rsync" in call else "") for call in calls]
    # The rules, both targets' listings, the check of both copies (gcloud's dry run against the
    # rule), and only then a copy; each copy is compared at once.
    checks, copies = ["listing", "g sync", "uv"] * 2, ["listing", "g sync", "listing", "uv"] * 2
    assert kinds == ["uv", "listing", "listing", *checks, *copies]
    syncs = [call for call in calls if "rsync" in call]
    assert ["--dry-run" in call for call in syncs] == [True, True, False, False]
    first, second = syncs[2:]
    assert first == (
        "g [storage] [rsync] [--recursive] [--no-clobber] [--exclude] [\\A(?:a|b/.*)\\Z] "
        f"[{BUCKET}/states/source] [{BUCKET}/{PREFIX}3]"
    )
    assert "--exclude" not in second and second.endswith(f"[{BUCKET}/{PREFIX}3-boot]")
    assert f"check-copy 3 {PREFIX}3-boot --source-listing" in calls[-1]


def test_a_copy_that_a_network_error_ends_goes_on_with_what_is_missing(tmp_path: Path) -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    _copies(tmp_path)
    for broken in ("--dry-run", "states/source-boot "):
        (tmp_path / "fail_once").write_text(broken, encoding="utf-8")
        result, calls = _command(tmp_path, "v2-drill-copy", "3", "1")
        assert result.returncode == 0, result.stderr
        assert result.stderr.count("did not end well") == 1 and "again 1 of 3" in result.stderr
        # The same command again, which leaves every object that is there as it is.
        syncs = [call for call in calls if "rsync" in call]
        assert len(syncs) == 5 and all("[--no-clobber]" in call for call in syncs)
        assert sum("check-copy" in call for call in calls) == 2
    # It gives up after the third repeat, and the copy is neither checked nor recorded.
    (tmp_path / "fail").write_text("--no-clobber .*states/source ", encoding="utf-8")
    result, calls = _command(tmp_path, "v2-drill-copy", "3", "1")
    assert result.returncode != 0 and not any("check-copy" in call for call in calls)


def test_nothing_is_copied_when_the_check_of_one_copy_fails(tmp_path: Path) -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    _copies(tmp_path)
    (tmp_path / "rule_fails").write_text("", encoding="utf-8")
    result, calls = _command(tmp_path, "v2-drill-copy", "3", "1")
    assert result.returncode != 0
    syncs = [call for call in calls if "rsync" in call]
    assert len(syncs) == 1 and "[--dry-run]" in syncs[0]


def test_nothing_is_copied_when_one_target_exists_or_a_source_is_empty(tmp_path: Path) -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    _copies(tmp_path)
    _listing(tmp_path, "s6m4-drill-3-boot", f"{PREFIX}3-boot/z,1,m,c\n")
    result, calls = _command(tmp_path, "v2-drill-copy", "3", "1")
    assert result.returncode != 0 and f"{PREFIX}3-boot exists" in result.stdout
    assert not any("rsync" in call for call in calls)
    _listing(tmp_path, "s6m4-drill-3-boot", "")
    _listing(tmp_path, "source", "")
    result, calls = _command(tmp_path, "v2-drill-copy", "3", "1")
    assert result.returncode != 0 and "states/source holds no object" in result.stdout
    assert not any("rsync" in call for call in calls)
    # A copy whose target is no drill state is refused, whatever the config says.
    (tmp_path / "copies").write_text("states/source\tstates/s6m2-pipeline\t\n", encoding="utf-8")
    result, calls = _command(tmp_path, "v2-drill-copy", "3", "1")
    assert result.returncode != 0 and "refused: a drill writes only below" in result.stdout
    assert not any("rsync" in call for call in calls)


def test_the_check_of_a_copy_writes_nothing_and_reads_gclouds_own_list(tmp_path: Path) -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    _copies(tmp_path)
    source, target = f"{BUCKET}/states/source", f"{BUCKET}/{PREFIX}3"
    lines = [f"Would copy {source}/jobs/a.json#1700000000000001 to {target}/jobs/a.json",
             "a line of something else"]  # fmt: skip
    (tmp_path / "dry_run").write_text("\n".join(lines) + "\n", encoding="utf-8")
    result, calls = _command(tmp_path, "v2-drill-copy", "3", "1", "check")
    assert result.returncode == 0, result.stderr
    syncs = [call for call in calls if "rsync" in call]
    assert len(syncs) == 2 and all("[--dry-run]" in call for call in syncs)
    assert not any("check-copy" in call for call in calls)
    # Two copies of one source at the same time must not share gcloud's temporary listing.
    text = (INFRA / "operate.sh").read_text(encoding="utf-8")
    block = text[text.index("  v2-drill-copy)") : text.index("  v2-drill-put)")]
    own = 'export CLOUDSDK_STORAGE_RSYNC_FILES_DIRECTORY="${workdir}/rsync"'
    assert block.index(own) < block.index("g storage rsync")
    # The keys the script gets are without the generation.
    (tmp_path / "copies").write_text(f"states/source\t{PREFIX}3\t\n", encoding="utf-8")
    _command(tmp_path, "v2-drill-copy", "3", "1", "check")
    assert (tmp_path / "keys").read_text(encoding="utf-8") == "jobs/a.json\n"
    # A dry run that fails says why, without the bucket's name.
    (tmp_path / "fail").write_text("rsync", encoding="utf-8")
    result, _ = _command(tmp_path, "v2-drill-copy", "3", "1", "check")
    assert result.returncode != 0 and "Would copy" in result.stdout
    assert "made-up-bucket" not in result.stdout + result.stderr


def test_a_put_writes_each_file_once_and_only_into_a_drill_state(tmp_path: Path) -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    files = tmp_path / "files"
    (files / "results").mkdir(parents=True)
    for name in ("results/monitoring.csv", "current.json"):
        (files / name).write_text("x", encoding="utf-8")
    result, calls = _command(tmp_path, "v2-drill-put", f"{PREFIX}6", str(files))
    assert result.returncode == 0, result.stderr
    writes = [call for call in calls if "[cp]" in call]
    assert len(writes) == 2 and all("[--if-generation-match=0]" in call for call in writes)
    assert writes[1].endswith(f"/{PREFIX}6/results/monitoring.csv]")
    # The state's listing is piped into the check: the two start together, in no fixed order.
    listed, recorded = sorted(calls[-2:])
    assert listed == f"listing {PREFIX}6"
    assert recorded.startswith(f"uv run python scripts/v2_drill.py written {PREFIX}6")
    # An object that exists: gcloud refuses, and nothing is replaced. The command goes on, and the
    # comparison of every file with the listing decides: the same file, or an error.
    (tmp_path / "fail").write_text("current.json", encoding="utf-8")
    (tmp_path / "refusal").write_text(REFUSED, encoding="utf-8")
    result, calls = _command(tmp_path, "v2-drill-put", f"{PREFIX}6", str(files))
    assert result.returncode == 0 and "not written by this call: current.json" in result.stdout
    assert sum("[cp]" in call for call in calls) == 2 and any(" written " in call for call in calls)
    (tmp_path / "written_fails").write_text("", encoding="utf-8")
    result, _ = _command(tmp_path, "v2-drill-put", f"{PREFIX}6", str(files))
    assert result.returncode != 0
    (tmp_path / "written_fails").unlink()
    (tmp_path / "fail").unlink()
    for state in ("states/s6m2-pipeline", "states/s6m3-smoke", PREFIX, "scratch/s6m4-drill-1", ""):
        result, calls = _command(tmp_path, "v2-drill-put", state, str(files))
        assert result.returncode != 0 and calls == [], state
    for folder in (str(REPO / "results"), "relative", str(tmp_path / "missing"), ""):
        result, calls = _command(tmp_path, "v2-drill-put", f"{PREFIX}6", folder)
        assert result.returncode != 0 and calls == [], folder


def test_the_drill_states_of_both_milestones_may_be_written_and_no_other(tmp_path: Path) -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    # The script and the drills' configs name the same prefixes.
    (line,) = [line for line in _names().splitlines() if line.startswith("V2_DRILL_PREFIXES=")]
    named = line.split("=", 1)[1].strip('"').replace("${V2_STATES_FOLDER}", "states").split()
    assert named == [f"states/{prefix}" for prefix in PREFIXES.values()]
    files = tmp_path / "files"
    files.mkdir()
    (files / "a.json").write_text("x", encoding="utf-8")
    for state in ("states/s6m4-drill-6", "states/s6m5-drill-10",
                  "states/s6m5-drill-10-r2-20200923-a1"):  # fmt: skip
        result, calls = _command(tmp_path, "v2-drill-put", state, str(files))
        assert result.returncode == 0 and any("[cp]" in call for call in calls), state
    for state in ("states/s6m5-drill-", "states/s6m5-smoke", "states/s6m6-drill-1",
                  "states/s6m5-drill", "scratch/s6m5-drill-10"):  # fmt: skip
        result, calls = _command(tmp_path, "v2-drill-put", state, str(files))
        assert result.returncode != 0 and calls == [], state


def test_an_upload_that_fails_or_hangs_is_made_again(tmp_path: Path) -> None:
    # v2-s6-m4: an upload of 775 bytes stood still for 16 minutes, after it had written its object.
    if _in_image():
        assert not INFRA.exists()
        return
    files = tmp_path / "files"
    files.mkdir()
    (files / "metadata.json").write_text("x", encoding="utf-8")
    put = ("v2-drill-put", f"{PREFIX}1-inputs", str(files))
    # A network error, once: the second try writes it.
    (tmp_path / "fail_once").write_text("metadata.json", encoding="utf-8")
    result, calls = _command(tmp_path, *put)
    assert result.returncode == 0 and "not written by this call" not in result.stdout
    assert sum("[cp]" in call for call in calls) == 2
    assert result.stderr.count("the write did not end well (status 1; ") == 1
    # Every time: four tries, then the comparison with the listing decides.
    (tmp_path / "fail").write_text("metadata.json", encoding="utf-8")
    result, calls = _command(tmp_path, *put)
    assert sum("[cp]" in call for call in calls) == 4 and " written " in calls[-1] + calls[-2]
    assert "not written by this call: metadata.json" in result.stdout
    # The limit: 60 seconds, and one more for each 250,000 bytes. No parts outside the state, and no
    # worker process that could wait for its parent.
    (tmp_path / "fail").unlink()
    (files / "metadata.json").write_bytes(b"x" * 1_000_000)
    settings = ("PARALLEL_COMPOSITE_UPLOAD_ENABLED", "PROCESS_COUNT", "THREAD_COUNT")
    seen = " ".join(["limit $1", *(f"$CLOUDSDK_STORAGE_{name}" for name in settings)])
    result, _ = _command(tmp_path, *put, after=f'v2_limited() {{ echo "{seen}"; }}\n')
    assert "limit 64 False 1 1" in result.stdout


def test_one_object_is_copied_or_fetched_once(tmp_path: Path) -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    source = "states/s5m0-test/chains/r12/T3/T3.pt"
    result, calls = _command(tmp_path, "v2-drill-object", source, f"{PREFIX}9b-20200923-a1", "k.pt")
    assert result.returncode == 0, result.stderr
    (copied,) = [call for call in calls if "[cp]" in call]
    assert "[--if-generation-match=0]" in copied and copied.endswith(
        f"/{PREFIX}9b-20200923-a1/k.pt]"
    )
    assert "listing states/s5m0-test" in calls and f"--object {source}" in calls[-1]
    result, calls = _command(tmp_path, "v2-drill-object", source, "states/s6m3-smoke", "k.pt")
    assert result.returncode != 0 and calls == []

    out = tmp_path / "out"
    out.mkdir()
    fetch = ("v2-drill-fetch", "states/s6m3-smoke-20200923-a1", "a/part.parquet")
    result, calls = _command(tmp_path, *fetch, str(out))
    assert result.returncode == 0 and calls[0].endswith(
        "/out/s6m3-smoke-20200923-a1/a/part.parquet]"
    )
    there = out / "s6m3-smoke-20200923-a1" / "a" / "part.parquet"
    there.write_text("x", encoding="utf-8")
    result, calls = _command(tmp_path, *fetch, str(out))
    assert result.returncode != 0 and calls == [] and "nothing is replaced" in result.stdout
    result, calls = _command(tmp_path, *fetch, str(REPO / "artifacts"))
    assert result.returncode != 0 and calls == []


def test_the_drill_service_serves_one_drill_state_read_only_with_the_note(tmp_path: Path) -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    result, calls = _command(tmp_path, "v2-create-drill-service", DIGEST, f"{PREFIX}5")
    assert result.returncode == 0, result.stderr
    deploy = calls[-1]
    assert deploy.startswith("g [run] [deploy] [made-up-v2-drill] ")
    assert "[--max-instances] [1]" in deploy and "[--min-instances] [0]" in deploy
    assert "[--no-allow-unauthenticated]" in deploy
    assert f"readonly=true,mount-options=only-dir={PREFIX}5;" in deploy
    assert "HMREC_V2_SERVICE_POLL_SECONDS=60,HMREC_ALERT_NOTE=provoked on purpose]" in deploy
    for state in ("states/s6m2-pipeline", PREFIX, ""):
        result, calls = _command(tmp_path, "v2-create-drill-service", DIGEST, state)
        assert result.returncode != 0 and not any("deploy" in call for call in calls), state


def test_no_drill_command_removes_or_replaces_an_object() -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    code = "\n".join(_code_lines(INFRA / "operate.sh"))
    drills = code[code.index("  v2-drill-copy)") : code.index("  v2-state-times)")]
    for write in ("storage rm", "storage mv", "delete", "v2_rest", "--no-check"):
        assert write not in drills, write
    # The only copy of its own is the fetch's; the two that write go through v2_write_once.
    (fetched,) = [line.strip() for line in drills.splitlines() if "storage cp" in line]
    assert fetched.endswith('/${key}" "$target" 2>&1 |')
    (written,) = [line for line in _function("v2_write_once").splitlines() if "storage cp" in line]
    assert "--if-generation-match=0" in written
    # Each command that writes asks for a drill state before anything else is read or written.
    for command in ("v2-drill-put", "v2-drill-object"):
        block = drills[drills.index(f"  {command})") :]
        assert block.index("require_v2_drill_state") < block.index("v2_write_once")


# ---------------------------------------------------------------- the two readings of part A

ALERTS = {
    "alerts": [
        {"openTime": "2026-12-23T01:00:20Z", "state": "OPEN", "log": {"extractedLabels": {
            "note": "provoked on purpose", "run": "drill-3"}},
         "policy": {"displayName": "hmrec: v2 refused to publish a release",
                    "name": "projects/123456789012/alertPolicies/1"},
         "resource": {"type": "ml_job", "labels": {"project_id": "made-up-project"}}},
        {"openTime": "2026-12-18T09:28:51Z", "closeTime": "2026-12-18T10:04:15Z",
         "state": "CLOSED", "policy": {"displayName": "hmrec: a tick stopped"}},
    ]
}  # fmt: skip


def test_the_incidents_are_read_through_v2_rest_and_masked(tmp_path: Path) -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    (tmp_path / "rest").write_text(json.dumps(ALERTS), encoding="utf-8")
    result, calls = _command(tmp_path, "v2-incidents")
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        "policy,opened_at_utc,closed_at_utc,state,resource,note,run",
        "hmrec: v2 refused to publish a release,2026-12-23T01:00:20Z,,OPEN,ml_job,"
        "provoked on purpose,drill-3",
        "hmrec: a tick stopped,2026-12-18T09:28:51Z,2026-12-18T10:04:15Z,CLOSED,,,",
    ]
    assert calls == [
        "rest GET https://monitoring.googleapis.com/v3/projects/made-up-project/alerts"
        "?orderBy=open_time%20desc&pageSize=50"
    ]
    whole, _ = _command(tmp_path, "v2-incidents", "json")
    assert "123456789012" not in whole.stdout and "made-up-project" not in whole.stdout
    assert "projects/<project number>/alertPolicies/1" in whole.stdout


def test_log_entries_are_the_newest_of_their_time_span_and_come_oldest_first(
    tmp_path: Path,
) -> None:
    # gcloud reads --freshness only with the newest first ("Works only with DESC ordering").
    if _in_image():
        assert not INFRA.exists()
        return
    entries = [{"timestamp": f"2026-12-23T0{hour}:00:00Z", "logName": "projects/made-up-project/x"}
               for hour in (3, 2, 1)]  # fmt: skip
    (tmp_path / "log").write_text(json.dumps(entries), encoding="utf-8")
    result, (call,) = _command(tmp_path, "v2-log-entries", "jsonPayload.hmrec_alert:*", "2d")
    assert result.returncode == 0 and result.stderr == ""
    assert "[jsonPayload.hmrec_alert:*] [--freshness] [2d] [--order] [desc] [--limit] [200]" in call
    read = json.loads(result.stdout)
    assert [entry["timestamp"][11:13] for entry in read] == ["01", "02", "03"]
    assert "made-up-project" not in result.stdout
    # A limit that is reached is said, because older entries of the span may be missing.
    result, (call,) = _command(tmp_path, "v2-log-entries", "x", "1h", "3")
    assert "[--freshness] [1h] [--order] [desc] [--limit] [3]" in call
    assert "the limit of 3 entries is reached" in result.stderr
    assert len(json.loads(result.stdout)) == 3
    # Nothing matched: an empty list, whether gcloud prints one or nothing at all.
    for nothing in ("[]\n", ""):
        (tmp_path / "log").write_text(nothing, encoding="utf-8")
        result, _ = _command(tmp_path, "v2-log-entries", "x")
        assert (result.returncode, json.loads(result.stdout), result.stderr) == (0, [], "")


@pytest.mark.parametrize("command", ["v2-log-entries", "v2-incidents"])
def test_the_two_readings_write_nothing(command: str) -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    text = "\n".join(_code_lines(INFRA / "operate.sh"))
    block = text[text.index(f"  {command})") :]
    block = block[: block.index("\n    ;;\n")]
    assert "require_v2_pipeline" in block and block.rstrip().endswith("| v2_mask")
    for write in ("POST", "PATCH", "DELETE", "storage", "delete", "create", "submit"):
        assert write not in block, write
    # Of a request only the status: its address holds a customer id.
    assert "httpRequest.status)" in block or command != "v2-log-entries"
    assert "httpRequest)" not in block and "requestUrl" not in block


# ---------------------------------------------------------------- what a drill is judged from


def test_the_objects_of_a_state_are_listed_and_a_failed_read_is_no_empty_state(
    tmp_path: Path,
) -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    _listing(tmp_path, "s6m4-drill-1", f"{PREFIX}1/x,1,m,c\n")
    result, calls = _command(tmp_path, "v2-state-objects", f"{PREFIX}1")
    assert result.returncode == 0 and result.stdout == f"{PREFIX}1/x,1,m,c\n"
    assert calls == [f"listing {PREFIX}1"]
    # v2_list_state_once: gcloud ends with an error for a state without an object, and says so.
    program = (
        "set -euo pipefail\nEXPERIMENT_BUCKET=b V2_LISTING_LIMIT_SECONDS=9\n"
        'v2_limited() { shift; "$@"; }\ng() { echo "$ANSWER" >&2; return 1; }\n'
        + _function("v2_list_state_once")
        + 'v2_list_state_once states/x "$WORK/out" "$WORK/errors"; cat "$WORK/out"\n'
    )
    for answer, status in (("One or more URLs matched no objects.", 0), ("503 try later", 1)):
        environment = {**os.environ, "WORK": str(tmp_path), "ANSWER": f"ERROR: {answer}"}
        result = subprocess.run(["bash", "-c", program], capture_output=True, text=True,
                                check=False, env=environment)  # fmt: skip
        assert (result.returncode, result.stdout) == (status, ""), answer


def test_a_runs_compiled_spec_is_read_masked(tmp_path: Path) -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    spec = {"root": {}, "image": "here/made-up-project/x", "account": "123456789012-x"}
    (tmp_path / "rest").write_text(json.dumps({"name": "n", "pipelineSpec": spec}))
    text = (INFRA / "operate.sh").read_text(encoding="utf-8")
    stand_in = 'v2_job_id() { printf "%s" "$1"; }\n'
    block = text[text.index("\n  v2-pipeline-spec)\n") :]
    block = block[: block.index("\n    ;;\n") + 7]
    program = "set -euo pipefail\n" + STAND_INS + stand_in + _function("v2_mask")
    result = subprocess.run(
        ["bash", "-c", f"{program}case v2-pipeline-spec in{block}esac\n", "operate.sh", "77"],
        capture_output=True, text=True, check=False, env={**os.environ, "WORK": str(tmp_path)},
    )  # fmt: skip
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {
        "root": {}, "image": "here/<project>/x", "account": "<project number>-x"}  # fmt: skip


def test_a_spec_is_compiled_without_sending_anything() -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    code = "\n".join(_code_lines(INFRA / "operate.sh"))
    block = code[code.index("  v2-pipeline-compile)") : code.index("  v2-pipeline-wait)")]
    submit = code[code.index("  v2-pipeline-submit)") : code.index("  v2-pipeline-describe)")]
    # The same options go through the same function as those of a run; only the sending is missing.
    assert 'v2_pipeline_body "${workdir}/body.json" "" "$@"' in block
    assert 'v2_pipeline_body "${workdir}/body.json" "" "$@"' in submit
    assert "v2_rest POST" in submit and "v2_rest" not in block and "g " not in block
    assert block.rstrip().endswith("| v2_mask\n    ;;")


def test_the_logs_and_the_memory_of_the_drill_service_name_it(tmp_path: Path) -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    text = (INFRA / "operate.sh").read_text(encoding="utf-8")
    block = text[text.index("\n  v2-service-logs)\n") :]
    block = block[: block.index("\n    ;;\n") + 7]
    program = ("set -euo pipefail\n" + STAND_INS + _function("v2_named_service")
               + _function("v2_mask") + f"case v2-service-logs in{block}esac\n")  # fmt: skip
    for arguments, name in ((["release_loaded", "drill"], "made-up-v2-drill"),
                            ([], "made-up-v2")):  # fmt: skip
        (tmp_path / "calls").write_text("", encoding="utf-8")
        result = subprocess.run(
            ["bash", "-c", program, "operate.sh", *arguments], capture_output=True, text=True,
            check=False, env={**os.environ, "WORK": str(tmp_path)},
        )  # fmt: skip
        assert result.returncode == 0, result.stderr
        assert f'service_name="{name}"' in (tmp_path / "calls").read_text(encoding="utf-8")
    metric = text[text.index("\n  service-metric)\n") :]
    assert 'pipeline | drill) service="$(v2_named_service "$5")"' in metric[: metric.index(";;\n")]


def test_the_failed_tries_are_downloaded_for_a_drill_state_only(tmp_path: Path) -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    states = {f"{PREFIX}8-20200916-a1": False, "states/s6m3-smoke": True,
              "states/s6m5-drill-10": False, "states/s6m5-smoke": True}  # fmt: skip
    for state, excluded in states.items():
        work = tmp_path / state.replace("/", "_")
        work.mkdir()
        # The command makes its folder below the current one: here the test's, not the project's.
        result, calls = _command(work, "v2-download-records", state, cwd=work)
        assert result.returncode == 0, result.stderr
        assert (".failed" in calls[0]) is excluded, state
        assert ".parquet" in calls[0] and "^submission/" in calls[0]
