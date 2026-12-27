"""Static rules of the cloud scripts and the workflows (stage 3, M13 and M14; AGENTS.md §12).

    1. The repository is public: the names of the cloud project (infra/.env, which
       git ignores) are in no tracked file, and in no part of a tracked Word file.
    2. infra/setup.sh grants nothing at the level of Owner or Editor (it only
       REMOVES the Editor role Google gives the Compute Engine default service
       account), creates no key file, makes nothing public, and every grant has a
       comment that says what it allows and why.
    3. infra/operate.sh runs every gcloud command as the operator account.
    4. The image workflow and the deploy workflow use Workload Identity Federation
       with the least permissions, pin every action by commit hash, and take the
       names of the cloud project from repository secrets, never from the file.
    5. (M14) The service is created private, scaled to zero, with the state mounted
       read-only; setup.sh has one alert policy for each kind of alert line; the
       service image is pinned like the pipeline image and holds only the service.
    6. (v2-s1-m0) The runtime account of v2 jobs reaches the v2 bucket only; every
       v2 job runs as that account, with a time limit, no retry, no restart and no
       Spot machine; no v2 command writes to the bucket of stage 3, and the only v2
       deletion by a folder's name is one state under scratch/. What v2-s7-m0 deletes,
       key by key from its committed lists, is in test_stage7_cleanup_commands.py.

The files are read as text and no cloud API is called. A few functions of infra/operate.sh are
run on their own, with stand-ins for gcloud and curl (the mask, the questions to the service of
v2, the time limit of a download and of a state's listing).

infra/ and .github/ are not copied into a container image (.dockerignore is an
allow-list), so inside an image there is nothing to check: every test has an
explicit branch for that case and says why it holds there.
"""

import io
import json
import os
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from subprocess import CompletedProcess
from typing import Any

import pytest
import yaml

from hmrec.git_state import IMAGE_COMMIT_VARIABLE
from hmrec.recall_diagnosis.r6_models import CHAIN_INPUTS_PREFIX
from hmrec.recall_v2.inputs import DEPARTMENTS_FOLDER
from hmrec.structured_logs import ALERT_FIELD, ALERT_KINDS
from hmrec.tick_v2.alerts import TICK_ALERT_KINDS
from hmrec.v2_runtime import load_v2_runtime_config

REPO = Path(__file__).resolve().parents[2]
INFRA = REPO / "infra"
WORKFLOW = REPO / ".github" / "workflows" / "image.yml"
DEPLOY_WORKFLOW = REPO / ".github" / "workflows" / "deploy.yml"
PROJECT_SECRETS = {
    "GCP_WORKLOAD_IDENTITY_PROVIDER",
    "GCP_DEPLOYER_SERVICE_ACCOUNT",
    "GCP_IMAGE_REPOSITORY",
}
SCRIPTS = ("setup.sh", "teardown.sh", "operate.sh")
# The values of infra/.env that must never be published, and the shortest value that is
# searched for (a short one, like a region, would match by accident).
PRIVATE_KEYS = (
    "PROJECT_ID",
    "BUCKET",
    "OPERATOR_SERVICE_ACCOUNT",
    "ALERT_EMAIL",
    "EXPERIMENT_BUCKET",
)
MIN_PRIVATE_LENGTH = 8
# The pre-commit hook (AGENTS.md §10) and the publication-rule tests it runs.
HOOK = REPO / ".githooks" / "pre-commit"
PUBLICATION_TESTS = ("tests/unit/test_infra_rules.py", "tests/unit/test_versioning_rules.py")
PINNED_ACTION = re.compile(r"^[\w.-]+/[\w./-]+@[0-9a-f]{40}$")


def _in_image() -> bool:
    """True inside a container image: no infra/, no .github/, no .git (see the module docstring)."""
    return IMAGE_COMMIT_VARIABLE in os.environ


def _env_values(path: Path) -> dict[str, str]:
    """KEY=VALUE lines of an env file (comments and empty lines are skipped)."""
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            key, _, value = line.partition("=")
            values[key.strip()] = value.strip()
    return values


def _private_values(env_file: Path) -> list[str]:
    """The values of infra/.env that are searched for (long enough not to match by accident)."""
    values = _env_values(env_file)
    private = [
        values[key] for key in PRIVATE_KEYS if len(values.get(key, "")) >= MIN_PRIVATE_LENGTH
    ]
    assert private, "infra/.env holds no project id or bucket name to look for"
    return private


def _with_parts(content: bytes) -> bytes:
    """The bytes of a file, followed by those of its parts if it is an archive.

    A Word file is a .zip file: its parts are compressed, so a search in the bytes of the file
    itself finds nothing that they hold.
    """
    if not content.startswith(b"PK\x03\x04"):
        return content
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        names = archive.namelist()
        return b"\n".join([content, *(name.encode("utf-8") for name in names),
                           *(archive.read(name) for name in names)])  # fmt: skip


def _code_lines(path: Path) -> list[str]:
    """The lines of a shell script that are not comments."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [line for line in lines if not line.lstrip().startswith("#")]


def test_the_cloud_scripts_exist_and_the_example_holds_placeholders_only() -> None:
    if _in_image():
        # The image holds no infra/ folder: the scripts are run from a checkout only.
        assert not INFRA.exists()
        return
    for name in (*SCRIPTS, "env.example", "README.md"):
        assert (INFRA / name).is_file(), name
    example = _env_values(INFRA / "env.example")
    assert example["PROJECT_ID"] == "your-project-id"
    assert example["BUCKET"] == "your-bucket-name"
    assert example["OPERATOR_SERVICE_ACCOUNT"].endswith("@your-project-id.iam.gserviceaccount.com")
    assert example["GITHUB_REPOSITORY"] == "owner/repository"
    assert example["ALERT_EMAIL"] == "you@example.com"
    assert example["EXPERIMENT_BUCKET"] == "your-v2-bucket-name"
    # Every name a script needs is in the example, so a copy of it is a complete .env.
    needed: set[str] = set()
    for name in SCRIPTS:
        text = (INFRA / name).read_text(encoding="utf-8")
        needed |= set(re.findall(r'"\$\{([A-Z_]+):\?\}"', text))
    assert needed and needed <= set(example), sorted(needed - set(example))


def test_the_names_of_the_cloud_project_are_in_no_tracked_file() -> None:
    env_file = INFRA / ".env"
    if _in_image() or not env_file.is_file():
        # Inside an image and in CI there is no infra/.env (git ignores it), so there is
        # no private value to look for; the laptop, where the file exists, runs the check.
        assert not env_file.exists()
        return
    ignored = subprocess.run(
        ["git", "check-ignore", "--quiet", "infra/.env"], cwd=REPO, check=False
    )
    assert ignored.returncode == 0, "infra/.env must be ignored by git"
    listing = subprocess.run(
        ["git", "ls-files", "-z"], cwd=REPO, check=True, capture_output=True, text=True
    )
    private = _private_values(env_file)
    found: list[str] = []
    for name in listing.stdout.split("\0"):
        path = REPO / name
        if name == "" or not path.is_file():
            continue
        content = _with_parts(path.read_bytes())
        for value in private:
            if value.encode("utf-8") in content:
                # The value itself is not put into the message: a test log may be published.
                found.append(f"{name} holds a private value of infra/.env")
    assert found == []


def test_the_names_of_the_cloud_project_are_in_nothing_staged_for_a_commit(
    tmp_path: Path,
) -> None:
    """The index, which is what a commit records, holds no private value of infra/.env.

    The test above reads the files of the working tree. A file that was staged and then
    changed again is committed as it was staged, so the pre-commit hook (AGENTS.md §10)
    needs this search of the index too.
    """
    env_file = INFRA / ".env"
    if _in_image() or not env_file.is_file():
        # The same reason as the test above: there is no private value to look for.
        assert not env_file.exists()
        return
    # The values reach git through a file, never on the command line: a failed assertion
    # prints the command it ran, and a test log may be published.
    private = _private_values(env_file)
    patterns = tmp_path / "private_values.txt"
    patterns.write_text("\n".join(private) + "\n", encoding="utf-8")
    search = subprocess.run(
        ["git", "grep", "--cached", "--fixed-strings", "--files-with-matches", "-z"]
        + ["-f", str(patterns)],
        cwd=REPO,
        check=False,
        capture_output=True,
        text=True,
    )
    # git grep exits with 1 when nothing matches, 0 when something does, above 1 on an error.
    assert search.returncode in (0, 1), "git grep could not search the index"
    staged = [name for name in search.stdout.split("\0") if name != ""]
    # git grep does not look into the parts of a Word file.
    listing = subprocess.run(
        ["git", "ls-files", "-z", "--", "*.docx"],
        cwd=REPO, check=True, capture_output=True, text=True,
    )  # fmt: skip
    for name in filter(None, listing.stdout.split("\0")):
        blob = subprocess.run(
            ["git", "cat-file", "blob", f":{name}"], cwd=REPO, check=True, capture_output=True
        )
        content = _with_parts(blob.stdout)
        staged += [name for value in private if value.encode("utf-8") in content]
    found = [f"{name} holds a private value of infra/.env" for name in staged]
    assert found == []


def test_a_private_name_inside_a_word_file_would_be_found() -> None:
    file = io.BytesIO()
    with zipfile.ZipFile(file, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", "<w:t>a-private-name</w:t>" * 20)
    content = file.getvalue()
    assert b"a-private-name" not in content  # what the search of the file alone would say
    assert b"a-private-name" in _with_parts(content)
    assert _with_parts(b"any other file") == b"any other file"


def test_the_pre_commit_hook_runs_the_publication_rule_tests() -> None:
    # The one command that installs the hook (AGENTS.md §10); the Makefile is in an image too.
    makefile = (REPO / "Makefile").read_text(encoding="utf-8")
    assert "install-hooks:\n\tgit config core.hooksPath .githooks\n" in makefile
    if _in_image():
        # .githooks/ is not let into an image (.dockerignore is an allow-list), and an image
        # makes no commit: there is no hook to read there.
        assert not HOOK.parent.exists()
        return
    assert os.access(HOOK, os.X_OK), ".githooks/pre-commit must be executable"
    # git ignores a hook without the executable bit (it prints only a hint), and a clone
    # gets the mode git recorded: once the hook is tracked, its mode must be 100755.
    recorded = subprocess.run(
        ["git", "ls-files", "--stage", "--", ".githooks/pre-commit"],
        cwd=REPO,
        check=True,
        capture_output=True,
        text=True,
    )
    assert recorded.stdout == "" or recorded.stdout.startswith("100755 ")
    commands = [line for line in _code_lines(HOOK) if "pytest" in line]
    assert len(commands) == 1, "the hook runs the publication-rule tests in one command"
    for test_file in PUBLICATION_TESTS:
        assert (REPO / test_file).is_file(), test_file
        assert test_file in commands[0], test_file
    # A failure refuses the commit: the command is tested and the hook exits with 1.
    assert commands[0].lstrip().startswith("if ! uv run pytest ")
    assert "    exit 1" in _code_lines(HOOK)


def test_setup_grants_little_and_explains_every_grant() -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    script = INFRA / "setup.sh"
    code = "\n".join(_code_lines(script))
    for forbidden in (
        "roles/owner",
        "allUsers",
        "allAuthenticatedUsers",
        "keys create",
        "--impersonate-service-account",
    ):
        assert forbidden not in code, forbidden
    # The Editor role appears in two commands only: the one that reads whether the
    # Compute Engine default service account holds it, and the one that removes it.
    editor = [command for command in _commands(_code_lines(script)) if "roles/editor" in command]
    assert len(editor) == 2
    assert "gcloud projects get-iam-policy" in editor[0]
    assert "gcloud projects remove-iam-policy-binding" in editor[1]
    assert '--member "serviceAccount:${COMPUTE_DEFAULT_SA}" --role roles/editor' in editor[1]
    assert 'COMPUTE_DEFAULT_SA="${PROJECT_NUMBER}-compute@developer.gserviceaccount.com"' in code
    # Every command that adds a role binding comes right after a comment block that
    # starts with "# GRANT:" (what it allows) and says "WHY" (why it is needed).
    lines = script.read_text(encoding="utf-8").splitlines()
    grants = _grant_commands(lines)
    # 13 of M13; M14 adds 7: the service's runtime account (2), the operator (2: attach
    # that account, call the service) and the deployer (3: update the job and the
    # service, attach each of the two runtime accounts). v2-s1-m0 adds 7: the runtime
    # account of v2 jobs (2: objects of the v2 bucket, log entries) and the operator (5:
    # custom jobs, attach that account, objects of the v2 bucket, BigQuery jobs, the
    # tables of the one dataset, the last by a GRANT statement through dataset_role).
    # v2-s6-m0 proposes 8 (docs/mlops_v2.md §18): the pipeline account (3: its custom role,
    # attach the runtime account of v2 jobs, the pipeline root), the operator (3: its pipeline
    # role, attach the pipeline account, attach the service's account) and the runtime account
    # of v2's service (2: the stage-6 states, log entries). The trial's first run (2026-12-17)
    # adds 1: Vertex AI's service agent may create tokens for the pipeline account. v2-s6-m2
    # proposes 1 (2026-12-22): the folder names of the stage-6 states, to the service's account.
    assert len(grants) == 37
    for first_line in grants:
        block: list[str] = []
        above = first_line - 1
        while above >= 0 and lines[above].startswith("#"):
            block.insert(0, lines[above])
            above -= 1
        text = " ".join(block)
        assert "GRANT:" in text and "WHY" in text, f"setup.sh line {first_line + 1}"


def _commands(lines: list[str]) -> list[str]:
    """The commands of a script: a line, and the next lines while a line ends in a backslash."""
    commands: list[str] = []
    index = 0
    while index < len(lines):
        command = lines[index]
        while lines[index].endswith("\\") and index + 1 < len(lines):
            index += 1
            command += " " + lines[index]
        commands.append(command)
        index += 1
    return commands


def _grant_commands(lines: list[str]) -> list[int]:
    """Index of the first line of every top-level command of setup.sh that adds a role binding.

    A command starts at a line without indentation and goes on while lines end
    with a backslash. It is a grant if it calls one of the helpers `project_role`
    and `dataset_role` (a GRANT statement on the v2 dataset) or contains
    `add-iam-policy-binding`.
    """
    helpers = ("project_role ", "dataset_role ")
    grants: list[int] = []
    index = 0
    while index < len(lines):
        first = index
        command = lines[index]
        while lines[index].endswith("\\") and index + 1 < len(lines):
            index += 1
            command += " " + lines[index]
        index += 1
        top_level = lines[first].startswith((*helpers, "run gcloud ", "run bq "))
        calls_helper = lines[first].startswith(helpers)
        if top_level and (calls_helper or "add-iam-policy-binding" in command):
            grants.append(first)
    return grants


def test_teardown_never_deletes_the_bucket_or_the_dvc_data() -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    code = "\n".join(_code_lines(INFRA / "teardown.sh"))
    assert "buckets delete" not in code and "projects delete" not in code
    # Objects are removed only below the pipeline's own prefixes, and only when asked.
    removals = [line for line in code.splitlines() if "storage rm" in line]
    removal = 'attempt gcloud storage rm --recursive "gs://${BUCKET}/${prefix}/"'
    assert [line.strip() for line in removals] == [f'{removal} --project "$PROJECT_ID"']
    # The pipeline's own prefixes: inputs, state, calibration state, and the state of
    # the alert drills of M14.
    prefixes = (
        '"$INPUTS_PREFIX" "$STATE_PREFIX" "${STATE_PREFIX}-calibration" "${STATE_PREFIX}-drill"'
    )
    assert f"for prefix in {prefixes}; do" in code
    assert "dvc" not in "\n".join(line for line in code.splitlines() if "storage rm" in line)


def test_the_operator_script_runs_every_command_as_the_operator() -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    code = _code_lines(INFRA / "operate.sh")
    # gcloud is called in exactly one place: the function g, which impersonates.
    calls = [line.strip() for line in code if re.search(r"(^|\s)gcloud\s", line)]
    impersonating = 'gcloud --impersonate-service-account "$OPERATOR_SERVICE_ACCOUNT"'
    assert calls == [f'{impersonating} --project "$PROJECT_ID" "$@"']
    text = "\n".join(code)
    for forbidden in ("add-iam-policy-binding", "set-iam-policy", "services enable", "billing"):
        assert forbidden not in text, forbidden
    # The job has no automatic retry and the scheduler job is paused when it is created.
    assert "--max-retries 0" in text
    assert text.index("scheduler jobs create http") < text.index("scheduler jobs pause")


def test_the_image_workflow_has_least_permissions_pinned_actions_and_no_project_name() -> None:
    if _in_image():
        # .github/ is not in the image either.
        assert not WORKFLOW.exists()
        return
    text = WORKFLOW.read_text(encoding="utf-8")
    workflow = yaml.safe_load(text)
    # PyYAML reads the key "on" as the boolean True.
    triggers = workflow[True]
    assert triggers == {"push": {"tags": ["image-*"]}, "workflow_dispatch": None}
    assert workflow["permissions"] == {"contents": "read", "id-token": "write"}
    steps = workflow["jobs"]["image"]["steps"]
    actions = [step["uses"] for step in steps if "uses" in step]
    assert len(actions) == 4
    for action in actions:
        assert PINNED_ACTION.fullmatch(action), action
    # The names of the project come from secrets (masked in the public log), never from
    # repository variables (printed in the head of every step) or from the file.
    assert "${{ vars." not in text
    assert set(re.findall(r"secrets\.([A-Z_]+)", text)) == {
        "GCP_WORKLOAD_IDENTITY_PROVIDER",
        "GCP_DEPLOYER_SERVICE_ACCOUNT",
        "GCP_IMAGE_REPOSITORY",
    }
    code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    assert "gserviceaccount.com" not in code and "docker.pkg.dev" not in code
    assert "credentials_json" not in code
    # The build is the one of the CI workflow: same platform, same build argument.
    build = next(step for step in steps if step.get("id") == "build")["with"]
    ci = yaml.safe_load((WORKFLOW.parent / "ci.yml").read_text(encoding="utf-8"))
    ci_build = next(
        step for step in ci["jobs"]["image"]["steps"] if "build-push-action" in step.get("uses", "")
    )["with"]
    for key in ("context", "platforms", "build-args", "cache-from", "cache-to"):
        assert build[key] == ci_build[key], key
    assert build["push"] is True
    # v2-s1-m2: the GPU image is built in a job of its own from the same commit and lock,
    # with the same pinned actions; it differs only in its torch build (TORCH_EXTRA=gpu)
    # and is pushed under the image's name with "-gpu".
    gpu_steps = workflow["jobs"]["gpu-image"]["steps"]
    assert [step["uses"] for step in gpu_steps if "uses" in step] == actions
    gpu_build = next(step for step in gpu_steps if step.get("id") == "build")["with"]
    assert (gpu_build["context"], gpu_build["platforms"]) == (build["context"], build["platforms"])
    assert gpu_build["build-args"].split() == [*build["build-args"].split(), "TORCH_EXTRA=gpu"]
    assert gpu_build["tags"].startswith("${{ secrets.GCP_IMAGE_REPOSITORY }}-gpu:")
    assert gpu_build["push"] is True and "cache-to" not in gpu_build


# ---------------------------------------------------------------- M14


def test_the_service_is_private_scales_to_zero_and_reads_the_state_only() -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    text = "\n".join(_code_lines(INFRA / "operate.sh"))
    flags = text[text.index("service_flags() {") : text.index("service_url() {")]
    assert "--no-allow-unauthenticated" in flags and "--allow-unauthenticated" not in text
    assert "--min-instances 0" in flags and '--max-instances "$SERVICE_MAX_INSTANCES"' in flags
    assert re.search(r"^SERVICE_MAX_INSTANCES=[1-3]$", text, flags=re.MULTILINE)
    # ONE volume: the state prefix, read-only ("true" is the read-only argument).
    assert flags.count("--add-volume ") == 1
    assert '--add-volume "$(volume state "$STATE_PREFIX" true)"' in flags
    assert '--service-account "$SERVICE_RUNTIME_SA"' in flags
    # The runtime account of the service can only read objects and write logs.
    setup = "\n".join(_code_lines(INFRA / "setup.sh"))
    service_roles = re.findall(
        r'"serviceAccount:\$\{SERVICE_RUNTIME_SA\}"\s+(?:--role )?(roles/[\w.]+)', setup
    )
    assert sorted(service_roles) == ["roles/logging.logWriter", "roles/storage.objectViewer"]
    # A rollback and a backfill run as executions of the job, through `execute`
    # (one execution at a time).
    assert 'exec bash "$0" execute scripts/m14_rollback.py --to "$target"' in text
    assert 'exec bash "$0" execute scripts/m14_serving_set.py --anchor "$anchor"' in text


def test_setup_has_one_alert_policy_for_each_kind_of_alert_line() -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    text = (INFRA / "setup.sh").read_text(encoding="utf-8")
    kinds = re.findall(r"^log_alert_policy (\w+) ", text, flags=re.MULTILINE)
    assert sorted(kinds) == sorted(ALERT_KINDS)
    # The policies match the fixed field of the lines, and nothing else of them.
    assert f"'jsonPayload.{ALERT_FIELD}=\"' + kind + '\"'" in text
    # One more policy: a failed execution of the job (a metric, not a log line).
    assert 'metric.type = "run.googleapis.com/job/completed_execution_count"' in text
    assert 'metric.labels.result = "failed"' in text
    # One failed execution opens an incident at once: no waiting time. The API refuses
    # `evaluationMissingData` on a condition whose duration is zero, so it is not set.
    assert '"duration": "0s"' in text and "evaluationMissingData" not in text
    # One email channel, from ALERT_EMAIL; no other kind of channel.
    assert text.count('"type": "email"') == 1 and '"$ALERT_EMAIL"' in text
    # teardown removes the policies and the channel again.
    teardown = (INFRA / "teardown.sh").read_text(encoding="utf-8")
    assert "monitoring policies delete" in teardown and "monitoring_api DELETE" in teardown
    assert 'ALERT_POLICY_PREFIX="hmrec: "' in text and 'ALERT_POLICY_PREFIX="hmrec: "' in teardown


# The policies as the script builds them: its own text runs with a stand-in for `alert_policy`
# (which would call gcloud), so what is checked is the file each policy is made from.
POLICY_STAND_INS = """
set -euo pipefail
ALERT_POLICY_PREFIX="hmrec: " CHANNEL=made-up-channel POLICY_DIR="$WORK"
alert_policy() { printf '%s\\t%s\\n' "$1" "$(basename "$2" .json)"; }
"""
# What the user's first run of 2026-12-23 sent for the four policies it created: written by the
# script of commit e9c775d, the one that ran, with the stand-in's channel for the private one.
FIRST_RUN_POLICIES = REPO / "tests" / "fixtures" / "alert_policies"


def _built_policies(folder: Path) -> dict[str, str]:
    """Build every alert policy's file into `folder`, sending nothing: file name -> policy name."""
    text = (INFRA / "setup.sh").read_text(encoding="utf-8")
    block = text[text.index("log_alert_policy() {") : text.index('rm -r "$POLICY_DIR"')]
    built = subprocess.run(
        ["bash", "-c", POLICY_STAND_INS + block], capture_output=True, text=True, check=False,
        env={**os.environ, "WORK": str(folder)},
    )  # fmt: skip
    assert built.returncode == 0, built.stderr
    return dict(line.split("\t")[::-1] for line in built.stdout.splitlines())


def test_both_names_of_every_alert_policy_have_at_most_100_characters(tmp_path: Path) -> None:
    # Cloud Monitoring refused a condition's name of 116 characters on 2026-12-23.
    if _in_image():
        assert not INFRA.exists()
        return
    names = _built_policies(tmp_path)
    assert sorted(names) == sorted(
        (*ALERT_KINDS, "failed_execution", *TICK_ALERT_KINDS, "failed_run")
    )
    text = (INFRA / "setup.sh").read_text(encoding="utf-8")
    assert f"alert policies exist ({len(names)} expected)" in text
    for kind, name in names.items():
        policy = json.loads((tmp_path / f"{kind}.json").read_text(encoding="utf-8"))
        (condition,) = policy["conditions"]
        assert policy["displayName"] == name and 0 < len(name) <= 100, name
        assert 0 < len(condition["displayName"]) <= 100, condition["displayName"]


def test_the_policies_the_first_run_created_are_still_built_as_they_were_sent(
    tmp_path: Path,
) -> None:
    # A policy that exists is left as it is, so the script has to go on describing these four.
    if _in_image():
        assert not INFRA.exists()
        return
    _built_policies(tmp_path)
    sent = sorted(path.name for path in FIRST_RUN_POLICIES.iterdir())
    assert sent == sorted(f"{kind}.json" for kind in TICK_ALERT_KINDS)
    for name in sent:
        assert (tmp_path / name).read_bytes() == (FIRST_RUN_POLICIES / name).read_bytes(), name


@pytest.mark.parametrize(
    ("policy", "condition", "stops"),
    [(100, 100, ""), (101, 20, "policy"), (20, 101, "condition")],
)
def test_the_script_stops_before_any_call_when_a_name_is_too_long(
    tmp_path: Path, policy: int, condition: int, stops: str
) -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    text = (INFRA / "setup.sh").read_text(encoding="utf-8")
    block = text[text.index("ALERT_NAME_LIMIT=") : text.index("# A policy that opens an incident")]
    names = {"displayName": "p" * policy, "conditions": [{"displayName": "c" * condition}]}
    (tmp_path / "policy.json").write_text(json.dumps(names), encoding="utf-8")
    program = (
        'set -euo pipefail\nPROJECT_ID=made-up\nrun() { "$@"; }\n'
        'gcloud() { echo "$3" >> "$WORK/calls"; }\n'
        f'{block}\nalert_policy {"p" * policy} "$WORK/policy.json"\necho went on\n'
    )
    done = subprocess.run(
        ["bash", "-c", program], capture_output=True, text=True, check=False,
        env={**os.environ, "WORK": str(tmp_path)},
    )  # fmt: skip
    if not stops:
        # Not over the limit: the policy is looked for, not found, and created.
        assert done.returncode == 0 and done.stdout.endswith("went on\n"), done.stderr
        assert (tmp_path / "calls").read_text(encoding="utf-8").split() == ["list", "create"]
        return
    assert done.returncode == 1 and not (tmp_path / "calls").exists()
    assert f"the name of the {stops} has 101 characters, and at most 100 are taken" in done.stdout
    assert "nothing was sent" in done.stdout and "went on" not in done.stdout


def test_setup_has_a_policy_for_each_kind_of_v2s_tick_and_one_for_a_failed_run(
    tmp_path: Path,
) -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    text = (INFRA / "setup.sh").read_text(encoding="utf-8")
    built = _built_policies(tmp_path)
    names = {kind: built[kind] for kind in (*TICK_ALERT_KINDS, "failed_run")}
    # Every display name is new and starts with the prefix teardown.sh looks for.
    old_titles = re.findall(r'^log_alert_policy \w+ "([^"]+)"', text, flags=re.MULTILINE)
    assert all(name.startswith("hmrec: ") for name in names.values())
    assert not set(names.values()) & {f"hmrec: {title}" for title in old_titles}
    design = (REPO / "docs" / "v2" / "mlops_v2.md").read_text(encoding="utf-8")
    assert re.search(r"^### 12\.7 The runbook", design, flags=re.MULTILINE)
    for kind, name in names.items():
        policy = json.loads((tmp_path / f"{kind}.json").read_text(encoding="utf-8"))
        assert policy["displayName"] == name and policy["notificationChannels"] == [
            "made-up-channel"
        ]
        # The form of the older log policies: one condition, 5 minutes, closed after 30 minutes.
        assert policy["alertStrategy"] == {
            "notificationRateLimit": {"period": "300s"},
            "autoClose": "1800s",
        }
        (condition,) = policy["conditions"]
        matched = condition["conditionMatchedLog"]
        content = policy["documentation"]["content"]
        assert "docs/mlops_v2.md of the repository, section 12.7" in content
        assert "${log.extracted_label.run}" in content and "${log.extracted_label.note}" in content
        assert len(content) < 8192  # Cloud Monitoring's limit
        assert matched["labelExtractors"]["note"] == "EXTRACT(jsonPayload.note)"
        if kind == "failed_run":
            # The run's own last entry, by its state: a failed task's entry has no such state.
            assert matched["filter"] == (
                'resource.type="aiplatform.googleapis.com/PipelineJob" AND '
                'jsonPayload.state="PIPELINE_STATE_FAILED"'
            )
            assert (
                matched["labelExtractors"]["run"] == "EXTRACT(jsonPayload.pipelineJobDisplayName)"
            )
        else:
            assert matched["filter"] == f'jsonPayload.{ALERT_FIELD}="{kind}"'
            assert matched["labelExtractors"]["run"] == "EXTRACT(jsonPayload.run)"
    # teardown removes the services of v2 too (its policies go by the prefix, tested above).
    teardown = (INFRA / "teardown.sh").read_text(encoding="utf-8")
    assert '"${SERVICE_NAME}-v2" "${SERVICE_NAME}-v2-drill"' in teardown


def test_the_deploy_workflow_has_least_permissions_pinned_actions_and_no_project_name() -> None:
    if _in_image():
        assert not DEPLOY_WORKFLOW.exists()
        return
    text = DEPLOY_WORKFLOW.read_text(encoding="utf-8")
    workflow = yaml.safe_load(text)
    assert workflow[True] == {"push": {"tags": ["deploy-*", "v*"]}, "workflow_dispatch": None}
    assert workflow["permissions"] == {"contents": "read", "id-token": "write"}
    steps = workflow["jobs"]["deploy"]["steps"]
    actions = [step["uses"] for step in steps if "uses" in step]
    assert len(actions) == 6
    for action in actions:
        assert PINNED_ACTION.fullmatch(action), action
    # Only the actions the image workflow already uses, at the same commits.
    image_text = WORKFLOW.read_text(encoding="utf-8")
    assert set(actions) == set(re.findall(r"uses: (\S+)", image_text))
    # The names of the project come from the same three secrets; M14 adds none.
    assert "${{ vars." not in text
    assert set(re.findall(r"secrets\.([A-Z_]+)", text)) == PROJECT_SECRETS
    code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    assert "gserviceaccount.com" not in code and "credentials_json" not in code
    assert "docker.pkg.dev" not in code.replace("%-docker.pkg.dev}", "")
    # The names of the job and the service are the ones of infra/env.example.
    example = _env_values(INFRA / "env.example")
    assert workflow["env"] == {
        "JOB_NAME": example["JOB_NAME"],
        "SERVICE_NAME": example["SERVICE_NAME"],
    }
    # The pipeline image is built as CI builds it; the service image from its own file.
    ci = yaml.safe_load((WORKFLOW.parent / "ci.yml").read_text(encoding="utf-8"))
    ci_build = next(
        step for step in ci["jobs"]["image"]["steps"] if "build-push-action" in step.get("uses", "")
    )["with"]
    pipeline = next(step for step in steps if step.get("id") == "pipeline")["with"]
    for key in ("context", "platforms", "build-args", "cache-from", "cache-to"):
        assert pipeline[key] == ci_build[key], key
    serving = next(step for step in steps if step.get("id") == "serving")["with"]
    assert serving["file"] == "Dockerfile.serving" and serving["platforms"] == "linux/amd64"
    assert serving["build-args"] == pipeline["build-args"]
    assert pipeline["push"] is True and serving["push"] is True
    assert pipeline["provenance"] is False and serving["provenance"] is False
    # Deployed from DIGESTS, never from a tag; the job also gets the digest it records.
    deploy = steps[-1]["run"]
    assert '--image "${IMAGE_REPOSITORY}@${PIPELINE_DIGEST}"' in deploy
    assert '--update-env-vars "HMREC_IMAGE_DIGEST=${PIPELINE_DIGEST}"' in deploy
    assert '--image "${IMAGE_REPOSITORY}-serving@${SERVING_DIGEST}"' in deploy
    # It changes images only: nothing public, no account, no mount, no traffic rule.
    for forbidden in ("allow-unauthenticated", "add-iam-policy-binding", "--add-volume", "deploy "):
        assert forbidden not in deploy, forbidden


def test_the_service_image_is_pinned_like_the_pipeline_image_and_holds_only_the_service() -> None:
    dockerfile = REPO / "Dockerfile.serving"
    if _in_image():
        # Neither Dockerfile is copied into an image.
        assert not dockerfile.exists() and not (REPO / "Dockerfile").exists()
        return
    text = dockerfile.read_text(encoding="utf-8")
    pipeline_text = (REPO / "Dockerfile").read_text(encoding="utf-8")
    from_lines = [line for line in text.splitlines() if line.startswith("FROM ")]
    assert from_lines == [line for line in pipeline_text.splitlines() if line.startswith("FROM ")]
    assert all("@sha256:" in line for line in from_lines) and len(from_lines) == 2
    code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    # Only the dependency group of the service; the project (torch, LightGBM) is not installed.
    assert "uv sync --frozen --no-install-project --only-group serving" in code
    assert code.count("uv sync") == 1 and "apt-get" not in code
    # The commit is required and carried; the process is not root; no access log.
    assert 'HMREC_IMAGE_GIT_COMMIT="${GIT_COMMIT}"' in code and "USER hmrec" in code
    assert '"--no-access-log"' in code
    # The build context is an allow-list of its own.
    ignore = (REPO / "Dockerfile.serving.dockerignore").read_text(encoding="utf-8")
    rules = [line for line in ignore.splitlines() if line and not line.startswith("#")]
    assert rules[0] == "*"
    let_in = sorted(line[1:] for line in rules if line.startswith("!"))
    assert let_in == [
        "pyproject.toml",
        "src/",
        "src/hmrec/",
        "src/hmrec/__init__.py",
        "src/hmrec/serving/",
        "src/hmrec/serving_set.py",
        "src/hmrec/structured_logs.py",
        "uv.lock",
    ]


# ---------------------------------------------------------------- v2 (v2-s1-m0)


def _v2_commands(text: str) -> str:
    """The v2 commands of operate.sh (from v2-copy-inputs to the command after them)."""
    return text[text.index("  v2-copy-inputs)") : text.index("  status)")]


def test_the_runtime_account_of_v2_jobs_reaches_the_v2_bucket_only() -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    setup = "\n".join(_code_lines(INFRA / "setup.sh"))
    v2_roles = re.findall(
        r'"serviceAccount:\$\{V2_RUNTIME_SA\}"\s+(?:--role )?(roles/[\w.]+)', setup
    )
    assert sorted(v2_roles) == ["roles/logging.logWriter", "roles/storage.objectUser"]
    # Its one bucket binding is on the v2 bucket, never on the bucket of stage 3.
    commands = re.findall(r"buckets add-iam-policy-binding \"gs://\$\{(\w+)\}\"", setup)
    # The runtime account and the operator (v2-s1-m0); the pipeline account and the service's
    # account, each with an IAM condition (v2-s6-m0, see the test of stage 6 below); the
    # service's account a second time, for the folder names (v2-s6-m2).
    assert commands.count("EXPERIMENT_BUCKET") == 5
    stage3 = setup.split('"gs://${BUCKET}"')
    assert all("V2_RUNTIME_SA" not in part[:300] for part in stage3[1:])
    # The operator's custom role holds the four permissions on custom jobs, nothing else.
    permissions = re.search(
        r"--permissions (\S+)", setup[setup.index('V2_JOB_OPERATOR_ROLE" --project') :]
    )
    assert permissions is not None
    assert permissions.group(1).split(",") == [
        "aiplatform.customJobs.create",
        "aiplatform.customJobs.get",
        "aiplatform.customJobs.list",
        "aiplatform.customJobs.cancel",
    ]
    # The bucket of v2 is private.
    assert "--uniform-bucket-level-access --public-access-prevention" in setup
    # The operator's role on the one dataset is given by a GRANT statement in the
    # dataset's location (`bq add-iam-policy-binding --dataset` needs allowlisting), and
    # only when the dataset's access list does not hold it yet (setup.sh is run again).
    assert "add-iam-policy-binding --dataset" not in setup
    assert 'dataset_role "$OPERATOR" roles/bigquery.dataEditor' in setup
    body = setup[setup.index("dataset_role() {") :]
    body = body[: body.index("\n}\n")]
    assert 'if [ "$(dataset_holds "$member" "$role")" = yes ]; then' in body
    assert 'run bq --project_id "$PROJECT_ID" --location "$REGION" query' in body
    grant = 'GRANT \\`${role}\\` ON SCHEMA \\`${PROJECT_ID}\\`.${BQ_DATASET} TO \\"${member}\\"'
    assert grant in body


def test_every_v2_job_runs_as_its_runtime_account_with_a_limit_and_no_retry() -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    v2 = _v2_commands("\n".join(_code_lines(INFRA / "operate.sh")))
    creates = [line for line in v2.splitlines() if "custom-jobs create" in line]
    assert len(creates) == 1
    assert '--service-account "$V2_RUNTIME_SA"' in v2 and '"serviceAccount": account' in v2
    assert '"timeout": seconds + "s"' in v2 and "V2_MAX_TIMEOUT_MINUTES" in v2
    assert '"disableRetries": True' in v2 and '"restartJobOnWorkerRestart": False' in v2
    assert '"strategy": "STANDARD"' in v2 and "SPOT" not in v2.upper().replace("STANDARD", "")
    assert '--labels "milestone=${milestone},' in v2


def test_no_v2_command_writes_to_the_bucket_of_stage_3_and_only_scratch_is_deleted() -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    text = "\n".join(_code_lines(INFRA / "operate.sh"))
    v2 = _v2_commands(text)
    # The stage-3 bucket appears once in the v2 commands: as the SOURCE of the one copy.
    assert v2.count("gs://${BUCKET}") == 1
    assert 'g storage rsync --recursive "gs://${BUCKET}/${INPUTS_PREFIX}" \\' in v2
    assert "delete-unmatched" not in v2
    # The deletions of operate.sh: two of stage 3 (one object of a drill state, and the
    # calibration or drill prefix) and one of v2 (one state under scratch/).
    removals = [line.strip() for line in text.splitlines() if "storage rm" in line]
    assert removals == [
        'g storage rm "gs://${BUCKET}/${DRILL_PREFIX}/${target}"',
        'g storage rm --recursive "gs://${BUCKET}/${prefix}/"',
        'g storage rm --recursive "gs://${EXPERIMENT_BUCKET}/${V2_SCRATCH_FOLDER}/${name}/"',
    ]
    # The folders of the v2 bucket are the state folders the code accepts.
    folders = load_v2_runtime_config(REPO / "configs" / "v2" / "runtime.yaml").state_folders
    states = re.search(r"^V2_STATES_FOLDER=(\w+)$", text, flags=re.MULTILINE)
    scratch = re.search(r"^V2_SCRATCH_FOLDER=(\w+)$", text, flags=re.MULTILINE)
    assert states is not None and scratch is not None
    assert (states.group(1), scratch.group(1)) == folders


def test_stage_6_grants_stay_within_the_pipeline_root_and_the_stage_6_states() -> None:
    """The proposal of v2-s6-m0 (docs/mlops_v2.md §18): least privilege for stage 6."""
    if _in_image():
        assert not INFRA.exists()
        return
    setup = "\n".join(_code_lines(INFRA / "setup.sh"))
    section = setup[setup.index('section "11. v2, stage 6') : setup.index('section "Done"')]
    # The pipeline account's custom role: custom jobs and the run's metadata, nothing else.
    runner = re.search(
        r"--permissions (\S+)", setup[setup.index('V2_PIPELINE_RUNNER_ROLE" --project') :]
    )
    assert runner is not None
    runner_permissions = runner.group(1).split(",")
    assert {permission.split(".")[1] for permission in runner_permissions} == {
        "customJobs",
        "metadataStores",
        "artifacts",
        "contexts",
        "executions",
    }
    assert all(permission.startswith("aiplatform.") for permission in runner_permissions)
    assert not any(permission.endswith(".delete") for permission in runner_permissions)
    # The operator's pipeline role: pipeline runs, schedules and reading the metadata store.
    operator = re.search(
        r"--permissions (\S+)", setup[setup.index('V2_PIPELINE_OPERATOR_ROLE" --project') :]
    )
    assert operator is not None
    assert {permission.split(".")[1] for permission in operator.group(1).split(",")} == {
        "pipelineJobs",
        "schedules",
        "metadataStores",
    }
    # The two new accounts reach the v2 bucket only through conditions on a prefix: the pipeline
    # account's one, and the service account's two (the objects of the stage-6 states, and, from
    # v2-s6-m2, their folder names, which the mount of one folder asks for).
    assert section.count("--condition-from-file") == 3
    assert 'folders/${V2_STAGE6_STATES_PREFIX}")' in section
    assert 'objects/${V2_PIPELINES_FOLDER}/")' in section
    assert 'objects/${V2_STAGE6_STATES_PREFIX}")' in section
    assert "V2_PIPELINES_FOLDER=pipelines" in setup
    assert "V2_STAGE6_STATES_PREFIX=states/s6" in setup
    assert '--member "serviceAccount:${V2_SERVICE_RUNTIME_SA}" \\' in section
    assert "--role roles/storage.objectViewer --condition-from-file" in section
    # Vertex AI's service agent may create tokens for the pipeline account, on that account
    # only (the trial's first run was refused without it): one grant, on one account.
    agent = '"serviceAccount:service-${PROJECT_NUMBER}@gcp-sa-aiplatform.iam.gserviceaccount.com"'
    assert section.count(agent) == 1
    agent_grant = section[: section.index(agent)].rsplit("run gcloud", 1)[1]
    assert agent_grant.startswith(' iam service-accounts add-iam-policy-binding "$V2_PIPELINE_SA"')
    assert section.count("roles/iam.serviceAccountTokenCreator") == 1
    # No new API, no predefined Vertex AI role, nothing on the bucket of stage 3.
    for forbidden in ("services enable", "roles/aiplatform.", '"gs://${BUCKET}"'):
        assert forbidden not in section, forbidden
    # teardown removes what the section adds.
    teardown = "\n".join(_code_lines(INFRA / "teardown.sh"))
    for removed in (
        'iam service-accounts delete "$V2_PIPELINE_SA"',
        'iam service-accounts delete "$V2_SERVICE_RUNTIME_SA"',
        'iam roles delete "$V2_PIPELINE_RUNNER_ROLE"',
        'iam roles delete "$V2_PIPELINE_OPERATOR_ROLE"',
    ):
        assert removed in teardown, removed


def test_teardown_keeps_the_v2_bucket_and_its_objects() -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    code = "\n".join(_code_lines(INFRA / "teardown.sh"))
    assert "EXPERIMENT_BUCKET" not in "\n".join(
        line for line in code.splitlines() if "storage rm" in line or "buckets delete" in line
    )
    # It removes what setup.sh added for v2.
    for removed in (
        "custom-jobs cancel",
        'rm -r -f --dataset "${PROJECT_ID}:${BQ_DATASET}"',
        'iam service-accounts delete "$V2_RUNTIME_SA"',
        'iam roles delete "$V2_JOB_OPERATOR_ROLE"',
    ):
        assert removed in code, removed


def test_the_uploads_of_v2_add_their_inputs_below_their_own_folders() -> None:
    # v2-s1-m1: the R6 chain models of the D weeks go to inputs/v1_r6_chain/
    # (hmrec.recall_diagnosis.r6_models); v2-s2-m0: the departments table goes to
    # inputs/v2_article_departments/ (hmrec.recall_v2.inputs). Each upload checks the local
    # file against its manifest first and never replaces an object; nothing else below
    # inputs/ is written, and the check of the copy of v2-s1-m0 lists its own folders only.
    if _in_image():
        assert not INFRA.exists()
        return
    code = "\n".join(_code_lines(INFRA / "operate.sh"))
    v2 = _v2_commands(code)
    # The drill commands of v2-s6-m4 write below their own prefix, once (test_drills_commands.py):
    # their two writes go through v2_write_once, which creates an object and never replaces one, and
    # nothing else uses it. Their one other copy reads small files of a state (v2-drill-fetch).
    drills = v2[v2.index("  v2-drill-copy)") : v2.index("  v2-state-times)")]
    assert drills.count("v2_write_once ") == code.count("v2_write_once ") == 2
    helper = code[code.index("v2_write_once() {") :]
    helper = helper[: helper.index("\n}\n")]
    assert helper.count("storage") == helper.count("storage cp --if-generation-match=0 ") == 1
    assert drills.count("storage cp") == 1 and "--if-generation-match" not in drills
    v2 = v2.replace(drills, "")
    copies = [line.strip() for line in v2.splitlines() if "storage cp" in line]
    uploads = [line for line in copies if line.split()[-1].startswith('"gs://')]
    assert (
        uploads
        == [
            'g storage cp --no-clobber "$file" "gs://${EXPERIMENT_BUCKET}/${V2_INPUTS_FOLDER}/${key}"'
        ]
        * 2
    )
    # The one other copy is v2-s5-m2's download of a Kaggle file to a folder outside the
    # repository (the user's decision of 2026-12-15): it writes nothing to the bucket.
    assert [line for line in copies if line not in uploads] == [
        'g storage cp --no-clobber "gs://${EXPERIMENT_BUCKET}/${V2_STATES_FOLDER}/s5m2-kaggle/'
        'submission/${file}" "${folder}/${file}"',
    ]
    # The other download, a release's serving form of a stage-6 state (v2-s6-m2, for the service's
    # check), is a helper that runs with a time limit (v2-s6-m3); also OUTSIDE the repository.
    assert "\n".join(
        [
            "v2_copy_serving_form() {",
            '  g storage cp --no-clobber "${1}/*" "${2}/" 2>&1 |',
        ]
    ) in code  # fmt: skip
    serving = v2[v2.index("  v2-download-serving)") : v2.index("  v2-download-submission)")]
    assert (
        "'^states/s6[a-z0-9-]*$'" in serving
        and '"refused: ${folder} is inside the repository"' in serving
    )
    assert 'v2_read_again v2_limited "$V2_DOWNLOAD_LIMIT_SECONDS" v2_copy_serving_form' in serving
    chain = v2[v2.index("  v2-upload-r6-chain)") : v2.index("  v2-list-r6-chain)")]
    assert '"${V2_R6_CHAIN_FOLDER}"/*.pt) ;;' in chain
    assert "scripts/v2_r6_chain.py sources" in chain and 'bash "$0" v2-check-r6-chain' in chain
    departments = v2[v2.index("  v2-upload-departments)") : v2.index("  v2-list-departments)")]
    assert '"${V2_DEPARTMENTS_FOLDER}"/*.parquet) ;;' in departments
    assert "scripts/v2_departments.py sources" in departments
    assert 'bash "$0" v2-check-departments' in departments
    for variable, expected in (
        ("V2_R6_CHAIN_FOLDER", CHAIN_INPUTS_PREFIX),
        ("V2_DEPARTMENTS_FOLDER", DEPARTMENTS_FOLDER),
    ):
        folder = re.search(rf"^{variable}=(\w+)$", code, flags=re.MULTILINE)
        assert folder is not None and folder.group(1) == expected, variable
    listing = v2[v2.index("  v2-list-inputs)") : v2.index("  v2-check-inputs)")]
    assert "for folder in data artifacts; do" in listing


def test_a_state_is_copied_only_into_a_new_state_root_and_then_checked() -> None:
    # v2-s1-m1: the state of the v1 baseline after tick V4 is kept as a copy for the final
    # test (docs/proposal.md §5.1). The copy goes bucket to bucket into a NEW folder below
    # states/ (a target with any object is refused, no object is replaced), and is then
    # compared with its source and recorded (scripts/v2_state_copy.py).
    if _in_image():
        assert not INFRA.exists()
        return
    v2 = _v2_commands("\n".join(_code_lines(INFRA / "operate.sh")))
    syncs = [line.strip() for line in v2.splitlines() if "storage rsync" in line]
    # The copy of the inputs (v2-s1-m0), the copy of a state, the copy of a drill (v2-s6-m4,
    # test_drills_commands.py), and the download of a state's small records to the laptop
    # (v2-download-records).
    assert syncs == [
        'g storage rsync --recursive "gs://${BUCKET}/${INPUTS_PREFIX}" \\',
        "g storage rsync --recursive --no-clobber \\",
        'v2_read_again v2_limited "$V2_COPY_LIMIT_SECONDS" g storage rsync "${flags[@]}" '
        '"$from" "$to"',
        "g storage rsync --recursive \\",
    ]
    # The script's functions, above its commands, hold one: a drill's dry run, which copies nothing.
    code = "\n".join(_code_lines(INFRA / "operate.sh"))
    functions = code[: code.index('case "$command" in')]
    (dry_run,) = [line for line in functions.splitlines() if "storage rsync" in line]
    assert "--dry-run" in dry_run and dry_run in _function("v2_dry_run_once")
    copy = v2[v2.index("  v2-copy-state)") : v2.index("  v2-check-state-copy)")]
    assert 'require_v2_state "${V2_STATES_FOLDER}/${source_name}"' in copy
    assert 'require_v2_state "${V2_STATES_FOLDER}/${target_name}"' in copy
    assert '"gs://${EXPERIMENT_BUCKET}/${V2_STATES_FOLDER}/${target_name}"' in copy
    assert 'if [ -n "$target_objects" ]; then' in copy
    assert copy.index('if [ -n "$target_objects" ]; then') < copy.index("storage rsync")
    assert 'bash "$0" v2-check-state-copy "$source_name" "$target_name" "$records"' in copy
    check = v2[v2.index("  v2-check-state-copy)") : v2.index("  v2-verify-state)")]
    assert "scripts/v2_state_copy.py check" in check
    verify = v2[v2.index("  v2-verify-state)") : v2.index("  v2-submit)")]
    assert "scripts/v2_state_copy.py verify" in verify


def test_the_records_download_never_takes_the_kaggle_files() -> None:
    # v2-s5-m2: the two Kaggle files are CSVs in the state's folder submission/, and the
    # download of a state's records takes every CSV. The user's rule is that the two files never
    # enter the repository, and the download writes into its artifacts/, so it excludes that folder.
    if _in_image():
        assert not INFRA.exists()
        return
    v2 = _v2_commands("\n".join(_code_lines(INFRA / "operate.sh")))
    download = v2[v2.index("  v2-download-records)") : v2.index("  v2-download-submission)")]
    exclude = next(line for line in download.splitlines() if "--exclude" in line)
    assert "|^submission/.*'" in exclude


def test_the_kaggle_files_are_downloaded_only_outside_the_repository() -> None:
    # v2-s5-m2: the user's decision of 2026-12-15 lets the agent download and submit the two
    # Kaggle files, and the user's rule is that they never enter the repository
    # (docs/decisions.md). The one command that downloads them names only the two files of m2's
    # state, refuses a folder inside the repository and never replaces a file.
    if _in_image():
        assert not INFRA.exists()
        return
    v2 = _v2_commands("\n".join(_code_lines(INFRA / "operate.sh")))
    download = v2[v2.index("  v2-download-submission)") : v2.index("  v2-delete-scratch)")]
    assert "blend | lightgbm) ;;" in download
    assert '"${2#/}" = "$2"' in download
    assert 'folder="$(cd "$2" && pwd -P)"' in download
    assert '"${repository}/"*)' in download
    assert 'if [ -e "${folder}/${file}" ]; then' in download
    assert "g storage cp --no-clobber" in download
    assert "/s5m2-kaggle/submission/${file}" in download
    # No other command names a file of that folder.
    assert "submission/${file}" not in v2.replace(download, "")


def _submit_spec(arguments: list[str]) -> dict:
    """Run the program of v2-submit that writes a job's spec, with these arguments."""
    code = "\n".join(_code_lines(INFRA / "operate.sh"))
    submit = code[code.index("  v2-submit)") : code.index("  v2-describe)")]
    start = submit.index("python3 -c 'import json, sys") + len("python3 -c '")
    program = submit[start : submit.index("print(json.dumps(spec, indent=2))'", start)]
    program += "print(json.dumps(spec, indent=2))"
    result = subprocess.run(
        [sys.executable, "-c", program, *arguments], capture_output=True, text=True, check=True
    )
    return json.loads(result.stdout)


def test_a_gpu_job_runs_the_gpu_image_with_its_accelerator_and_the_cuda_device() -> None:
    # v2-s1-m2: a machine type with an accelerator (configs/v2/runtime.yaml) gets it in its
    # machine spec, runs <image>-gpu@<digest>, and sets HMREC_V2_DEVICE=cuda, the
    # workspace setting of cuBLAS and the host driver's folders and variables; a CPU
    # machine type gets none of them. Every job gets its own key (hmrec.job_once).
    if _in_image():
        assert not INFRA.exists()
        return
    common = ["16", "3600", "runtime@example", "/gcs/b/inputs", "/gcs/b/scratch/x", "sha256:0"]
    key = "s1m2-x-20261203t000000z-0a1b2c3d"
    cpu = _submit_spec(
        ["repo/image@sha256:0", "c4-highcpu-16", *common, "none", "0", key, "none", "v2-s5-m0", ""]
        + ["python", "a.py"]
    )
    pool = cpu["workerPoolSpecs"][0]
    assert pool["machineSpec"] == {"machineType": "c4-highcpu-16"}
    assert pool["containerSpec"]["command"] == ["python"]
    assert pool["containerSpec"]["args"] == ["a.py"]
    cpu_environment = {item["name"]: item["value"] for item in pool["containerSpec"]["env"]}
    assert cpu_environment["HMREC_V2_JOB_KEY"] == key
    # v2-s5-m0: every job carries its milestone (the gate of stage 5's evaluation reads it).
    assert cpu_environment["HMREC_V2_MILESTONE"] == "v2-s5-m0"
    # v2-s6-m4: only a job on a drill state has the note of a drill's alert lines.
    assert "HMREC_ALERT_NOTE" not in cpu_environment
    drill = _submit_spec(
        ["repo/image@sha256:0", "c4-highcpu-16", *common, "none", "0", key, "none", "v2-s6-m4"]
        + ["provoked on purpose", "python", "a.py"]
    )
    environment = {item["name"]: item["value"]
                   for item in drill["workerPoolSpecs"][0]["containerSpec"]["env"]}  # fmt: skip
    assert environment == {**cpu_environment, "HMREC_V2_MILESTONE": "v2-s6-m4",
                           "HMREC_ALERT_NOTE": "provoked on purpose"}  # fmt: skip
    gpu_only = (
        "HMREC_V2_DEVICE",
        "CUBLAS_WORKSPACE_CONFIG",
        "LD_LIBRARY_PATH",
        "NVIDIA_VISIBLE_DEVICES",
        "NVIDIA_DRIVER_CAPABILITIES",
    )
    assert not any(name in cpu_environment for name in gpu_only)
    gpu = _submit_spec(
        [
            "repo/image-gpu@sha256:0",
            "n1-standard-8",
            *common,
            "NVIDIA_TESLA_T4",
            "1",
            key,
            "/usr/local/nvidia/lib64:/usr/local/nvidia/lib",
            "v2-s5-m0",
            "",
            "python",
            "a.py",
        ]
    )
    pool = gpu["workerPoolSpecs"][0]
    assert pool["machineSpec"] == {
        "machineType": "n1-standard-8",
        "acceleratorType": "NVIDIA_TESLA_T4",
        "acceleratorCount": 1,
    }
    environment = {item["name"]: item["value"] for item in pool["containerSpec"]["env"]}
    assert environment["HMREC_V2_DEVICE"] == "cuda"
    assert environment["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    assert environment["LD_LIBRARY_PATH"] == "/usr/local/nvidia/lib64:/usr/local/nvidia/lib"
    assert environment["NVIDIA_VISIBLE_DEVICES"] == "all"
    assert environment["NVIDIA_DRIVER_CAPABILITIES"] == "compute,utility"
    assert environment["HMREC_V2_JOB_KEY"] == key
    assert (
        gpu["scheduling"]["strategy"] == "STANDARD" and gpu["serviceAccount"] == "runtime@example"
    )
    # The shell part: the GPU image's name, no weekly tick on a GPU, and the limit per type.
    code = "\n".join(_code_lines(INFRA / "operate.sh"))
    submit = code[code.index("  v2-submit)") : code.index("  v2-describe)")]
    assert 'image="${IMAGE_REPOSITORY}-gpu@${digest}"' in submit
    assert (
        '*" scripts/weekly.py "*) echo "the weekly pipeline runs on a CPU machine type only"'
        in submit
    )
    assert 'if [ "$running_of_type" -ge "$max_jobs" ]; then' in submit
    # One job at a time per state root, except part jobs of other parts (v2-s2-m0, v2-s2-m1,
    # docs/proposal.md §7.7): --part only for the commands that write one part (a week, an
    # option), a part label on the job, and the running jobs of the state must all be part
    # jobs of other parts (a week job of v2-s2-m0 carries its part as the label "week").
    assert '*" scripts/v2_search_generate.py --folds ${part} --scratch-state "*) ;;' in submit
    assert '*" scripts/v2_r6_measure.py --folds ${part} ") ;;' in submit
    assert '*" scripts/v2_r6_train.py --option ${part} ") ;;' in submit
    assert '*" scripts/v2_r6_update.py --option ${part} ") ;;' in submit
    # v2-s2-m2: the same part jobs of the search of R12.
    assert '*" scripts/v2_r12_measure.py --folds ${part} ") ;;' in submit
    assert '*" scripts/v2_r12_train.py --option ${part} ") ;;' in submit
    assert '*" scripts/v2_r12_update.py --option ${part} ") ;;' in submit
    assert '*" scripts/v2_r12_part_d.py --folds ${part} --search-state "*) ;;' in submit
    assert '*" scripts/v2_r12_timing.py --key ${part} ") ;;' in submit
    assert (
        '*" scripts/v2_r6_part_d.py --stage generate --folds ${part} --search-state "*) ;;'
        in submit
    )
    # v2-s6-m3: a part of the measurement of R12's repeats on V4.
    assert '*" scripts/v2_r12_repeats.py --run ${part} ") ;;' in submit
    assert 'if [ -z "$part_label" ]; then' in submit
    assert 'if [ -z "$running_part" ] || [ "$running_part" = "$part_label" ]; then' in submit
    assert "${part_label:+,part=${part_label}}" in submit
    # v2-s6-m4: a job on a drill state gets the drills' note; the drills of both milestones.
    drill = submit[submit.index('if is_v2_drill_state "$state"; then') :]
    assert 'alert_note="$(uv run python scripts/v2_drill.py note "$state")"' in drill[:120]
    # The driver's folders come from configs/v2/gpu_compute.yaml; the key is new per job.
    assert "driver.library_folders" in submit and 'job_key="${name}-$(date -u' in submit


def test_pipeline_runs_keep_the_token_off_every_command_line_file_and_log() -> None:
    # v2-s6-m0 (docs/mlops_v2.md §3; the advisor's answer 7 of 2026-12-17): a pipeline run is
    # created through the REST API with the operator's token, which is never printed, logged or
    # written to a file, and the compiled pipeline stays outside the repository.
    if _in_image():
        assert not INFRA.exists()
        return
    code = _code_lines(INFRA / "operate.sh")
    text = "\n".join(code)
    helpers = text[text.index("require_v2_pipeline() {") : text.index("service_url() {")]
    pipeline = text[text.index("  v2-pipeline-submit)") : text.index("  status)")]
    # The token goes to curl's standard input as a config line, once, in v2_rest.
    assert helpers.count("print-access-token") == 1
    assert pipeline.count("print-access-token") == 0
    assert "Bearer %s" in helpers and "Bearer $(" not in helpers
    assert helpers.count("--config - --request") == 1
    rest = text[text.index("v2_rest() {") : text.index("v2_mask() {")]
    assert "--config -" in rest and "-H " not in rest and "Bearer" in rest
    # Every pipeline command calls the API through v2_rest, never curl itself.
    assert "curl" not in pipeline
    # The request and the compiled body live in a temporary folder that is removed.
    for command in ("  v2-pipeline-submit)", "  v2-schedule-create)"):
        block = pipeline[pipeline.index(command) :]
        block = block[: block.index(";;")]
        assert 'workdir="$(mktemp -d)"' in block and "trap 'rm -rf \"$workdir\"' EXIT" in block
    body = text[text.index("v2_pipeline_body() {") : text.index("v2_pipeline_summary() {")]
    assert "uv run --project orchestration --locked python orchestration/compile_request.py" in body
    assert "git status --porcelain -- orchestration configs src scripts" in body
    assert '"$V2_PIPELINE_SA"' in body and '"$V2_RUNTIME_SA"' in body
    assert "require_no_v2_work" in body


def test_a_short_limit_and_other_inputs_are_checked_before_anything_is_compiled() -> None:
    # v2-s6-m3, for m4's drills: --limit and --inputs are a drill's alone. The rules are
    # hmrec.tick_v2.pipelines.check_run_options (tests/unit/test_tick_v2_drills.py); here: every
    # run asks it, before the commit check and the compiler, and the folder replaces inputs/ only.
    if _in_image():
        assert not INFRA.exists()
        return
    text = "\n".join(_code_lines(INFRA / "operate.sh"))
    body = text[text.index("v2_pipeline_body() {") : text.index("v2_pipeline_summary() {")]
    check = body.index("check_run_options(get_paths(), (sys.argv[1], sys.argv[2])")
    assert body.index("allowed_states(get_paths(), sys.argv[1])") < check
    assert check < body.index("git status --porcelain") < body.index("compile_request.py")
    assert '"$pipeline" "$state" "$limits" "$inputs"; then' in body[check:]
    assert '"${V2_MOUNT}/${inputs:-$V2_INPUTS_FOLDER}"' in body
    assert 'require_v2_state "$inputs"' in body
    config = text[text.index("v2_pipeline_config() {") : text.index("require_no_v2_work() {")]
    assert 'tick | tick-chains) echo "configs/v2/tick.yaml"' in config


def test_v2_rest_deletes_a_schedule_or_a_table_and_pipelines_use_the_root_of_setup() -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    text = "\n".join(_code_lines(INFRA / "operate.sh"))
    deletes = [line.strip() for line in text.splitlines() if "v2_rest DELETE" in line]
    # A schedule; and, in v2-s7-m0 only, the definition of a BigQuery table that the committed table
    # of resources gives up (the user's decision 3 of 2026-12-25; test_stage7_cleanup_commands.py).
    table = "projects/${PROJECT_ID}/datasets/${BQ_DATASET}/tables/${table}"
    assert deletes == [
        f'v2_rest DELETE "https://bigquery.googleapis.com/bigquery/v2/{table}"',
        'v2_rest DELETE "schedules/${schedule}" >/dev/null',
    ]
    folder = r"^V2_PIPELINES_FOLDER=(\w+)$"
    operate = re.search(folder, text, flags=re.MULTILINE)
    setup = re.search(folder, (INFRA / "setup.sh").read_text(encoding="utf-8"), flags=re.MULTILINE)
    assert operate is not None and setup is not None
    assert operate.group(1) == setup.group(1) == "pipelines"
    # Every answer that is shown goes through the mask of the project's names.
    pipeline = text[text.index("  v2-pipeline-submit)") : text.index("  status)")]
    shown = [line for line in pipeline.splitlines() if line.strip().startswith("v2_rest GET")]
    for line in shown:
        assert "| v2_mask" in line or line.rstrip().endswith("|") or "python3 -c" in line, line


def test_the_operators_token_reaches_curl_only_on_its_standard_input() -> None:
    # v2-s6-m0 (the advisor's review of 2026-12-17): every command that calls an API with curl
    # hands the operator's token to curl as a config line on its standard input, so it is on
    # no command line; and no command prints the token (the old `token` command is gone).
    if _in_image():
        assert not INFRA.exists()
        return
    code = _code_lines(INFRA / "operate.sh")
    token_lines = [line.strip() for line in code if "print-access-token" in line]
    assert token_lines, "operate.sh calls APIs with the operator's token"
    config_line = "".join(
        [
            """printf 'header = "Authorization: Bearer %s"\\n' """,
            '"$(g auth print-access-token 2>/dev/null)" |',
        ]
    )
    for line in token_lines:
        assert line.endswith(config_line), line
    text = "\n".join(code)
    assert "Bearer $(" not in text
    assert "  token)" not in text


def test_v2_rest_tries_a_read_again_and_never_a_write() -> None:
    # A broken transfer stopped a wait of the trial (2026-12-17): a GET is tried again. A POST
    # or a DELETE could create a second run or schedule, so the retry is set for GET only.
    if _in_image():
        assert not INFRA.exists()
        return
    text = (INFRA / "operate.sh").read_text(encoding="utf-8")
    function = text[text.index("v2_rest() {") :]
    function = function[: function.index("\n}\n")]
    assert function.count("--retry ") == 1
    guard = function.index('if [ "$method" = "GET" ]; then')
    assert guard < function.index("--retry ") < function.index("  fi", guard)
    assert '${retry[@]+"${retry[@]}"}' in function


def test_the_log_entries_of_a_run_or_task_are_read_only_and_masked() -> None:
    # The trial's point 9 reads whole log entries (resource, labels, jsonPayload): they name
    # the project's number in the resource's labels, so the command shows them masked.
    if _in_image():
        assert not INFRA.exists()
        return
    text = "\n".join(_code_lines(INFRA / "operate.sh"))
    block = text[text.index("  v2-pipeline-entries)") :]
    block = block[: block.index("\n    ;;\n  ")]
    assert "require_v2_pipeline" in block
    assert "g logging read" in block
    assert block.rstrip().endswith("| v2_mask")
    for write in ("v2_rest", "storage", "delete", "create", "submit"):
        assert write not in block, write


def test_the_log_lines_of_a_custom_job_are_read_only_and_masked() -> None:
    # v2-s6-m1 (the user's word of 2026-12-18): a task's log named the project's number, and
    # gcloud's own lines on standard error name the project, so v2-logs shows both streams
    # through the mask, like the pipeline commands' answers.
    if _in_image():
        assert not INFRA.exists()
        return
    text = "\n".join(_code_lines(INFRA / "operate.sh"))
    block = text[text.index("  v2-logs)") :]
    block = block[: block.index("\n    ;;\n  ")]
    assert "require_v2_pipeline" in block
    assert "g logging read" in block
    assert block.rstrip().endswith("2>&1 | v2_mask")
    for write in ("v2_rest", "storage", "delete", "create", "submit"):
        assert write not in block, write


def test_the_quota_listing_reads_through_v2_rest_and_is_masked() -> None:
    # The trial's point 11 reads Vertex AI's quotas from Service Usage: a GET through v2_rest
    # (the token on curl's standard input), every page shown masked.
    if _in_image():
        assert not INFRA.exists()
        return
    text = "\n".join(_code_lines(INFRA / "operate.sh"))
    block = text[text.index("  v2-pipeline-quotas)") :]
    block = block[: block.index("\n    ;;\n  ")]
    assert "require_v2_pipeline" in block
    assert 'v2_rest GET "${quota_url}' in block
    assert "print-access-token" not in block
    assert "|\n        v2_mask" in block
    for write in ("POST", "PATCH", "DELETE", "storage", "create"):
        assert write not in block, write


def test_the_listings_of_a_state_are_read_only_and_cut_the_bucket() -> None:
    # v2-s6-m1: a scratch state is listed object by object before v2-delete-scratch removes
    # it; v2-s6-m3 lists the times too (a step's rate at full size). Both only read, and every
    # line is a path relative to the state.
    if _in_image():
        assert not INFRA.exists()
        return
    text = "\n".join(_code_lines(INFRA / "operate.sh"))
    for command in ("  v2-state-list)", "  v2-state-times)"):
        block = text[text.index(command) :]
        block = block[: block.index("\n    ;;\n  ")]
        assert 'require_v2_state "${1:-}"' in block
        assert "g storage ls --recursive --long" in block
        assert 'sub(prefix, "", name)' in block
        for write in (" rm ", " cp ", " mv ", "rsync", "delete"):
            assert write not in block, write


def _function(name: str) -> str:
    """A function of infra/operate.sh, as bash source."""
    text = (INFRA / "operate.sh").read_text(encoding="utf-8")
    function = text[text.index(f"\n{name}() {{") + 1 :]
    return function[: function.index("\n}\n") + 3]


def _bash(functions: tuple[str, ...], program: str, **options: Any) -> CompletedProcess[str]:
    """Run a program with some functions of infra/operate.sh and the script's own options."""
    source = "set -euo pipefail\n" + "".join(_function(name) for name in functions) + program
    return subprocess.run(["bash", "-c", source], capture_output=True, text=True, check=False,
                          **options)  # fmt: skip


# A stand-in for gcloud (function g) and for curl. Each call of them adds a line to `calls`; the
# n-th question is answered with the n-th status of `statuses`; what curl gets on its standard
# input goes to `inputs`. The token is token-1, then token-2: the n-th that was read. The status
# 000 is a question that was sent and got no answer, `unsent` one whose connection failed before.
ASK_STAND_INS = """
REGION=here V2_SERVICE_NAME=made-up-v2 V2_ASK_LIMIT_SECONDS=9 V2_UNSENT_LIMIT=3
V2_SERVICE_PIPELINE_STATE=states/made-up V2_DRILL_SERVICE_NAME=made-up-v2-drill
g() {
  echo "g $*" >> "$WORK/calls"
  case "$1" in
    run) echo "https://made-up.example" ;;
    auth) echo "token-$(grep -c '^g auth' "$WORK/calls")" ;;
  esac
}
curl() {
  echo "curl $*" >> "$WORK/calls"
  cat >> "$WORK/inputs"
  local status before=0.061434 sent=78
  status="$(sed -n "$(grep -c '^curl' "$WORK/calls")p" "$WORK/statuses")"
  [ "$status" != unsent ] || status=000 before=0.000000 sent=0
  printf '{"line":\\n"two\\tparts"}\\n%s\\t0.125\\t%s\\t%s' "$status" "$before" "$sent"
  [ "$status" != 000 ] || return 35
}
v2_ask_service "$(v2_named_service pipeline)"
"""
ASK_FUNCTIONS = ("v2_service_address", "v2_named_service", "v2_ask_service", "v2_identity_token")


def _ask(folder: Path, statuses: str, paths: str) -> tuple[CompletedProcess[str], list[str], str]:
    """A series of questions with the stand-ins: its result, their calls, curl's inputs."""
    (folder / "statuses").write_text("\n".join(statuses.split()) + "\n", encoding="utf-8")
    for name in ("calls", "inputs"):
        (folder / name).write_text("", encoding="utf-8")
    result = _bash(ASK_FUNCTIONS, ASK_STAND_INS, input=paths,
                   env={**os.environ, "WORK": str(folder)})  # fmt: skip
    calls = (folder / "calls").read_text(encoding="utf-8").splitlines()
    return result, calls, (folder / "inputs").read_text(encoding="utf-8")


def test_a_series_of_questions_reads_the_address_and_the_token_once(tmp_path: Path) -> None:
    # v2-s6-m3 (the user's decision of 2026-12-22): read once per check, in memory only; the
    # token to curl on standard input, never printed or on a command line.
    if _in_image():
        assert not INFRA.exists()
        return
    result, calls, inputs = _ask(
        tmp_path, "200 503 000", "/v2/health\n/v2/recommendations/0a\n/v2/x\n"
    )
    assert result.returncode == 0, result.stderr
    assert [call.split()[:2] for call in calls if call.startswith("g ")] == [
        ["g", "run"],
        ["g", "auth"],
    ]
    questions = [call for call in calls if call.startswith("curl ")]
    assert len(questions) == 3 and all("--config -" in call for call in questions)
    # Neither the token nor the question is on curl's command line; both are on its input.
    assert not any("token" in call or "/v2/" in call for call in questions)
    assert inputs.count('header = "Authorization: Bearer token-1"') == 3
    assert 'url = "https://made-up.example/v2/recommendations/0a"' in inputs
    # An answer a line: the status, the seconds and the body with its newline and tab replaced. A
    # failed answer (503, or none: 000) is shown as it is and is not asked again.
    assert result.stdout.splitlines() == [
        f'{status}\t0.125\t{{"line": "two parts"}}' for status in ("200", "503", "000")
    ]
    assert "token" not in result.stdout + result.stderr


def test_a_question_that_was_not_sent_is_asked_again_and_that_is_said(tmp_path: Path) -> None:
    # v2-s6-m4: 2 of the 452 questions of drill 5's first series got no answer, and neither the
    # platform's log nor the service's held them: their connections failed on this machine's side.
    if _in_image():
        assert not INFRA.exists()
        return
    result, calls, inputs = _ask(tmp_path, "200 unsent unsent 200 000 200", "/v2/a\n/v2/b\n/v2/c\n")
    assert result.returncode == 0
    asked = re.findall(r"example/v2/(\w)", inputs)
    # b was not sent twice and then answered; c was sent and got no answer: it is not asked again.
    assert asked == ["a", "b", "b", "b", "c"]
    assert [line[:3] for line in result.stdout.splitlines()] == ["200", "200", "000"]
    assert result.stderr.splitlines() == [
        f"a question was not sent (curl ended with 35); asked again, {number} of 3"
        for number in (1, 2)
    ]
    # Four times in a row: shown as a question without an answer. The next one counts anew.
    result, calls, inputs = _ask(tmp_path, "unsent " * 5 + "200", "/v2/a\n/v2/b\n")
    assert re.findall(r"example/v2/(\w)", inputs) == ["a", "a", "a", "a", "b", "b"]
    assert [line[:3] for line in result.stdout.splitlines()] == ["000", "200"]
    assert result.stderr.count("a question was not sent") == 4
    assert sum(call.startswith("g ") for call in calls) == 2  # the address and one token


def test_a_401_reads_one_new_token_and_a_403_stops(tmp_path: Path) -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    # The second question gets a 401: a new token, the same question again, and the series goes on.
    result, calls, inputs = _ask(tmp_path, "200 401 200 200", "/v2/a\n/v2/b\n/v2/c\n")
    assert result.returncode == 0
    assert sum(call.startswith("g auth") for call in calls) == 2
    asked = re.findall(r'Bearer (token-\d)"\nurl = "https://made-up.example/v2/(\w)"', inputs)
    assert asked == [("token-1", "a"), ("token-1", "b"), ("token-2", "b"), ("token-2", "c")]
    assert [line[:3] for line in result.stdout.splitlines()] == ["200", "200", "200"]
    assert "one new token was read" in result.stderr and "token-" not in result.stderr
    # A second 401 stops the check, whichever question it answers: never a token a question.
    for statuses, read in (("401 401", 0), ("401 200 401", 1)):
        result, calls, _ = _ask(tmp_path, statuses, "/v2/a\n/v2/b\n")
        assert result.returncode != 0 and "401 to a new token too" in result.stderr
        assert sum(call.startswith("g auth") for call in calls) == 2
        assert len(result.stdout.splitlines()) == read
    # A 403 is a missing permission (a call without a token got it on 2026-12-22): no new token.
    result, calls, _ = _ask(tmp_path, "403", "/v2/a\n")
    assert result.returncode != 0 and "answered 403" in result.stderr and result.stdout == ""
    assert sum(call.startswith("g auth") for call in calls) == 1


def test_a_question_is_a_path_of_the_service_and_the_service_is_named(tmp_path: Path) -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    # Something else than a path could put a line of its own into curl's config.
    for wrong in ("https://other.example/v2/a", '/v2/a" \noutput = "x', "/v2/", "/healthz", ""):
        result, calls, _ = _ask(tmp_path, "200", wrong + "\n")
        assert result.returncode != 0 and "a question is a path" in result.stderr
        assert not any(call.startswith("curl") for call in calls)
    names = ASK_STAND_INS.split("\ng() {")[0] + "\nv2_named_service "
    for wrong in ("", "v1", "made-up-v2"):
        named = _bash(("v2_named_service",), names + f"'{wrong}'")
        assert named.returncode != 0 and "name the service" in named.stderr
    # v2-s6-m4: the drill service is another service than the pipeline's.
    services = [_bash(("v2_named_service",), names + word).stdout for word in ("pipeline", "drill")]
    assert services == ["made-up-v2\n", "made-up-v2-drill\n"]
    # The command itself names the service before anything is read.
    text = "\n".join(_code_lines(INFRA / "operate.sh"))
    block = text[text.index("  v2-ask)") : text.index("  v2-service-logs)")]
    assert block.index("v2_named_service") < block.index("v2_ask_service")


def _running(marker: str) -> bool:
    """True if a process whose command line holds the marker runs."""
    return subprocess.run(["pgrep", "-f", marker], capture_output=True, check=False).returncode == 0


def test_a_limited_command_is_ended_with_everything_it_started() -> None:
    # On 2026-12-22 a download had its bytes and did not end; ending gcloud alone left the pipe
    # around it idle for 49 minutes. The limit ends the whole process group. The stand-in hangs as
    # gcloud did: a process behind a pipe, and one more in the background.
    if _in_image():
        assert not INFRA.exists()
        return
    marker = f"sleep {700000 + os.getpid()}"
    program = f"hang() {{ echo started; {marker} & {marker} | sed p; }}\nv2_limited 1 hang"
    start = time.monotonic()
    result = _bash(("v2_limited",), program)
    assert (result.returncode, result.stdout) == (124, "started\n")
    assert 1 <= time.monotonic() - start < 10
    assert not _running(marker)
    # A command that ends in time gives its own output and status, and one that fails its own too.
    for status in (0, 3):
        result = _bash(
            ("v2_limited",), f"work() {{ echo done; return {status}; }}\nv2_limited 9 work"
        )
        assert (result.returncode, result.stdout) == (status, "done\n")


@pytest.mark.parametrize("at_once", [False, True])
def test_a_stop_of_the_script_ends_the_limited_command_too(at_once: bool) -> None:
    # The command has a process group of its own, so a stop of the script must reach it.
    if _in_image():
        assert not INFRA.exists()
        return
    marker = f"sleep {800000 + os.getpid()}"
    limited = _function("v2_limited")
    if at_once:
        # The script is held between the command's start and the trap that ends its group: a stop
        # in that moment once ended the script alone, and the command ran on.
        assert limited.count("  group=$!\n") == 1
        limited = limited.replace("  group=$!\n", "  group=$!\n  command sleep 0.4\n")
    program = f"work() {{ echo up; {marker}; }}\nv2_limited 60 work"
    source = f"set -euo pipefail\n{limited}{program}"
    with subprocess.Popen(["bash", "-c", source], stdout=subprocess.PIPE, text=True) as script:
        assert script.stdout is not None and script.stdout.readline() == "up\n"
        script.terminate()
        assert script.wait(timeout=10) == 130
    deadline = time.monotonic() + 5
    while _running(marker) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _running(marker)


def test_a_read_that_fails_is_tried_again_up_to_three_times() -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    # The stand-in fails with 124 (its time limit) until the try `good`; sleep is a stand-in too.
    program = (
        "\nsleep() { :; }; tries=0\n"
        "read_it() { tries=$((tries + 1)); echo $tries; [ $tries -ge $good ] || return 124; }\n"
    )
    for good, status, tries in ((1, 0, 1), (3, 0, 3), (4, 0, 4), (9, 124, 4)):
        result = _bash(("v2_read_again",), f"good={good}{program}v2_read_again read_it")
        assert (result.returncode, len(result.stdout.splitlines())) == (status, tries)
        assert result.stderr.count("the read or copy did not end well") == tries - 1


# A stand-in for gcloud's listing. "hangs": the first try writes one line and does not end; the
# second gives the whole listing. The wait between two tries of a read (5 seconds) is left out.
LISTING_STAND_INS = """
EXPERIMENT_BUCKET=made-up V2_LISTING_LIMIT_SECONDS=1
sleep() { [ "$1" = 5 ] || command sleep "$1"; }
g() {
  echo "$*" >> "$WORK/calls"
  case "$CASE$(grep -c . "$WORK/calls")" in
    hangs1) echo first,1,a,b; command sleep 600 ;;
    hangs2) echo first,1,a,b; echo second,2,c,d ;;
    empty*) echo "One or more URLs matched no objects." >&2; return 1 ;;
    *) echo "no permission" >&2; return 1 ;;
  esac
}
v2_state_listing states/made-up
"""


def test_a_listing_that_hangs_is_ended_and_read_again_whole(tmp_path: Path) -> None:
    # On 2026-12-22 the listing after a state's copy did not end. What an ended try wrote is half
    # a listing: none of it may be in the answer (the lines of "hangs" would be there twice). A
    # state without objects is an answer, read once; an error is tried again and then stops.
    if _in_image():
        assert not INFRA.exists()
        return
    functions = ("v2_limited", "v2_read_again", "v2_list_state_once", "v2_state_listing")
    whole = ["first,1,a,b", "second,2,c,d"]
    for case, status, lines, tries in (
        ("hangs", 0, whole, 2),
        ("empty", 0, [], 1),
        ("refused", 1, [], 4),
    ):
        folder = tmp_path / case
        folder.mkdir()
        environment = {**os.environ, "WORK": str(folder), "CASE": case}
        result = _bash(functions, LISTING_STAND_INS, env=environment)
        assert (result.returncode, result.stdout.splitlines()) == (status, lines), case
        calls = (folder / "calls").read_text(encoding="utf-8").splitlines()
        assert len(calls) == tries, case
        for call in calls:
            assert "storage objects list" in call and "/states/made-up/** --format" in call, case
        assert ("no permission" in result.stderr) == (case == "refused")


def test_the_lines_of_a_runs_tasks_are_read_by_one_masked_query(tmp_path: Path) -> None:
    # v2-s6-m3: a read a task passes Cloud Logging's quota of 60 reads a minute, so one query over
    # the run's time span is counted by the tasks' custom jobs. The command only reads.
    if _in_image():
        assert not INFRA.exists()
        return
    text = "\n".join(_code_lines(INFRA / "operate.sh"))
    block = text[text.index("  v2-pipeline-lines)") :]
    block = block[: block.index("\n    ;;\n  ")]
    assert "require_v2_pipeline" in block and block.count("g logging read") == 1
    assert block.rstrip().endswith("| v2_mask")
    for write in ("POST", "PATCH", "DELETE", "storage", "create ", "submit"):
        assert write not in block, write
    # The program that counts: two tasks with a custom job (one of them wrote nothing) and one
    # without; two of the three lines belong to the first job, one of them an error.
    program = block[block.index("python3 -c 'import csv") + len("python3 -c '") :]
    program = program[: program.index("' \\\n")]

    def task(name: str, job: str) -> dict[str, Any]:
        detail = {"customJobDetail": {"job": f"projects/p/customJobs/{job}"}} if job else {}
        return {"taskName": name, "state": "SUCCEEDED", "executorDetail": detail}

    run = {
        "jobDetail": {"taskDetails": [task("guard", "11"), task("the-loop", ""), task("c2", "22")]}
    }
    lines = ("11,INFO,2026-12-19T16:39:39Z", "33,INFO,2026-12-19T16:39:40Z",
             "11,ERROR,2026-12-19T16:39:44Z")  # fmt: skip
    (tmp_path / "lines.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    result = subprocess.run([sys.executable, "-c", program, "lines.csv"], input=json.dumps(run),
                            capture_output=True, text=True, check=True, cwd=tmp_path)  # fmt: skip
    assert result.stdout.splitlines() == [
        "task,state,custom_job,lines,errors,first_line_utc,last_line_utc",
        "guard,SUCCEEDED,11,2,1,2026-12-19T16:39:39Z,2026-12-19T16:39:44Z",
        "c2,SUCCEEDED,22,0,0,,",
    ]


def test_the_listing_of_a_runs_custom_jobs_has_no_label_filter() -> None:
    # The trial's point 10: every custom job created while a run lasted, ours or not, so that a
    # launcher machine shows up if a pipeline step adds one.
    if _in_image():
        assert not INFRA.exists()
        return
    text = "\n".join(_code_lines(INFRA / "operate.sh"))
    block = text[text.index("  v2-pipeline-jobs)") :]
    block = block[: block.index(";;")]
    assert "g ai custom-jobs list" in block
    assert "labels." not in block.split("--format", 1)[0]
    assert 'filter="createTime>=' in block and "machineType" in block and "endTime" in block


def _joined_commands(path: Path, needle: str) -> list[str]:
    """Every command of a script that holds `needle`, with its continuation lines joined."""
    lines = _code_lines(path)
    commands: list[str] = []
    for index, line in enumerate(lines):
        if needle not in line:
            continue
        parts = [line]
        while parts[-1].rstrip().endswith("\\") and index + len(parts) < len(lines):
            parts.append(lines[index + len(parts)])
        commands.append(" ".join(part.strip().rstrip("\\") for part in parts))
    return commands


def test_every_bucket_binding_names_its_condition_so_gcloud_never_asks() -> None:
    # 2026-12-17: once the v2 bucket held conditional bindings (section 11), an unconditional
    # binding without --condition made gcloud ask for a condition, and setup.sh stopped at the
    # prompt. Every bucket binding of setup.sh and teardown.sh names its condition: None, a
    # condition file, or (to remove conditional bindings) --all.
    if _in_image():
        assert not INFRA.exists()
        return
    for script, verb in (
        ("setup.sh", "add-iam-policy-binding"),
        ("teardown.sh", "remove-iam-policy-binding"),
    ):
        commands = _joined_commands(INFRA / script, f"buckets {verb}")
        assert commands, script
        for command in commands:
            named = ("--condition=None", "--condition-from-file", "--all")
            assert sum(flag in command for flag in named) == 1, (script, command)


def _mask_function() -> str:
    """The function v2_mask of infra/operate.sh, as bash source."""
    text = (INFRA / "operate.sh").read_text(encoding="utf-8")
    function = text[text.index("v2_mask() {") :]
    return function[: function.index("\n}\n") + 3]


MASK_ENVIRONMENT = {
    "PROJECT_ID": "made-up-project",
    "EXPERIMENT_BUCKET": "made-up-bucket",
    "V2_PROJECT_NUMBER": "123456789012",
}


def test_the_mask_of_operate_sh_hides_the_project_number_wherever_it_stands() -> None:
    # The mask replaces the project number itself, not one pattern per form it was seen in
    # (the user's instruction of 2026-12-17): here the forms the trial's runs showed, and two
    # it has not shown. Another number stays: the ids of runs and jobs, also one that holds
    # the number's digits. Made-up names only.
    if _in_image():
        assert not INFRA.exists()
        return
    # The URL is built from two parts: test_versioning_rules refuses a bucket URL in code.
    bucket_url = "gs" + "://made-up-bucket/pipelines"
    answer = (
        "projects/123456789012/locations x service-123456789012@gcp-sa-aiplatform "
        "{project_number = 123456789012, job_id = 6957781667297624064} "
        "Project number: 123456789012, Job id: 6957781667297624064 "
        "123456789012-compute@developer 123456789012/123456789012 "
        "job 9123456789012000000 made-up-project.iam " + bucket_url
    )
    result = subprocess.run(
        ["bash", "-c", _mask_function() + "v2_mask"],
        input=answer,
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, **MASK_ENVIRONMENT},
    )
    assert result.stdout.count("<project number>") == 7
    assert "made-up-bucket" not in result.stdout and "made-up-project" not in result.stdout
    assert result.stdout.count("6957781667297624064") == 2
    assert "job 9123456789012000000 " in result.stdout
    assert "123456789012" not in result.stdout.replace("9123456789012000000", "")


def test_every_mask_replaces_the_bucket_before_the_project() -> None:
    # v2-s6-m4: two names can share a part. In this order neither is left half shown, whatever they
    # have in common. Made-up names only.
    if _in_image():
        assert not INFRA.exists()
        return
    environment = {**os.environ, **MASK_ENVIRONMENT, "EXPERIMENT_BUCKET": "made-up-project-more"}
    result = subprocess.run(
        ["bash", "-c", _mask_function() + "v2_mask"], capture_output=True, text=True, check=True,
        input="made-up-project-more/states and made-up-project.iam", env=environment,
    )  # fmt: skip
    assert result.stdout == "<v2 bucket>/states and <project>.iam"
    text = (INFRA / "operate.sh").read_text(encoding="utf-8")
    project, bucket = "s/${PROJECT_ID}/<project>/g", "s/${EXPERIMENT_BUCKET}/<v2 bucket>/g"
    assert text.count(f'-e "{bucket}" -e "{project}"') == 6
    assert f'-e "{project}" -e "{bucket}"' not in text


def test_the_mask_shows_nothing_without_the_project_number() -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    environment = {**os.environ, **MASK_ENVIRONMENT}
    del environment["V2_PROJECT_NUMBER"]
    result = subprocess.run(
        ["bash", "-c", _mask_function() + "v2_mask"],
        input="projects/123456789012/locations",
        capture_output=True,
        text=True,
        check=False,
        env=environment,
    )
    assert result.returncode != 0
    assert result.stdout == ""


def test_operate_sh_reads_the_project_number_for_the_mask_and_never_prints_it() -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    text = (INFRA / "operate.sh").read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if "V2_PROJECT_NUMBER" in line]
    assert any("g services list" in line for line in lines)
    for line in lines:
        assert "echo" not in line and "printf" not in line, line


def test_a_job_never_runs_beside_a_pipeline_run_or_an_active_schedule_of_its_state() -> None:
    """v2-s6-m2 (docs/mlops_v2.md §6.6): one run per state, also against v2-submit's jobs."""
    if _in_image():
        assert not INFRA.exists()
        return
    text = "\n".join(_code_lines(INFRA / "operate.sh"))
    check = text[text.index("require_no_v2_run_of_state() {") : text.index("require_v2() {")]
    # A run that has not ended, by the state's labels.
    assert 'labels.state=\\"${state_name}\\" AND labels.folder=\\"${folder}\\"' in check
    assert (
        '"PIPELINE_STATE_SUCCEEDED", "PIPELINE_STATE_FAILED", "PIPELINE_STATE_CANCELLED"' in check
    )
    # A schedule that can still fire: ACTIVE, with the state's labels on the run it creates.
    assert 'schedule.get("state") == "ACTIVE"' in check and "createPipelineJobRequest" in check
    assert check.count("exit 1") == 2
    submit = text[text.index("  v2-submit)") : text.index("  v2-describe)")]
    assert 'require_no_v2_run_of_state "$state_name" "$folder"' in submit
    work = text[text.index("require_no_v2_work() {") : text.index("v2_pipeline_body() {")]
    assert 'require_no_v2_run_of_state "$state_name" "$folder"' in work


def test_the_service_of_v2_is_private_and_reads_the_pipeline_state_only() -> None:
    """v2-s6-m2 (docs/mlops_v2.md §11): authenticated calls, zero minimum, one read-only mount."""
    if _in_image():
        assert not INFRA.exists()
        return
    text = "\n".join(_code_lines(INFRA / "operate.sh"))
    flags = text[text.index("v2_service_flags() {") : text.index("v2_service_address() {")]
    assert "--no-allow-unauthenticated" in flags
    assert "--min-instances 0" in flags and '--max-instances "$instances"' in flags
    assert flags.count("--add-volume ") == 1 and "readonly=true" in flags
    assert '"$EXPERIMENT_BUCKET" "$state"' in flags
    assert "V2_SERVICE_RUNTIME_SERVICE_ACCOUNT_NAME" in flags
    # The pipeline state it mounts is the config's pipeline state of m2.
    state = re.search(r"^V2_SERVICE_PIPELINE_STATE=(\S+)$", text, flags=re.MULTILINE)
    tick = yaml.safe_load((REPO / "configs" / "v2" / "tick.yaml").read_text(encoding="utf-8"))
    assert state is not None
    assert state.group(1) == f"{tick['state_folder']}/{tick['states']['pipeline']['name']}"
    # It is deployed from the image workflow's image by its digest; v1's service is untouched.
    # The flags are its state, its instances and no note (the drill service: test_drills_commands).
    create = text[text.index("  v2-create-service)") : text.index("  v2-create-drill-service)")]
    assert 'require_digest "${1:-}"' in create
    assert (
        '    v2_service_flags "${IMAGE_REPOSITORY}-serving-v2@${1}" '
        '"$V2_SERVICE_PIPELINE_STATE" \\\n'
        '      "$SERVICE_MAX_INSTANCES"\n'
    ) in create
    assert '"$V2_SERVICE_NAME"' in create and '"$SERVICE_NAME"' not in create


def test_the_image_listing_of_v2_deletes_nothing() -> None:
    """v2-s6-m2 (docs/mlops_v2.md §13.4): a read-only listing, masked."""
    if _in_image():
        assert not INFRA.exists()
        return
    text = "\n".join(_code_lines(INFRA / "operate.sh"))
    listing = text[text.index("  v2-images-list)") : text.index("  v2-download-serving)")]
    assert "docker images list" in listing and "delete" not in listing
    assert listing.count("| v2_mask") == 1
    # The upload times are UTC and say so; without this gcloud prints this machine's local time.
    assert 'createTime.date("%Y-%m-%dT%H:%M:%SZ", tz=UTC)' in listing
