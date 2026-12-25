"""infra/delete_images.sh (v2-s7-m0), run whole in a made-up repository with a stand-in gcloud.

The owner runs the script once, on a registry without a way back, so every refusal it promises is
tried here (the task of 2026-12-25, point 6): a dry run deletes nothing; an image that runs, or that
stays, stops it before the first deletion; it deletes by digest only; what is gone is skipped.

infra/ is not in a container image (.dockerignore), so each test has a branch for that case.
"""

import os
import shutil
import subprocess
from pathlib import Path
from subprocess import CompletedProcess

from test_infra_rules import INFRA, _in_image

from hmrec.stage7_cleanup.images import DELETE_FILE, IMAGE_COLUMNS, KEEP_FILE
from hmrec.stage7_cleanup.lists import write_table
from hmrec.stage7_cleanup.settings import file_sha256

REPOSITORY = "here-docker.pkg.dev/made-up-project/images"
SUFFIXES = {
    "pipeline": "",
    "GPU": "-gpu",
    "v2's service": "-serving-v2",
    "v1's service": "-serving",
}
STAYS = [("pipeline", "1"), ("v1's service", "2")]
GOES = [("pipeline", "3"), ("GPU", "4"), ("v2's service", "5")]
# A registry of one line an image, what runs, and every call that deletes.
GCLOUD = """#!/bin/bash
echo "gcloud $*" >> "$MADE_UP/calls"
case "$*" in
  "artifacts docker images list "*) tr '@' '\\t' < "$MADE_UP/registry" ;;
  "run services list "*) cat "$MADE_UP/services" ;;
  "run revisions list "*) cat "$MADE_UP/revisions" ;;
  "run jobs list "*) cat "$MADE_UP/jobs" ;;
  "artifacts docker images delete "*)
    if grep -q "${5#*@}" "$MADE_UP/refused" 2>/dev/null; then
      echo "ERROR: denied on projects/made-up-project/locations/here, $5"
      echo "This command is authenticated as owner.name@example.com which is the active account."
      echo "- '@type': type.googleapis.com/google.rpc.ErrorInfo"
      echo "  troubleshooter_url: https://example.com/?code=bWFkZS11cC1wcm9qZWN0"
      exit 1
    fi
    grep -v "$5" "$MADE_UP/registry" > "$MADE_UP/left"; mv "$MADE_UP/left" "$MADE_UP/registry" ;;
  *) exit 9 ;;
esac
"""


def digest(number: str) -> str:
    """A made-up digest."""
    return "sha256:" + number * 64


def address(role: str, number: str) -> str:
    """The whole address of an image, as the registry and Cloud Run write it."""
    return f"{REPOSITORY}/image{SUFFIXES[role]}@{digest(number)}"


def prepare(work: Path, word: bool = True, goes: list[tuple[str, str]] = GOES) -> None:
    """A repository with the script, the two committed lists and the word; a registry with all."""
    repo, records = work / "repo", work / "repo" / "results" / "v2_s7_m0"
    (repo / "infra").mkdir(parents=True)
    (repo / "configs" / "v2").mkdir(parents=True)
    shutil.copy(INFRA / "delete_images.sh", repo / "infra")
    (repo / "infra" / ".env").write_text("PROJECT_ID=made-up-project\nREGION=here\n"
                                         "ARTIFACT_REPOSITORY=images\nIMAGE_NAME=image\n",
                                         encoding="utf-8")  # fmt: skip
    for name, images in ((KEEP_FILE, STAYS), (DELETE_FILE, goes)):
        rows = [
            {**dict.fromkeys(IMAGE_COLUMNS, ""), "image": role, "digest": digest(number),
             "tags": f"commit-{number}", "why": "a reason, with a comma"}
            for role, number in images
        ]  # fmt: skip
        write_table(records / name, IMAGE_COLUMNS, rows)
    if word:
        text = f'lists:\n  {DELETE_FILE}: "{file_sha256(records / DELETE_FILE)}"\n'
        (repo / "configs" / "v2" / "stage7_word.yaml").write_text(text, encoding="utf-8")
    (work / "bin").mkdir()
    (work / "bin" / "gcloud").write_text(GCLOUD, encoding="utf-8")
    (work / "bin" / "gcloud").chmod(0o755)
    registry = sorted(address(*image) for image in [*STAYS, *GOES])
    for name, lines in (("registry", registry), ("services", [address(*STAYS[1])]),
                        ("revisions", [address(*STAYS[1])]), ("jobs", [address(*STAYS[0])]),
                        ("calls", [])):  # fmt: skip
        (work / name).write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-C", str(repo)]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "results", "configs"], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "lists"], check=True)


def run(work: Path, *arguments: str) -> tuple[CompletedProcess[str], list[str]]:
    """Run the script; its result and the images it asked gcloud to delete."""
    (work / "calls").write_text("", encoding="utf-8")
    environment = {"PATH": f"{work / 'bin'}:{os.environ['PATH']}", "MADE_UP": str(work),
                   "HOME": str(work)}  # fmt: skip
    script = work / "repo" / "infra" / "delete_images.sh"
    result = subprocess.run(["bash", str(script), *arguments], capture_output=True, text=True,
                            check=False, env=environment)  # fmt: skip
    calls = (work / "calls").read_text(encoding="utf-8").splitlines()
    return result, [call for call in calls if " delete " in call]


def test_a_dry_run_names_the_images_and_deletes_nothing(tmp_path: Path) -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    prepare(tmp_path, word=False)  # a dry run needs no word
    result, deletions = run(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert deletions == []
    for role, number in GOES:
        assert f"{role}, {digest(number)}, built from commit-{number}" in result.stdout
    assert digest("1") not in result.stdout and "nothing was deleted" in result.stdout
    assert "made-up-project" not in result.stdout


def test_it_deletes_exactly_the_digests_of_the_list_and_can_be_run_again(tmp_path: Path) -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    prepare(tmp_path)
    result, deletions = run(tmp_path, "--delete")
    assert result.returncode == 0, result.stdout + result.stderr
    wanted = sorted(address(*image) for image in GOES)
    assert [call.split()[5] for call in deletions] == wanted
    assert all("--delete-tags" in call and "@sha256:" in call.split()[5] for call in deletions)
    left = (tmp_path / "registry").read_text(encoding="utf-8").split()
    assert left == sorted(address(*image) for image in STAYS)
    assert "deleted by this run: 3; in the registry: 2 images" in result.stdout
    assert "missing; others: 0" in result.stdout
    # Again: what is gone is skipped.
    result, deletions = run(tmp_path, "--delete")
    assert result.returncode == 0 and deletions == []
    assert "3 are gone already" in result.stdout


def test_an_image_that_runs_or_stays_stops_it_before_the_first_deletion(tmp_path: Path) -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    prepare(tmp_path)
    services, revisions, jobs = (tmp_path / name for name in ("services", "revisions", "jobs"))
    before = {path: path.read_text(encoding="utf-8") for path in (services, revisions, jobs)}
    for path, text, reason in (
        (services, address(*GOES[2]), "runs an image of the delete list"),
        (revisions, address(*GOES[2]), "runs an image of the delete list"),
        (jobs, f"{address(*STAYS[0])};{address(*GOES[0])}", "runs an image of the delete list"),
        (jobs, f"{REPOSITORY}/image:latest", "without a digest"),
    ):
        path.write_text(f"{text}\n", encoding="utf-8")
        result, deletions = run(tmp_path, "--delete")
        assert result.returncode == 1 and reason in result.stdout, result.stdout
        assert deletions == []
        path.write_text(before[path], encoding="utf-8")
    # An image that stays is not in the registry.
    registry = tmp_path / "registry"
    registry.write_text("".join(f"{address(*image)}\n" for image in [STAYS[0], *GOES]))
    result, deletions = run(tmp_path, "--delete")
    assert result.returncode == 1 and "stays is not in the registry" in result.stdout
    assert deletions == []


def test_only_the_committed_list_with_the_users_word_is_deleted(tmp_path: Path) -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    for number, (word, change) in enumerate(((False, False), (True, True))):
        work = tmp_path / str(number)
        work.mkdir()
        prepare(work, word=word)
        path = work / "repo" / "results" / "v2_s7_m0" / DELETE_FILE
        if change:
            path.write_text(path.read_text(encoding="utf-8").replace("3" * 64, "6" * 64))
        result, deletions = run(work, "--delete")
        assert result.returncode == 1 and "refused" in result.stdout
        assert deletions == []
    # The word names another sha256 than the committed list has.
    work = tmp_path / "1"
    subprocess.run(["git", "-C", str(work / "repo"), "checkout", "-q", "."], check=True)
    word_file = work / "repo" / "configs" / "v2" / "stage7_word.yaml"
    word_file.write_text(f'lists:\n  {DELETE_FILE}: "{"0" * 64}"\n', encoding="utf-8")
    result, deletions = run(work, "--delete")
    assert result.returncode == 1 and "another sha256" in result.stdout and deletions == []
    # A digest on both lists; an argument it does not know.
    work = tmp_path / "2"
    work.mkdir()
    prepare(work, goes=[*GOES, STAYS[0]])
    result, deletions = run(work, "--delete")
    assert result.returncode == 1 and "on both lists" in result.stdout and deletions == []
    result, deletions = run(work, "--force")
    assert result.returncode == 1 and deletions == []


def test_a_refused_deletion_stops_it_and_is_shown_without_a_private_name(
    tmp_path: Path,
) -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    prepare(tmp_path)
    (tmp_path / "refused").write_text(f"{digest('4')}\n", encoding="utf-8")
    result, deletions = run(tmp_path, "--delete")
    assert result.returncode == 1 and len(deletions) == 1
    assert "stopped after 0 images" in result.stdout
    assert "denied on projects/<project>/locations/here, <repository>/image-gpu@" in result.stdout
    assert "authenticated as <account> which" in result.stdout
    # Neither the project's name, also not in a coded link, nor the owner's address.
    for word in ("made-up-project", "example.com", "troubleshooter", "bWFkZS11cC1wcm9qZWN0"):
        assert word not in result.stdout, word


def test_the_script_names_no_pattern_no_tag_and_no_other_deletion() -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    text = (INFRA / "delete_images.sh").read_text(encoding="utf-8")
    code = [line for line in text.splitlines() if not line.lstrip().startswith("#")]
    assert [line.strip() for line in code if " delete " in line and "gcloud" in line] == [
        'if ! gcloud artifacts docker images delete "$image" --project "$PROJECT_ID" '
        "--delete-tags --quiet \\"
    ]
    joined = "\n".join(code)
    for word in ("repositories delete", "services delete", "jobs delete", "storage", "iam "):
        assert word not in joined, word
