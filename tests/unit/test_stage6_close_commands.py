"""The two reading commands of infra/operate.sh that the lists of v2-s6-m4 use, with stand-ins.

Each test runs the command's own bash source with stand-ins for gcloud, the REST calls and uv
(those of tests/unit/test_drills_commands.py); no cloud API is called. What must hold: both only
read; a folder that was not listed is said so; the lists go outside the repository.

infra/ is not in a container image (.dockerignore), so each test has a branch for that case.
"""

from pathlib import Path

from test_drills_commands import _command, _listing
from test_infra_rules import INFRA, REPO, _in_image

BUCKET = "gs://" + "made-up-bucket"


def _folders(work: Path) -> None:
    """What gcloud lists of the bucket: two top folders beside states/, and two states."""
    (work / "ls_made-up-bucket").write_text(
        f"{BUCKET}/inputs/\n{BUCKET}/pipelines/\n{BUCKET}/states/\n", encoding="utf-8"
    )
    (work / "ls_states").write_text(f"{BUCKET}/states/\n{BUCKET}/states/one/\n"
                                    f"{BUCKET}/states/two-boot/\n", encoding="utf-8")  # fmt: skip


def test_every_folder_of_the_bucket_is_listed_into_a_file(tmp_path: Path) -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    work, out = tmp_path / "work", tmp_path / "out"
    work.mkdir()
    out.mkdir()
    _folders(work)
    _listing(work, "one", "states/one/x,1,m,c\n")
    result, calls = _command(work, "v2-bucket-listings", str(out))
    assert result.returncode == 0, result.stderr
    # scratch/ holds nothing here: gcloud's error about it is no failure of the command.
    names = (out / "folders.txt").read_text(encoding="utf-8").split()
    assert names == ["inputs", "pipelines", "states/one", "states/two-boot"]
    assert sorted(path.name for path in out.iterdir()) == sorted(
        ["folders.txt", "inputs.csv", "pipelines.csv", "states_one.csv", "states_two-boot.csv"]
    )
    assert (out / "states_one.csv").read_text(encoding="utf-8") == "states/one/x,1,m,c\n"
    # Only listings: nothing is written to the bucket or removed from it.
    assert {" ".join(call.split()[:3]) for call in calls if call.startswith("g ")} == {
        "g [storage] [ls]"
    }
    result, _ = _command(work, "v2-bucket-listings", str(REPO / "results"))
    assert result.returncode != 0 and "inside the repository" in result.stderr


def test_a_folder_that_could_not_be_listed_is_named(tmp_path: Path) -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    work, out = tmp_path / "work", tmp_path / "out"
    work.mkdir()
    out.mkdir()
    _folders(work)
    (work / "listing_fails").write_text("states/one", encoding="utf-8")
    result, _ = _command(work, "v2-bucket-listings", str(out))
    assert result.returncode != 0 and "not listed: states/one" in result.stdout
    assert not (out / "states_one.csv").exists()


def test_the_other_resources_are_only_read_and_masked(tmp_path: Path) -> None:
    if _in_image():
        assert not INFRA.exists()
        return
    (tmp_path / "rest").write_text("{}\n", encoding="utf-8")
    (tmp_path / "rows").write_text("kind,name\nx,made-up-project\n", encoding="utf-8")
    result, calls = _command(tmp_path, "v2-cloud-resources")
    assert result.returncode == 0, result.stderr
    assert result.stdout == "kind,name\nx,<project>\n"
    asked = [call for call in calls if call.startswith("rest ")]
    assert len(asked) == 3 and all(call.startswith("rest GET ") for call in asked)
    reads = [call for call in calls if call.startswith("g ")]
    assert len(reads) == 3 and all("[list]" in call for call in reads)
    assert "resource-rows" in calls[-1]
