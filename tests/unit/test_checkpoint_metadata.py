"""A checkpoint's metadata, read without torch (hmrec.checkpoint_metadata; v2-s6-m5).

The files are written by the two chains' own savers (tick_v2_example.checkpoint_bytes) and by
torch.save; torch.load is the reference.
"""

import pickle
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
import torch
from tick_v2_example import checkpoint_bytes

from hmrec.checkpoint_metadata import read_checkpoint_metadata


@pytest.mark.parametrize(("chain", "field"), [("r6", "fold"), ("r12", "trained_week")])
def test_the_metadata_are_what_torch_loads(tmp_path: Path, chain: str, field: str) -> None:
    file = tmp_path / "T4.pt"
    file.write_bytes(checkpoint_bytes(chain, "T4", weight=0.5))
    metadata = read_checkpoint_metadata(file)
    assert metadata == torch.load(file, weights_only=True)["metadata"]
    assert metadata[field] == "T4"


def test_every_kind_of_plain_value_and_tensor_is_read(tmp_path: Path) -> None:
    # The kinds of values that JSON gives, beside tensors of other types, a scalar and a view.
    metadata = {"fold": "T4", "loss": 1.25, "steps": 3, "none": None, "flags": [True, {"a": "b"}]}
    whole = torch.arange(6, dtype=torch.int64)
    state = {"ids": whole, "part": whole[2:4], "scalar": torch.tensor(1.5), "half": whole.half()}
    file = tmp_path / "T4.pt"
    torch.save({"state_dict": state, "metadata": metadata}, file)
    assert read_checkpoint_metadata(file) == metadata


def test_a_process_reads_it_without_torch(tmp_path: Path) -> None:
    file = tmp_path / "T4.pt"
    file.write_bytes(checkpoint_bytes("r12", "T4"))
    program = (
        "import sys; from pathlib import Path\n"
        "from hmrec.checkpoint_metadata import read_checkpoint_metadata\n"
        "print(read_checkpoint_metadata(Path(sys.argv[1]))['trained_week'], 'torch' in sys.modules)"
    )
    result = subprocess.run([sys.executable, "-c", program, str(file)], capture_output=True,
                            text=True, check=True)  # fmt: skip
    assert result.stdout.split() == ["T4", "False"]


class RunsWhenLoaded:
    """A pickle of it calls print, as a pickle made to harm would call something worse."""

    def __reduce__(self) -> tuple[object, tuple[str]]:
        """What pickle writes: a function to call when the file is loaded, and its arguments."""
        return print, ("a pickle ran code",)


def pickle_file(path: Path, payload: object) -> Path:
    """A zip that looks like a file of torch.save and holds the payload's pickle."""
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("T4/data.pkl", pickle.dumps(payload, protocol=2))
    return path


def test_a_file_that_is_no_checkpoint_of_the_project_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = tmp_path / "raw.pt"
    raw.write_bytes(b"weights")
    with pytest.raises(ValueError, match=r"raw\.pt is not a checkpoint this project wrote"):
        read_checkpoint_metadata(raw)
    empty = tmp_path / "empty.pt"
    with zipfile.ZipFile(empty, "w") as archive:
        archive.writestr("T4/version", "3")
    with pytest.raises(ValueError, match=r"no data\.pkl"):
        read_checkpoint_metadata(empty)
    # A name that no tensor needs is refused before anything is called.
    harmful = pickle_file(tmp_path / "harmful.pt", {"metadata": {"fold": RunsWhenLoaded()}})
    with pytest.raises(ValueError, match="print is not allowed"):
        read_checkpoint_metadata(harmful)
    assert "a pickle ran code" not in capsys.readouterr().out
    for number, payload in enumerate(({"state_dict": {}}, {"metadata": "T4"}, ["metadata"])):
        file = pickle_file(tmp_path / f"payload-{number}.pt", payload)
        with pytest.raises(ValueError, match="holds no metadata"):
            read_checkpoint_metadata(file)
    with pytest.raises(FileNotFoundError):
        read_checkpoint_metadata(tmp_path / "missing.pt")
