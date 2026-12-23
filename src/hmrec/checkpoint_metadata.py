"""What a model file says of itself, read without torch and without its tensors (v2-s6-m5).

torch.save writes a zip archive. One member, "<name>/data.pkl", is the saved object as a pickle in
which every tensor is only a reference; the tensors' values are members of their own. v2's
checkpoints hold {"state_dict": ..., "metadata": ...}, and their savers pass the metadata through
JSON, so the metadata are plain values: they can be read from data.pkl alone, a few kilobytes of a
file of 35 MB, by a process that may not load torch (o8-publish).

A pickle can run code when it is loaded. The reader below builds plain values only: a tensor becomes
None, and any name that torch.save does not need for tensors and plain values is refused.

This module imports only the standard library.
"""

import pickle
import zipfile
from collections import OrderedDict
from pathlib import Path
from typing import Any

OBJECT_MEMBER = "data.pkl"
METADATA = "metadata"
REBUILD_TENSOR = ("torch._utils", "_rebuild_tensor_v2")


def no_tensor(*_arguments: Any) -> None:
    """Stands in for the function that rebuilds a tensor: the values are never read."""


class PlainReader(pickle.Unpickler):
    """Reads the object of a torch file with None in place of every tensor."""

    def find_class(self, module: str, name: str) -> Any:
        """The three kinds of names a file of tensors and plain values needs.

        Raises:
            pickle.UnpicklingError: For any other name.
        """
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        # A storage class ("torch", "FloatStorage") is only named inside a tensor's reference.
        if (module, name) == REBUILD_TENSOR or (module == "torch" and name.endswith("Storage")):
            return no_tensor
        raise pickle.UnpicklingError(f"the name {module}.{name} is not allowed")

    def persistent_load(self, pid: Any) -> None:
        """A tensor's reference to its values: not followed."""


def read_checkpoint_metadata(path: Path) -> dict[str, Any]:
    """The metadata a checkpoint was saved with.

    Args:
        path: A file written by torch.save({"state_dict": ..., "metadata": ...}).

    Returns:
        The metadata, as torch.load would return them.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If it is not such a file, or it holds no metadata.
    """
    try:
        with zipfile.ZipFile(path) as archive:
            members = [
                name for name in archive.namelist() if name.split("/")[1:] == [OBJECT_MEMBER]
            ]
            if len(members) != 1:
                raise ValueError(f"{path.name} is not a file of torch.save: no {OBJECT_MEMBER}")
            with archive.open(members[0]) as member:
                payload = PlainReader(member).load()
    except (zipfile.BadZipFile, pickle.UnpicklingError) as error:
        raise ValueError(f"{path.name} is not a checkpoint this project wrote: {error}") from error
    if not isinstance(payload, dict) or not isinstance(payload.get(METADATA), dict):
        raise ValueError(f"{path.name} holds no metadata")
    return payload[METADATA]
