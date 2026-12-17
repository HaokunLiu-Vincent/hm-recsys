"""What the trial's GPU task sees of the GPU (docs/mlops_v2.md §17.1, must-show 2; v2-s6-m0).

The GPU task runs in the GPU image on n1-standard-8 with a T4, through the pipeline, with
the driver's environment of `infra/operate.sh v2-submit`. It records whether torch sees a
CUDA device, the device's name, torch's CUDA version, and the driver's line of nvidia-smi.
It runs no computation on the device: v2-s1-m2's smoke test already checked the kernels.

Torch side: this is the trial's only module that imports torch.
"""

import subprocess
from collections.abc import Callable, Sequence

import torch

NVIDIA_SMI_QUERY = ("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader")
NOT_FOUND = "not found"

Runner = Callable[[Sequence[str]], subprocess.CompletedProcess[str]]


def run_command(command: Sequence[str]) -> subprocess.CompletedProcess[str]:
    """Run a command and capture its output; a missing program raises FileNotFoundError."""
    return subprocess.run(list(command), capture_output=True, text=True, check=False, timeout=60)


def nvidia_smi_line(runner: Runner = run_command) -> str:
    """The driver's first line of nvidia-smi (name and driver version), or why there is none."""
    try:
        answer = runner(NVIDIA_SMI_QUERY)
    except FileNotFoundError:
        return NOT_FOUND
    if answer.returncode != 0:
        return f"exit {answer.returncode}"
    lines = answer.stdout.strip().splitlines()
    return lines[0].strip() if lines else "no output"


def gpu_fields(runner: Runner = run_command) -> dict[str, str | int | bool]:
    """The GPU as torch and the driver see it, for the GPU task's marker and log line.

    Returns:
        cuda_available (bool), cuda_devices (int), cuda_device_name (str, "none" without a
        device), torch_cuda (torch's CUDA version or "none"), nvidia_smi (str).
    """
    available = torch.cuda.is_available()
    devices = torch.cuda.device_count() if available else 0
    name = torch.cuda.get_device_name(0) if devices > 0 else "none"
    cuda_version = torch.version.cuda  # pyright: ignore[reportAttributeAccessIssue]  # torch.version is generated at build time
    return {
        "cuda_available": available,
        "cuda_devices": devices,
        "cuda_device_name": name,
        "torch_cuda": "none" if cuda_version is None else str(cuda_version),
        "nvidia_smi": nvidia_smi_line(runner),
    }
