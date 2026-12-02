"""The torch device of a v2 process and what CUDA reports (v2-s1-m2; torch side).

The device comes from the v2 runtime (hmrec.v2_runtime, HMREC_V2_DEVICE), the one
place that reads the setting. Without a v2 runtime, or with "cpu", everything runs on
the CPU exactly as before.

CUDA runs asynchronously: a step's time is taken after synchronize(), so that it
measures the work and not only the queueing.
"""

from dataclasses import dataclass

import torch

from hmrec.v2_runtime import CUDA_DEVICE, V2Runtime

BYTES_PER_GB = 1024**3


def torch_device(runtime: V2Runtime | None) -> torch.device:
    """torch.device("cuda") for a v2 process with HMREC_V2_DEVICE=cuda, else the CPU.

    Raises:
        RuntimeError: If the runtime says cuda and torch finds no CUDA device.
    """
    if runtime is None or runtime.device != CUDA_DEVICE:
        return torch.device("cpu")
    if not torch.cuda.is_available():
        raise RuntimeError(
            f"the v2 runtime asks for cuda ({runtime.accelerator}), but torch {torch.__version__} "
            "finds no CUDA device"
        )
    return torch.device("cuda")


def synchronize(device: torch.device) -> None:
    """Wait until the queued work of the device is done (no-op on the CPU)."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def reset_gpu_peak(device: torch.device) -> None:
    """Start a new measurement of the GPU's peak memory (no-op on the CPU)."""
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def gpu_peak_memory_gb(device: torch.device) -> float:
    """The most GPU memory torch allocated since reset_gpu_peak, in GB; 0.0 on the CPU."""
    if device.type != "cuda":
        return 0.0
    return torch.cuda.max_memory_allocated(device) / BYTES_PER_GB


@dataclass(frozen=True)
class CudaReport:
    """What torch says about CUDA in this process.

    Attributes:
        available: torch.cuda.is_available().
        device_count: How many CUDA devices torch sees.
        name: The first device's name, or "" without one.
        total_memory_gb: Its memory in GB, or 0.0.
        capability: Its compute capability, e.g. "7.5", or "".
        torch_cuda: The CUDA version torch was built with, or "" for a CPU build.
        arch_list: The GPU architectures the build has kernels for, e.g. "sm_75 sm_80".
    """

    available: bool
    device_count: int
    name: str
    total_memory_gb: float
    capability: str
    torch_cuda: str
    arch_list: str


def cuda_report() -> CudaReport:
    """Ask torch about CUDA (works on a CPU build too: it reports no device)."""
    available = torch.cuda.is_available()
    torch_cuda = torch.version.cuda or ""  # pyright: ignore[reportAttributeAccessIssue]  # torch.version is generated at build time
    if not available:
        return CudaReport(False, 0, "", 0.0, "", torch_cuda, "")
    properties = torch.cuda.get_device_properties(0)
    return CudaReport(
        available=True,
        device_count=torch.cuda.device_count(),
        name=properties.name,
        total_memory_gb=properties.total_memory / BYTES_PER_GB,
        capability=f"{properties.major}.{properties.minor}",
        torch_cuda=torch_cuda,
        arch_list=" ".join(torch.cuda.get_arch_list()),
    )
