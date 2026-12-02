"""The smoke test of a GPU job of v2 (v2-s1-m2, part A; torch side).

One job on the GPU profile, before any benchmark. Each check is one row of
{state}/results/gpu_smoke.csv (check, value, ok):

    runtime        the runtime record: device, accelerator, torch build, CUDA version
    cuda           torch sees CUDA; the GPU's name, memory and compute capability
    kernels        the torch build has kernels for that compute capability (sm_XY)
    product        a float32 matrix product on the GPU equals the CPU's (allclose)
    driver         nvidia-smi's GPU name and driver version (reported only)
    implicit_gpu   whether implicit's GPU module runs here (implicit.gpu.HAS_CUDA, a
                   tiny fit); reported, not required: without it the ALS fit stays on
                   the CPU (the user's instruction for part A)
    mount          the inputs are readable through the mount

The required checks are every check but driver and implicit_gpu. A failed required
check means the GPU image does not work: the milestone stops there.
"""

import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy import sparse

from hmrec.gpu_compute.device import cuda_report
from hmrec.paths import RecallDiagnosisPaths
from hmrec.v2_runtime import CUDA_DEVICE, V2Runtime

REPORTED_ONLY = ("driver", "implicit_gpu")
PRODUCT_SIZE = 512
NVIDIA_SMI = ("nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader")


@dataclass(frozen=True)
class Check:
    """One check of the smoke test.

    Attributes:
        name: The check (see the module docstring).
        value: What was found, as text.
        ok: Whether it passed.
    """

    name: str
    value: str
    ok: bool


def check_runtime(runtime: V2Runtime) -> Check:
    """The runtime record says cuda, an accelerator and a CUDA build of torch."""
    fields = runtime.device_columns()
    value = ", ".join(f"{key}={text}" for key, text in fields.items())
    ok = (
        runtime.device == CUDA_DEVICE
        and runtime.accelerator_count > 0
        and runtime.cuda_version != "none"
    )
    return Check("runtime", value, ok)


def check_cuda_and_kernels() -> list[Check]:
    """Check that CUDA is seen and that the build has kernels for the device's capability."""
    report = cuda_report()
    cuda = Check(
        "cuda",
        f"available={report.available}, devices={report.device_count}, name={report.name}, "
        f"memory_gb={report.total_memory_gb:.2f}, capability={report.capability}, "
        f"torch_cuda={report.torch_cuda}",
        report.available,
    )
    wanted = "sm_" + report.capability.replace(".", "")
    kernels = Check(
        "kernels",
        f"needs {wanted}; build has {report.arch_list}",
        wanted in report.arch_list.split(),
    )
    return [cuda, kernels]


def check_product() -> Check:
    """A float32 product on the GPU against the CPU's (rtol 1e-4, atol 1e-3)."""
    generator = torch.Generator().manual_seed(0)
    left = torch.rand(PRODUCT_SIZE, 64, generator=generator)
    right = torch.rand(64, PRODUCT_SIZE, generator=generator)
    on_cpu = left @ right
    on_gpu = (left.cuda() @ right.cuda()).cpu()
    largest = float((on_cpu - on_gpu).abs().max())
    return Check(
        "product",
        f"largest difference {largest:.3e}",
        bool(torch.allclose(on_cpu, on_gpu, rtol=1e-4, atol=1e-3)),
    )


def check_driver(run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run) -> Check:
    """nvidia-smi's view of the GPU (reported only; the image may not have the tool)."""
    try:
        completed = run(NVIDIA_SMI, capture_output=True, text=True, check=False)
    except FileNotFoundError:  # the tool comes with the host's driver; its absence is a finding
        return Check("driver", "nvidia-smi not found", False)
    return Check(
        "driver", (completed.stdout or completed.stderr).strip(), completed.returncode == 0
    )


def check_implicit_gpu() -> Check:
    """Whether implicit's GPU model runs: HAS_CUDA, then a tiny fit (reported only).

    Its failure is caught on purpose: this check exists to report whether the GPU
    module loads, and a failure only keeps the ALS fit on the CPU.
    """
    try:
        import implicit.gpu  # noqa: PLC0415  (loaded only by the GPU smoke test)
        from implicit.gpu.als import AlternatingLeastSquares  # noqa: PLC0415
    except Exception as error:  # noqa: BLE001  (any import failure is the finding itself)
        return Check("implicit_gpu", f"import failed: {type(error).__name__}: {error}", False)
    if not implicit.gpu.HAS_CUDA:
        return Check("implicit_gpu", "implicit.gpu.HAS_CUDA is False", False)
    try:
        matrix = sparse.random(60, 40, density=0.1, format="csr", dtype=np.float32, rng=0)
        model = AlternatingLeastSquares(factors=8, iterations=2, random_state=0)
        model.fit(matrix, show_progress=False)
        factors = model.to_cpu().item_factors
    except Exception as error:  # noqa: BLE001  (a failing GPU fit is the finding itself)
        return Check(
            "implicit_gpu", f"HAS_CUDA, but a fit failed: {type(error).__name__}: {error}", False
        )
    return Check(
        "implicit_gpu",
        f"HAS_CUDA, a fit gave {factors.shape} finite={np.isfinite(factors).all()}",
        True,
    )


def check_mount(paths: RecallDiagnosisPaths) -> Check:
    """The inputs are readable through the mount: the first MB of the transactions file."""
    file = paths.transactions_file
    with file.open("rb") as handle:
        head = handle.read(1024 * 1024)
    return Check("mount", f"read {len(head)} bytes of {Path(file).name}", len(head) > 0)


def smoke_checks(paths: RecallDiagnosisPaths, runtime: V2Runtime) -> list[Check]:
    """Every check, in order. The GPU checks run only where torch sees CUDA."""
    checks = [check_runtime(runtime), *check_cuda_and_kernels()]
    if checks[1].ok:
        checks.append(check_product())
    else:
        checks.append(Check("product", "not run: no CUDA device", False))
    return [*checks, check_driver(), check_implicit_gpu(), check_mount(paths)]


def required_passed(checks: list[Check]) -> bool:
    """True if every required check passed (driver and implicit_gpu are reported only)."""
    return all(check.ok for check in checks if check.name not in REPORTED_ONLY)
