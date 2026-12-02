"""The smoke test's checks on a CPU (hmrec.gpu_compute.smoke; v2-s1-m2).

ci has no GPU: here the checks must report that CUDA is missing and the required checks
fail, as they would for a GPU job whose image does not work. The GPU path itself is
exercised by the smoke job.
"""

import subprocess
from pathlib import Path

import torch

from hmrec.gpu_compute.device import cuda_report, gpu_peak_memory_gb, torch_device
from hmrec.gpu_compute.settings import DriverSettings
from hmrec.gpu_compute.smoke import (
    Check,
    check_cuda_and_kernels,
    check_driver,
    check_driver_files,
    check_implicit_gpu,
    check_runtime,
    required_passed,
)
from hmrec.v2_runtime import ProcessResources, TorchBuild, load_v2_runtime_config, runtime_from

RESOURCES = ProcessResources(logical_cpus=8, usable_cpus=8, cpu_quota=None, memory_total_gb=29.0)
DIGEST = "sha256:" + "ab" * 32


def _runtime(machine: str, device: str, build: TorchBuild):  # noqa: ANN202  (a test helper)
    environment = {
        "HMREC_V2_THREADS": "all",
        "HMREC_V2_MACHINE_TYPE": machine,
        "HMREC_IMAGE_DIGEST": DIGEST,
        "HMREC_V2_DEVICE": device,
    }
    runtime = runtime_from(environment, load_v2_runtime_config(), RESOURCES, build)
    assert runtime is not None
    return runtime


def test_the_runtime_check_needs_cuda_an_accelerator_and_a_cuda_build() -> None:
    gpu = _runtime("n1-standard-8", "cuda", TorchBuild("2.15.0+cu132", "13.2"))
    assert check_runtime(gpu).ok
    assert "accelerator=NVIDIA_TESLA_T4" in check_runtime(gpu).value
    cpu = _runtime("c4-highcpu-16", "cpu", TorchBuild("2.15.0+cpu", None))
    assert not check_runtime(cpu).ok
    # A CPU process gets the CPU device; there is no GPU memory to measure.
    assert (
        torch_device(cpu) == torch.device("cpu") and gpu_peak_memory_gb(torch.device("cpu")) == 0.0
    )


def test_without_cuda_the_required_checks_fail() -> None:
    if torch.cuda.is_available():  # a laptop or a runner with a GPU would see one
        return
    report = cuda_report()
    assert not report.available and report.device_count == 0
    cuda, kernels = check_cuda_and_kernels()
    assert not cuda.ok and not kernels.ok
    # implicit's GPU module: on this CPU build it cannot run (no rmm, no CUDA).
    assert not check_implicit_gpu().ok
    checks = [Check("runtime", "", True), cuda, kernels, Check("driver", "", False)]
    assert not required_passed(checks)
    assert required_passed([Check("runtime", "", True), Check("implicit_gpu", "", False)])


def test_the_driver_check_reports_nvidia_smi_or_its_absence() -> None:
    bin_folder = Path("/usr/local/nvidia/bin")
    called: list[str] = []

    def on_path(command: tuple[str, ...], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        called.append(command[0])
        return subprocess.CompletedProcess([], 0, "Tesla T4, 580.65.06, 15360 MiB\n", "")

    def in_bin_folder(
        command: tuple[str, ...], **_kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        # The first smoke test: nvidia-smi was not on PATH; the driver's bin folder is tried.
        if command[0] == "nvidia-smi":
            raise FileNotFoundError("nvidia-smi")
        return subprocess.CompletedProcess([], 0, "Tesla T4, 580.65.06, 15360 MiB\n", "")

    def absent(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError("nvidia-smi")

    expected = Check("driver", "nvidia-smi: Tesla T4, 580.65.06, 15360 MiB", True)
    assert check_driver(bin_folder, on_path) == expected and called == ["nvidia-smi"]
    found = check_driver(bin_folder, in_bin_folder)
    assert found == Check(
        "driver", "/usr/local/nvidia/bin/nvidia-smi: Tesla T4, 580.65.06, 15360 MiB", True
    )
    assert check_driver(bin_folder, absent) == Check(
        "driver", "nvidia-smi not found on PATH or in /usr/local/nvidia/bin", False
    )


def test_the_driver_files_check_looks_for_libcuda_and_reports_the_variables(
    tmp_path: Path,
) -> None:
    with_library = tmp_path / "lib64"
    with_library.mkdir()
    (with_library / "libcuda.so.1").write_bytes(b"")
    missing = tmp_path / "lib"
    driver = DriverSettings(library_folders=(with_library, missing), bin_folder=tmp_path / "bin")
    environment = {"LD_LIBRARY_PATH": f"{with_library}:{missing}", "NVIDIA_VISIBLE_DEVICES": "all"}
    check = check_driver_files(driver, environment)
    assert check.name == "driver_files" and check.ok
    assert f"{with_library}: exists=True, libcuda.so.1=True" in check.value
    assert f"{missing}: exists=False, libcuda.so.1=False" in check.value
    assert "NVIDIA_VISIBLE_DEVICES=all" in check.value
    assert "NVIDIA_DRIVER_CAPABILITIES=(unset)" in check.value
    # No folder holds the driver's library: the check says so. It is reported only, so it
    # does not fail the smoke test by itself (torch's own CUDA check does).
    nothing = DriverSettings(library_folders=(missing,), bin_folder=tmp_path / "bin")
    assert not check_driver_files(nothing, {}).ok
    assert required_passed([check_driver_files(nothing, {})])
