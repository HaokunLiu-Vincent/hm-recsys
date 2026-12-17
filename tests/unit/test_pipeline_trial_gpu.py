"""What the trial's GPU task records of the GPU (v2-s6-m0). Torch side; no GPU is needed."""

import subprocess
from collections.abc import Sequence

from hmrec.pipeline_trial.gpu import NOT_FOUND, gpu_fields, nvidia_smi_line


def answer(code: int, output: str) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=[], returncode=code, stdout=output, stderr="")


def test_the_driver_line_is_the_first_line_of_nvidia_smi() -> None:
    def runner(command: Sequence[str]) -> subprocess.CompletedProcess[str]:
        assert command[0] == "nvidia-smi"
        return answer(0, "Tesla T4, 550.90.07\n")

    assert nvidia_smi_line(runner) == "Tesla T4, 550.90.07"


def test_a_missing_or_failing_nvidia_smi_is_recorded() -> None:
    def missing(command: Sequence[str]) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError(command[0])

    assert nvidia_smi_line(missing) == NOT_FOUND
    assert nvidia_smi_line(lambda command: answer(9, "")) == "exit 9"
    assert nvidia_smi_line(lambda command: answer(0, "")) == "no output"


def test_the_fields_on_a_machine_without_a_gpu() -> None:
    fields = gpu_fields(lambda command: answer(0, "Tesla T4, 550.90.07\n"))
    assert set(fields) == {
        "cuda_available",
        "cuda_devices",
        "cuda_device_name",
        "torch_cuda",
        "nvidia_smi",
    }
    if not fields["cuda_available"]:
        assert fields["cuda_devices"] == 0
        assert fields["cuda_device_name"] == "none"
