"""The library check of the GPU image (hmrec.gpu_compute.image_check; v2-s1-m2).

ldd is replaced by a function that returns ldd's output for each file, so the tests need
neither Linux nor a GPU image. The outputs are written the way glibc's ldd prints them.
"""

from pathlib import Path

import pytest

from hmrec.gpu_compute.image_check import (
    ELF_MAGIC,
    Unresolved,
    check_libraries,
    is_driver_library,
    library_folders,
    missing_in_ldd,
    shared_libraries,
)

DRIVER_PREFIXES = ("libcuda.so", "libnvidia-", "libcudadebugger.so")

# What the first smoke test's image would have shown for implicit's CUDA extension.
LDD_IMPLICIT_WITHOUT_CURAND = """\
\tlinux-vdso.so.1 (0x00007ffd)
\tlibcublas.so.13 => /app/.venv/lib/python3.12/site-packages/nvidia/cu13/lib/libcublas.so.13
\tlibcurand.so.10 => not found
\tlibcuda.so.1 => not found
\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x00007f00)
"""
LDD_TORCH = """\
\tlibcudart.so.13 => /app/.venv/lib/python3.12/site-packages/nvidia/cu13/lib/libcudart.so.13
\tlibnvidia-ml.so.1 => not found
"""


def _elf(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(ELF_MAGIC + b"\x02\x01\x01")
    return path


def _site_packages(root: Path) -> Path:
    """A small site-packages: two libraries of torch, one of nvidia, implicit's extension."""
    _elf(root / "torch" / "lib" / "libtorch_cuda.so")
    _elf(root / "torch" / "_C.cpython-312-x86_64-linux-gnu.so")
    _elf(root / "nvidia" / "cu13" / "lib" / "libcurand.so.10")
    _elf(root / "implicit" / "gpu" / "_cuda.cpython-312-x86_64-linux-gnu.so")
    # Not libraries: a text file with a .so name, and a symbolic link to a library.
    (root / "torch" / "lib" / "notes.so.txt").write_text("not a library", encoding="utf-8")
    (root / "nvidia" / "cu13" / "lib" / "libcurand.so").symlink_to("libcurand.so.10")
    return root


def test_missing_libraries_are_read_from_ldds_output() -> None:
    assert missing_in_ldd(LDD_IMPLICIT_WITHOUT_CURAND) == ["libcurand.so.10", "libcuda.so.1"]
    assert missing_in_ldd(LDD_TORCH) == ["libnvidia-ml.so.1"]
    assert missing_in_ldd("\tstatically linked\n") == []


def test_only_the_drivers_libraries_are_allowed_to_be_missing() -> None:
    for name in ("libcuda.so.1", "libnvidia-ml.so.1", "libcudadebugger.so.1"):
        assert is_driver_library(name, DRIVER_PREFIXES), name
    for name in ("libcurand.so.10", "libcudart.so.13", "libcublas.so.13"):
        assert not is_driver_library(name, DRIVER_PREFIXES), name


def test_shared_libraries_are_elf_files_without_links(tmp_path: Path) -> None:
    root = _site_packages(tmp_path)
    files = shared_libraries(root, ["torch", "nvidia", "implicit/gpu"])
    names = [str(path.relative_to(root)) for path in files]
    assert names == [
        "torch/_C.cpython-312-x86_64-linux-gnu.so",
        "torch/lib/libtorch_cuda.so",
        "nvidia/cu13/lib/libcurand.so.10",
        "implicit/gpu/_cuda.cpython-312-x86_64-linux-gnu.so",
    ]
    with pytest.raises(ValueError, match="is it installed"):
        shared_libraries(root, ["rmm"])


def test_library_folders_are_the_folders_of_lib_files(tmp_path: Path) -> None:
    root = _site_packages(tmp_path)
    # A stand-in of the driver for linking: its folder is never registered.
    _elf(root / "nvidia" / "cu13" / "lib" / "stubs" / "libcuda.so")
    # implicit/gpu holds only a Python extension module: it names no folder.
    assert library_folders(root, ["torch", "nvidia", "implicit/gpu"], DRIVER_PREFIXES) == [
        root / "nvidia" / "cu13" / "lib",
        root / "torch" / "lib",
    ]


def test_a_folder_with_a_driver_library_is_refused(tmp_path: Path) -> None:
    root = _site_packages(tmp_path)
    _elf(root / "nvidia" / "cu13" / "lib" / "libcuda.so.1")
    with pytest.raises(ValueError, match="named like a library of the NVIDIA driver"):
        library_folders(root, ["nvidia"], DRIVER_PREFIXES)


def test_a_missing_library_that_is_not_the_drivers_fails_the_check(tmp_path: Path) -> None:
    root = _site_packages(tmp_path)
    files = shared_libraries(root, ["torch", "implicit/gpu"])
    outputs = {"_cuda.cpython-312-x86_64-linux-gnu.so": LDD_IMPLICIT_WITHOUT_CURAND}

    def fake_ldd(path: Path) -> str:
        return outputs.get(path.name, LDD_TORCH)

    report = check_libraries(root, files, DRIVER_PREFIXES, ldd=fake_ldd)
    assert report.files == 3
    assert report.unresolved == (
        Unresolved("implicit/gpu/_cuda.cpython-312-x86_64-linux-gnu.so", "libcurand.so.10"),
    )
    assert report.driver_libraries == ("libcuda.so.1", "libnvidia-ml.so.1")


def test_with_every_library_resolved_only_the_drivers_are_listed(tmp_path: Path) -> None:
    root = _site_packages(tmp_path)
    files = shared_libraries(root, ["torch", "nvidia", "implicit/gpu"])
    report = check_libraries(root, files, DRIVER_PREFIXES, ldd=lambda _path: LDD_TORCH)
    assert report.files == 4 and report.unresolved == ()
    assert report.driver_libraries == ("libnvidia-ml.so.1",)
