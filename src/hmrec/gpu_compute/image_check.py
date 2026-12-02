"""The library check of the GPU image (v2-s1-m2; docs/proposal.md §7.8).

The first smoke test of v2-s1-m2 paid for a GPU machine to learn that implicit's CUDA
extension could not load libcurand.so.10. This check finds such a gap when the image is
built, without a GPU: inside the built GPU image it runs `ldd` on every shared library
below the checked folders of site-packages (torch's CUDA build, implicit's GPU
extension, rmm) and lists every library that does not resolve. `ldd` follows each
file's dependencies, so the NVIDIA libraries they link are checked through them. Only
the NVIDIA driver's own libraries may be missing (libcuda.so.1 and the libnvidia-*
libraries): the host provides them at run time.

`ldd` resolves the way the loader will at run time: through each file's RPATH or
RUNPATH, LD_LIBRARY_PATH and the linker cache (/etc/ld.so.cache), into which the GPU
image registers the library folders of its wheels (library_folders). A library loaded
with dlopen is outside its view.

The check runs in the Dockerfile (TORCH_EXTRA=gpu), through scripts/v2_gpu_image_check.py,
and fails the build. This module imports neither polars, torch nor lightgbm.
"""

import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

ELF_MAGIC = b"\x7fELF"
NOT_FOUND = "not found"
NOT_DYNAMIC = "not a dynamic executable"
LIBRARY_GLOB = "*.so*"
STUBS_FOLDER = "stubs"


@dataclass(frozen=True)
class Unresolved:
    """A library a file needs and `ldd` could not find.

    Attributes:
        file: The file that needs it, relative to site-packages.
        library: The library's name as the file asks for it, e.g. "libcurand.so.10".
    """

    file: str
    library: str


@dataclass(frozen=True)
class LibraryReport:
    """The result of the check.

    Attributes:
        files: How many shared libraries were checked.
        unresolved: The missing libraries that the host does not provide (must be empty).
        driver_libraries: Names of the driver's libraries that were missing (allowed).
    """

    files: int
    unresolved: tuple[Unresolved, ...]
    driver_libraries: tuple[str, ...]


def is_elf(path: Path) -> bool:
    """True if the file starts with the ELF magic number (a shared library, not text)."""
    with path.open("rb") as handle:
        return handle.read(len(ELF_MAGIC)) == ELF_MAGIC


def shared_libraries(site_packages: Path, folders: Sequence[str]) -> list[Path]:
    """Every ELF file named *.so* below the folders of site-packages, sorted.

    Symbolic links are skipped: the file they point to is checked once.

    Raises:
        ValueError: If a folder does not exist (a package the image should have is not
            installed).
    """
    files: list[Path] = []
    for folder in folders:
        root = site_packages / folder
        if not root.is_dir():
            raise ValueError(f"{folder} is not a folder of {site_packages}: is it installed?")
        for path in sorted(root.rglob(LIBRARY_GLOB)):
            if path.is_file() and not path.is_symlink() and is_elf(path):
                files.append(path)
    return files


def library_folders(
    site_packages: Path, folders: Sequence[str], driver_prefixes: Sequence[str]
) -> list[Path]:
    """The folders that hold a library named lib*.so* below the folders, sorted.

    These are written to /etc/ld.so.conf.d/ in the GPU image, so that a library that is
    not loaded through torch (implicit's CUDA extension) finds the CUDA libraries of the
    wheels. Python extension modules (no "lib" prefix) do not name a folder. A folder
    named "stubs" holds link-time stand-ins of driver libraries and is never registered.

    Raises:
        ValueError: If a folder to register holds a library of the NVIDIA driver: once in
            the linker cache, it could be loaded instead of the host's driver.
    """
    found = {path.parent for path in shared_libraries(site_packages, folders)}
    registered: list[Path] = []
    for folder in sorted(found):
        if folder.name == STUBS_FOLDER or not any(folder.glob("lib*.so*")):
            continue
        for path in sorted(folder.glob("lib*.so*")):
            if is_driver_library(path.name, driver_prefixes):
                raise ValueError(
                    f"{path.relative_to(site_packages)} is named like a library of the NVIDIA "
                    "driver; its folder is not registered with the linker"
                )
        registered.append(folder)
    return registered


def missing_in_ldd(output: str) -> list[str]:
    """The names of the libraries `ldd` printed as "name => not found"."""
    missing: list[str] = []
    for line in output.splitlines():
        name, arrow, target = line.strip().partition("=>")
        if arrow and target.strip() == NOT_FOUND:
            missing.append(name.strip())
    return missing


def is_driver_library(name: str, prefixes: Sequence[str]) -> bool:
    """True for a library of the NVIDIA driver, which the host provides at run time."""
    return any(name.startswith(prefix) for prefix in prefixes)


def run_ldd(path: Path) -> str:
    """The output of `ldd path`.

    Raises:
        RuntimeError: If ldd fails for another reason than a file without dynamic
            dependencies.
    """
    completed = subprocess.run(["ldd", str(path)], capture_output=True, text=True, check=False)
    output = completed.stdout + completed.stderr
    if completed.returncode != 0 and NOT_DYNAMIC not in output:
        raise RuntimeError(f"ldd {path} failed ({completed.returncode}): {output.strip()}")
    return output


def check_libraries(
    site_packages: Path,
    files: Sequence[Path],
    driver_prefixes: Sequence[str],
    ldd: Callable[[Path], str] = run_ldd,
) -> LibraryReport:
    """Run ldd on every file and sort what is missing into the driver's and the rest."""
    unresolved: list[Unresolved] = []
    driver: set[str] = set()
    for path in files:
        for name in missing_in_ldd(ldd(path)):
            if is_driver_library(name, driver_prefixes):
                driver.add(name)
            else:
                unresolved.append(Unresolved(str(path.relative_to(site_packages)), name))
    return LibraryReport(len(files), tuple(unresolved), tuple(sorted(driver)))
