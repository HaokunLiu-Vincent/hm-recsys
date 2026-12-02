"""CLI for v2-s1-m2: the library check of the GPU image, at build time (no GPU needed).

Run by the Dockerfile in the GPU image only (TORCH_EXTRA=gpu), as root, before the image
is pushed:

    python scripts/v2_gpu_image_check.py --library-folders > /etc/ld.so.conf.d/<file>
    ldconfig
    python scripts/v2_gpu_image_check.py

--library-folders writes the folders that hold the CUDA libraries of the wheels
(configs/v2/gpu_compute.yaml, gpu_image.library_folders), one per line, for the linker
cache; it fails if one of them holds a library named like the NVIDIA driver's. Without
it, every shared library below gpu_image.checked_folders (torch, implicit's GPU
extension, rmm) is checked with ldd, which follows their dependencies
(hmrec.gpu_compute.image_check): a library that does not resolve, other than the NVIDIA
driver's own, fails the build.

Exit code 0: every library resolves. 1: at least one does not (listed in the log).
"""

import argparse
import logging
import sys
import sysconfig
from pathlib import Path

from hmrec.gpu_compute.image_check import check_libraries, library_folders, shared_libraries
from hmrec.gpu_compute.settings import load_gpu_compute_settings
from hmrec.logging_utils import get_logger, setup_logging
from hmrec.paths import get_paths

LOGGER = get_logger("scripts.v2_gpu_image_check")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="The library check of the GPU image.")
    parser.add_argument(
        "--library-folders",
        action="store_true",
        help="write the library folders of the wheels to standard output, one per line",
    )
    return parser.parse_args()


def main() -> int:
    """Write the library folders, or check every shared library; return the exit code."""
    args = parse_args()
    setup_logging(logging.INFO)
    settings = load_gpu_compute_settings(get_paths().gpu_compute_config_file).gpu_image
    # The site-packages of the interpreter that runs this script: the image's .venv.
    site_packages = Path(sysconfig.get_path("purelib"))
    if args.library_folders:
        folders = library_folders(
            site_packages, settings.library_folders, settings.driver_library_prefixes
        )
        sys.stdout.write("".join(f"{folder}\n" for folder in folders))
        LOGGER.info("%d library folders below %s", len(folders), site_packages)
        return 0
    files = shared_libraries(site_packages, settings.checked_folders)
    report = check_libraries(site_packages, files, settings.driver_library_prefixes)
    LOGGER.info(
        "%d shared libraries checked; missing driver libraries (the host provides them): %s",
        report.files,
        ", ".join(report.driver_libraries) or "none",
    )
    for item in report.unresolved:
        LOGGER.error("%s needs %s, which does not resolve in this image", item.file, item.library)
    if report.unresolved:
        LOGGER.error(
            "%d libraries do not resolve: the GPU image is refused", len(report.unresolved)
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
