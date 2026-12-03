# The container image of stage 3 (docs/v1/mlops.md §8.1).
#
# Build it with `make image-build`, never with a bare `docker build`: the Makefile refuses a
# dirty working tree and passes the commit hash, so that the image carries the commit it was
# built from (there is no .git inside an image).
#
# What is NOT in the image: data, models, credentials. Data are mounted (laptop) or read
# from Cloud Storage (cloud). .dockerignore lists what may enter the build at all.
#
# A result computed in this image is NOT bit-identical to the laptop: Linux uses another
# OpenMP runtime (GNU libgomp instead of Homebrew's libomp) and another BLAS (OpenBLAS
# instead of Accelerate). It is accepted by the tolerance of docs/v1/mlops.md §8.3.

# Pinned by digest: the tags are only there for the reader. The digests are those of the
# multi-platform indexes, so the same line builds linux/arm64 (laptop) and linux/amd64 (CI).
FROM ghcr.io/astral-sh/uv:0.13.6@sha256:af22a52f5eafef3d78e551599d405c02df61919d18028f0cea8eda93bc9986d0 AS uv

FROM python:3.12.16-slim-trixie@sha256:5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b

# libgomp1: the GNU OpenMP runtime. The LightGBM wheel does not bring its own and loads this
#           one. Its version is pinned here because another version can change the order of
#           floating-point sums; if Debian replaces this version the build FAILS, which is
#           wanted: the change must be made here, on purpose, and calibrated again.
#           What to do then (docs/v1/decisions.md 2026-11-22): change LIBGOMP_VERSION in a
#           commit of its own, run calibration item D again with the new image, and record
#           both in docs/v1/decisions.md. Never remove the pin to make a build pass.
# git:      the tests of hmrec.git_state build throw-away repositories. The image itself
#           has no .git; its commit comes from the build argument below.
# make:     `make lint` and `make test` run inside the image.
# libatomic1: the prebuilt Node.js that pyright runs on needs it (on arm64 the binary does
#           not start without it). It takes no part in any computation of the project.
ARG LIBGOMP_VERSION=14.2.0-19
RUN apt-get update \
    && apt-get install --yes --no-install-recommends \
        "libgomp1=${LIBGOMP_VERSION}" \
        git \
        make \
        libatomic1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=uv /uv /usr/local/bin/uv

# The process does not run as root. The code and the environment below belong to root, so
# the running process can read them but cannot change them in place.
RUN useradd --create-home --uid 1000 --shell /bin/bash hmrec

WORKDIR /app

# uv: use the Python of the base image (never download one), copy packages into the
# environment (a hard link cannot cross from the build cache into an image layer) and
# compile to bytecode at build time, because /app is read-only for the running user.
ENV UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_NO_CACHE=1

# TORCH_EXTRA: which build of torch the image gets (pyproject.toml, v2-s1-m2). "cpu" is the
# pipeline image, built by CI, the deploy workflow and `make image-build`; "gpu" is the GPU
# image of v2 (CUDA 13.2 and the NVIDIA libraries that build brings, and rmm-cu13 for
# implicit's GPU model), built only by the image workflow. Both come from the same uv.lock;
# the GPU image also gets libquadmath0, the linker cache of its CUDA libraries and the
# library check (the two steps marked "The GPU image only" below).
ARG TORCH_EXTRA=cpu
RUN case "${TORCH_EXTRA}" in cpu|gpu) ;; *) echo "TORCH_EXTRA must be cpu or gpu" >&2; exit 1 ;; esac

# The GPU image only (TORCH_EXTRA=gpu; v2-s1-m2, approved by the user on 2026-12-03):
# libquadmath0, which torch/lib/libgfortran.so.5 of torch's CUDA build needs. The library
# check below found it missing in the second build of the GPU image. It comes from the
# same GCC 14 build as libgomp1, so it takes the same pinned version: if Debian replaces
# that build, both change together (see LIBGOMP_VERSION above). The pipeline image does
# not get it.
RUN if [ "${TORCH_EXTRA}" = "gpu" ]; then \
        apt-get update \
        && apt-get install --yes --no-install-recommends "libquadmath0=${LIBGOMP_VERSION}" \
        && rm -rf /var/lib/apt/lists/*; \
    fi

# Layer 1: the dependencies, exactly as uv.lock pins them (including the dev group: ruff,
# pyright and pytest run inside the image). Only these two files are copied first, so this
# layer is rebuilt only when a dependency changes, not on every code change.
# --group serving: FastAPI and uvicorn. The pipeline does not use them; the tests of the
# recommendation service (M14) run inside this image, as every test does.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --group serving --extra "${TORCH_EXTRA}"

# pyright is a Node.js program. The Python package brings pyright itself but not Node.js,
# and downloads it on first use when it finds none. Install Node.js once here instead
# (with nodeenv, which uv.lock pins as a dependency of pyright), so that `make lint` needs
# no network and uses a fixed version: the one the laptop has. pyright then finds `node`
# on PATH, as it does on the laptop.
ARG NODE_VERSION=26.10.0
RUN /app/.venv/bin/python -m nodeenv --node="${NODE_VERSION}" --prebuilt /opt/node \
    && /opt/node/bin/node --version
ENV PYRIGHT_PYTHON_IGNORE_WARNINGS=1

# Layer 2: the code. .dockerignore decides what "." is: only tracked source folders, never
# data/, artifacts/, .git or .venv.
COPY . .
RUN uv sync --frozen --group serving --extra "${TORCH_EXTRA}"

# The hash of the code tree that was just copied (hmrec.code_tree: src/, scripts/, tests/,
# configs/, docs/ and the top-level project files; not results/). It is stored OUTSIDE
# /app, in a file that belongs to root. At the start of a run hmrec.git_state computes the
# hash again and refuses if it differs: then a folder is mounted over the code, or a file
# was changed, and the image's commit would not describe the code that runs. Run records
# hold the hash next to the commit.
RUN mkdir -p /opt/hmrec \
    && /app/.venv/bin/python scripts/code_tree_hash.py --root /app > /opt/hmrec/code-tree.sha256 \
    && grep --quiet --extended-regexp '^[0-9a-f]{64}$' /opt/hmrec/code-tree.sha256 \
    && chmod 0444 /opt/hmrec/code-tree.sha256

# The GPU image only (TORCH_EXTRA=gpu; v2-s1-m2, after its first smoke test, where
# implicit's CUDA extension could not load libcurand.so.10 on a paid GPU machine):
#   1. register the folders of the CUDA libraries the wheels bring with the dynamic
#      linker, so that a library that is not loaded through torch (implicit's CUDA
#      extension) finds them; torch finds its own through its RPATH;
#   2. FAIL the build if a shared library that torch's CUDA build, implicit's GPU
#      extension or rmm links does not resolve (ldd follows their dependencies into the
#      NVIDIA wheels), except the NVIDIA driver's own libraries, which the host provides
#      at run time (scripts/v2_gpu_image_check.py and configs/v2/gpu_compute.yaml,
#      gpu_image). It needs no GPU.
# The driver's folders are not set here: they belong to the host, so the job spec of a
# GPU job sets them (infra/operate.sh v2-submit). The pipeline image skips this step.
RUN if [ "${TORCH_EXTRA}" = "gpu" ]; then \
        PYTHONDONTWRITEBYTECODE=1 /app/.venv/bin/python scripts/v2_gpu_image_check.py \
            --library-folders > /etc/ld.so.conf.d/hmrec-cuda-wheels.conf \
        && ldconfig \
        && PYTHONDONTWRITEBYTECODE=1 /app/.venv/bin/python scripts/v2_gpu_image_check.py; \
    fi

# The commit this image was built from (docs/v1/mlops.md §8.1). Required: without it the build
# stops here. hmrec.git_state reads the variable instead of asking git.
ARG GIT_COMMIT
RUN echo "${GIT_COMMIT}" | grep --quiet --extended-regexp '^[0-9a-f]{40}$' \
    || (echo "build with --build-arg GIT_COMMIT=\$(git rev-parse HEAD); use make image-build" >&2; exit 1)
LABEL org.opencontainers.image.revision="${GIT_COMMIT}" \
      org.opencontainers.image.title="hmrec" \
      org.opencontainers.image.description="H&M recommendation system: weekly pipeline (stage 3)"

# At run time:
#   HMREC_IMAGE_GIT_COMMIT   the commit of the image, recorded by every run.
#   UV_NO_SYNC               `uv run` uses the environment as built; it never installs.
#   PYTHONDONTWRITEBYTECODE, RUFF_CACHE_DIR, PYTEST_ADDOPTS
#                            /app is read-only for the user, so caches go to /tmp or are off.
# Thread counts are NOT set here: the Makefile sets OMP_NUM_THREADS=6 and the code sets the
# rest from configs/base.yaml, exactly as on the laptop.
ENV HMREC_IMAGE_GIT_COMMIT="${GIT_COMMIT}" \
    HMREC_IMAGE_TORCH_EXTRA="${TORCH_EXTRA}" \
    UV_NO_SYNC=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    RUFF_CACHE_DIR=/tmp/ruff-cache \
    PYTEST_ADDOPTS="-p no:cacheprovider" \
    PATH="/app/.venv/bin:/opt/node/bin:${PATH}"

# Fail the build if pyright cannot start with the Node.js installed above.
USER hmrec
RUN pyright --version

CMD ["python", "scripts/image_info.py", "--side", "lightgbm"]
