"""Static rules of v2's recommendation service (docs/mlops_v2.md §11; AGENTS.md §5, §12).

The service's image (Dockerfile.serving-v2) holds numpy, FastAPI, uvicorn and seven source files,
so:

    1. hmrec.serving_v2 imports only the standard library, numpy, FastAPI, hmrec.serving_release,
       hmrec.serving_set and hmrec.structured_logs; hmrec.serving_release imports only the
       standard library and hmrec.serving_set. No torch, no LightGBM, no polars, no other module
       of the project, and not v1's service hmrec.serving.
    2. The Dockerfile copies exactly those modules, and its build context is an allow-list of
       them; it is pinned like the pipeline image and starts uvicorn without its access log.
    3. No other code imports hmrec.serving_v2: nothing depends on the service.
    4. No customer id can reach a log line: the service writes the route's template.
    5. The image workflow builds and pushes the image on an "image-*" tag, with the same pinned
       actions as the pipeline image; v1's deploy workflow does not touch it.

The files are read as text; nothing of the service is imported. A container image holds neither
Dockerfile nor .github/ (.dockerignore is an allow-list), so the tests that read them have an
explicit branch for that case.
"""

import ast
import os
import sys
from pathlib import Path

import yaml

from hmrec.git_state import IMAGE_COMMIT_VARIABLE

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src" / "hmrec"
SERVING_V2 = SRC / "serving_v2"
SERVICE_MODULES = (SERVING_V2 / "__init__.py", SERVING_V2 / "store.py", SERVING_V2 / "app.py")
LOADER = SRC / "serving_release.py"
BOTTOM_MODULES = (LOADER, SRC / "serving_set.py", SRC / "structured_logs.py")
ALLOWED_THIRD_PARTY = {"numpy", "fastapi"}
ALLOWED_PROJECT = {
    "hmrec.serving_v2",
    "hmrec.serving_release",
    "hmrec.serving_set",
    "hmrec.structured_logs",
}
DOCKERFILE = REPO / "Dockerfile.serving-v2"
IGNORE_FILE = REPO / "Dockerfile.serving-v2.dockerignore"
WORKFLOWS = REPO / ".github" / "workflows"
IMAGE_JOB = "serving-v2-image"
COPIED = [
    "src/hmrec/__init__.py",
    "src/hmrec/serving_release.py",
    "src/hmrec/serving_set.py",
    "src/hmrec/serving_v2/",
    "src/hmrec/structured_logs.py",
]


def imported_modules(path: Path) -> set[str]:
    """The modules a Python file imports ("from a.b import c" gives a.b)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            names.add(node.module)
    return names


def is_project_module(module: str, allowed: set[str]) -> bool:
    """True if `module` is one of `allowed` or inside one of them."""
    return any(module == name or module.startswith(name + ".") for name in allowed)


def in_image() -> bool:
    """True inside a container image: it holds no Dockerfile and no .github/ (an allow-list)."""
    return IMAGE_COMMIT_VARIABLE in os.environ


def test_the_module_list_is_complete() -> None:
    # A new module of the service must be added to SERVICE_MODULES above (and to the image).
    assert sorted(SERVING_V2.glob("*.py")) == sorted(SERVICE_MODULES)


def test_the_service_imports_only_what_its_image_holds() -> None:
    for path in (*SERVICE_MODULES, *BOTTOM_MODULES):
        for module in imported_modules(path):
            top = module.split(".")[0]
            if top in sys.stdlib_module_names or top in ALLOWED_THIRD_PARTY:
                continue
            assert is_project_module(module, ALLOWED_PROJECT), f"{path.name} imports {module}"
    # The loader is a bottom-layer module: the standard library and hmrec.serving_set only.
    for module in imported_modules(LOADER):
        top = module.split(".")[0]
        assert top in sys.stdlib_module_names or module == "hmrec.serving_set", module
    # The bottom-layer modules import neither the service nor FastAPI.
    for path in BOTTOM_MODULES:
        imports = imported_modules(path)
        assert not any(is_project_module(name, {"hmrec.serving_v2", "fastapi"}) for name in imports)


def test_no_other_code_imports_the_service() -> None:
    files = [*SRC.rglob("*.py"), *(REPO / "scripts").glob("*.py")]
    for path in files:
        if SERVING_V2 in path.parents:
            continue
        assert not any(
            is_project_module(name, {"hmrec.serving_v2"}) for name in imported_modules(path)
        ), path


def test_no_customer_id_can_reach_a_log_line() -> None:
    app = (SERVING_V2 / "app.py").read_text(encoding="utf-8")
    # The request line is built from the route's template and from request.state, never from the
    # path or from the customer id.
    log_function = app[app.index("async def log_request(") : app.index("def add_routes(")]
    for forbidden in ("customer_id", "request.url", ".path_params", 'scope["path"]'):
        assert forbidden not in log_function, forbidden
    assert '"route": route_template(request)' in log_function
    for path in (SERVING_V2 / "store.py", LOADER):
        assert "customer_id" not in path.read_text(encoding="utf-8"), path.name


def test_the_image_copies_exactly_the_modules_the_service_imports() -> None:
    if in_image():
        assert not DOCKERFILE.exists()
        return
    text = DOCKERFILE.read_text(encoding="utf-8")
    copies = [line.split()[1:-1] for line in text.splitlines() if line.startswith("COPY src/")]
    assert sorted(source for sources in copies for source in sources) == COPIED
    needed: set[str] = set()
    for path in (*SERVICE_MODULES, *BOTTOM_MODULES):
        needed |= {name for name in imported_modules(path) if name.startswith("hmrec")}
    for module in needed:
        relative = "src/" + module.replace(".", "/")
        assert relative + ".py" in COPIED or relative.startswith("src/hmrec/serving_v2"), module
    # The build context is an allow-list of its own: exactly these files and folders.
    ignore = IGNORE_FILE.read_text(encoding="utf-8")
    rules = [line for line in ignore.splitlines() if line and not line.startswith("#")]
    assert rules[0] == "*"
    let_in = sorted(line[1:] for line in rules if line.startswith("!"))
    assert let_in == sorted(["pyproject.toml", "uv.lock", "src/", "src/hmrec/", *COPIED])


def test_the_image_is_pinned_like_the_pipeline_image_and_starts_without_access_log() -> None:
    if in_image():
        assert not DOCKERFILE.exists()
        return
    text = DOCKERFILE.read_text(encoding="utf-8")
    from_lines = [line for line in text.splitlines() if line.startswith("FROM ")]
    for other in ("Dockerfile", "Dockerfile.serving"):
        other_text = (REPO / other).read_text(encoding="utf-8")
        assert from_lines == [line for line in other_text.splitlines() if line.startswith("FROM ")]
    assert all("@sha256:" in line for line in from_lines) and len(from_lines) == 2
    code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    # Only the dependency group of the service; the project (torch, LightGBM) is not installed.
    assert "uv sync --frozen --no-install-project --only-group serving" in code
    assert code.count("uv sync") == 1 and "apt-get" not in code
    # The commit is required and carried; the process is not root; no access log.
    assert 'HMREC_IMAGE_GIT_COMMIT="${GIT_COMMIT}"' in code and "USER hmrec" in code
    assert 'RUN python -c "import hmrec.serving_v2.app"' in code
    assert '"hmrec.serving_v2.app:create_app_from_environment", "--factory"' in code
    assert '"--no-access-log"' in code


def test_the_image_workflow_builds_the_service_image_of_v2() -> None:
    workflow_file = WORKFLOWS / "image.yml"
    if in_image():
        assert not workflow_file.exists()
        return
    workflow = yaml.safe_load(workflow_file.read_text(encoding="utf-8"))
    # PyYAML reads the key "on" as the boolean True. The same trigger as the other two images.
    assert workflow[True] == {"push": {"tags": ["image-*"]}, "workflow_dispatch": None}
    pipeline_steps = workflow["jobs"]["image"]["steps"]
    steps = workflow["jobs"][IMAGE_JOB]["steps"]
    # The same actions at the same commits as the pipeline image (each pinned by commit hash;
    # tests/unit/test_infra_rules.py checks those).
    assert [step["uses"] for step in steps if "uses" in step] == [
        step["uses"] for step in pipeline_steps if "uses" in step
    ]
    build = next(step for step in steps if step.get("id") == "build")["with"]
    pipeline_build = next(step for step in pipeline_steps if step.get("id") == "build")["with"]
    assert build["file"] == "Dockerfile.serving-v2"
    assert (build["context"], build["platforms"]) == (".", "linux/amd64")
    assert build["build-args"] == pipeline_build["build-args"]
    assert build["push"] is True and build["provenance"] is False
    assert build["tags"] == (
        "${{ secrets.GCP_IMAGE_REPOSITORY }}-serving-v2:${{ steps.commit.outputs.sha }}"
    )
    # Its own cache scope: neither the pipeline image's cache nor v1's service image's.
    assert build["cache-from"] == "type=gha,scope=serving-v2"
    assert build["cache-to"] == "type=gha,mode=max,scope=serving-v2"
    # The digest is published as a notice, as the other two digests are.
    publish = steps[-1]
    assert publish["env"]["DIGEST"] == "${{ steps.build.outputs.digest }}"
    assert 'echo "::notice title=serving-v2 image digest::$DIGEST"' in publish["run"]


def test_v1s_deploy_workflow_does_not_touch_the_service_of_v2() -> None:
    deploy_file = WORKFLOWS / "deploy.yml"
    if in_image():
        assert not deploy_file.exists()
        return
    text = deploy_file.read_text(encoding="utf-8")
    assert "serving-v2" not in text and "serving_v2" not in text
