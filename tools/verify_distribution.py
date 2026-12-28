#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import configparser
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import venv
import zipfile
from email.parser import BytesParser
from email.policy import default
from pathlib import Path, PurePosixPath
from sysconfig import get_path

PROJECT_FILES = (
    ".python-version",
    "LICENSE",
    "MANIFEST.in",
    "NOTICE",
    "README.md",
    "env.ps1",
    "mise.toml",
    "package.json",
    "package-lock.json",
    "pyproject.toml",
    "pyrightconfig.json",
    "pyright-model-packages.json",
)
PROJECT_TREES = (
    "constraints",
    "src",
    "tests",
    "tools",
)
IGNORED_TREE_NAMES = (
    "__pycache__",
    "*.pyc",
    "*.pyo",
    ".pytest_cache",
    ".ruff_cache",
    "build",
    "*.egg-info",
)
ROOT_RUNTIME_DEPENDENCIES = frozenset(
    {
        "datasets",
        "filelock",
        "gymnasium",
        "ipython",
        "lightning",
        "matplotlib",
        "numpy",
        "pillow",
        "scipy",
        "tensorboard",
        "tokenizers",
        "torch",
        "torchmetrics",
        "torchtext",
        "torchvision",
    }
)
ROOT_DEV_DEPENDENCIES = frozenset(
    {
        "build",
        "coverage",
        "mutmut",
        "pytest",
        "ruff",
    }
)
ROOT_RUNTIME_REQUIREMENTS = frozenset(
    {
        "Pillow",
        "datasets",
        "filelock>=3.18,<4",
        "gymnasium",
        "ipython",
        "lightning",
        "matplotlib",
        "numpy",
        "scipy",
        "tensorboard",
        "tokenizers",
        "torch",
        "torchmetrics",
        "torchtext==0.6.0",
        "torchvision",
    }
)
ROOT_DEV_REQUIREMENTS = frozenset(
    {
        "build>=1.2,<2",
        "coverage[toml]>=7.15,<8",
        "mutmut>=3.6,<4",
        "pytest>=9,<10",
        "ruff>=0.8,<0.14",
    }
)
ROOT_IMPORT_DEPENDENCIES = {
    "IPython": "ipython",
    "PIL": "pillow",
    "datasets": "datasets",
    "filelock": "filelock",
    "gymnasium": "gymnasium",
    "lightning": "lightning",
    "matplotlib": "matplotlib",
    "numpy": "numpy",
    "scipy": "scipy",
    "tensorboard": "tensorboard",
    "tokenizers": "tokenizers",
    "torch": "torch",
    "torchmetrics": "torchmetrics",
    "torchtext": "torchtext",
    "torchvision": "torchvision",
}
_DEPENDENCY_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*")
_EXTRA_MARKER = re.compile(r"\bextra\s*==\s*(['\"])(?P<extra>[^'\"]+)\1")
FIRST_PARTY_IMPORT_NAMES = (
    "emperor",
    "model_runtime",
    "models",
)


class VerificationError(RuntimeError):
    """Raised when an artifact or installed-behavior contract is violated."""


def _canonical_dependency_name(requirement: str) -> str:
    match = _DEPENDENCY_NAME.match(requirement)
    if match is None:
        raise VerificationError(f"Invalid Requires-Dist value: {requirement!r}")
    return re.sub(r"[-_.]+", "-", match.group(0)).lower()


def _normalize_marker(marker: str) -> str:
    return re.sub(r"\s+", " ", marker.replace("'", '"')).strip()


def _requirement_contract(
    requirement: str,
    *,
    strip_extra_marker: bool,
) -> str:
    requirement_body, separator, marker = requirement.partition(";")
    name_match = _DEPENDENCY_NAME.match(requirement_body)
    if name_match is None:
        raise VerificationError(f"Invalid dependency requirement: {requirement!r}")
    name = _canonical_dependency_name(requirement_body)
    remainder = requirement_body[name_match.end() :].strip()

    extras: tuple[str, ...] = ()
    if remainder.startswith("["):
        extras_end = remainder.find("]")
        if extras_end == -1:
            raise VerificationError(f"Invalid dependency extras: {requirement!r}")
        extras = tuple(
            sorted(
                extra.strip().lower()
                for extra in remainder[1:extras_end].split(",")
                if extra.strip()
            )
        )
        remainder = remainder[extras_end + 1 :].strip()

    specifiers = tuple(
        sorted(specifier.strip() for specifier in remainder.split(",") if specifier)
    )
    normalized_marker = _normalize_marker(marker) if separator else ""
    if strip_extra_marker and normalized_marker:
        extra_match = _EXTRA_MARKER.search(normalized_marker)
        if extra_match is None:
            raise VerificationError(
                f"Development dependency is missing its extra marker: {requirement!r}"
            )
        normalized_marker = (
            normalized_marker[: extra_match.start()]
            + normalized_marker[extra_match.end() :]
        ).strip()
        normalized_marker = re.sub(
            r"^(?:and|or)\s+|\s+(?:and|or)$",
            "",
            normalized_marker,
        ).strip()

    return "|".join(
        (
            name,
            f"extras={','.join(extras)}",
            f"specifiers={','.join(specifiers)}",
            f"marker={normalized_marker}",
        )
    )


def _wheel_dependency_groups(
    archive: zipfile.ZipFile,
    *,
    distribution_name: str,
) -> tuple[
    frozenset[str],
    frozenset[str],
    frozenset[str],
    frozenset[str],
]:
    metadata_members = [
        name for name in archive.namelist() if name.endswith(".dist-info/METADATA")
    ]
    if len(metadata_members) != 1:
        raise VerificationError(
            f"Expected one wheel METADATA file, found {metadata_members!r}."
        )
    metadata = BytesParser(policy=default).parsebytes(archive.read(metadata_members[0]))
    actual_name = re.sub(
        r"[-_.]+",
        "-",
        str(metadata.get("Name", "")).strip(),
    ).lower()
    expected_name = re.sub(r"[-_.]+", "-", distribution_name).lower()
    if actual_name != expected_name:
        raise VerificationError(
            "Wheel METADATA distribution name differs from the expected "
            f"distribution: expected={expected_name!r}, actual={actual_name!r}."
        )

    runtime_dependencies: set[str] = set()
    dev_dependencies: set[str] = set()
    runtime_requirements: set[str] = set()
    dev_requirements: set[str] = set()
    for requirement in metadata.get_all("Requires-Dist", []):
        dependency_name = _canonical_dependency_name(requirement)
        extra_match = _EXTRA_MARKER.search(requirement)
        if extra_match is None:
            runtime_dependencies.add(dependency_name)
            runtime_requirements.add(requirement)
            continue
        extra = extra_match.group("extra")
        if extra != "dev":
            raise VerificationError(
                f"Unexpected dependency extra {extra!r}: {requirement!r}"
            )
        dev_dependencies.add(dependency_name)
        dev_requirements.add(requirement)
    return (
        frozenset(runtime_dependencies),
        frozenset(dev_dependencies),
        frozenset(runtime_requirements),
        frozenset(dev_requirements),
    )


def _wheel_imported_dependencies(
    archive: zipfile.ZipFile,
    *,
    package_prefixes: tuple[str, ...],
    first_party_imports: frozenset[str],
    import_dependencies: dict[str, str],
) -> frozenset[str]:
    imported_dependencies: set[str] = set()
    unmapped_imports: set[str] = set()
    for member_name in archive.namelist():
        if not member_name.endswith(".py") or not member_name.startswith(
            package_prefixes
        ):
            continue
        source = archive.read(member_name).decode("utf-8")
        tree = ast.parse(source, member_name)
        imported_modules: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported_modules.update(
                    alias.name.partition(".")[0] for alias in node.names
                )
            elif (
                isinstance(node, ast.ImportFrom)
                and node.level == 0
                and node.module is not None
            ):
                imported_modules.add(node.module.partition(".")[0])
        for module_name in imported_modules:
            if (
                module_name in sys.stdlib_module_names
                or module_name in first_party_imports
            ):
                continue
            dependency_name = import_dependencies.get(module_name)
            if dependency_name is None:
                unmapped_imports.add(module_name)
            else:
                imported_dependencies.add(dependency_name)
    if unmapped_imports:
        raise VerificationError(
            "Wheel source imports external modules without a declared "
            f"distribution mapping: {sorted(unmapped_imports)}"
        )
    return frozenset(imported_dependencies)


def _verify_direct_dependencies(
    archive: zipfile.ZipFile,
    *,
    distribution_name: str,
    expected_runtime: frozenset[str],
    expected_dev: frozenset[str],
    expected_runtime_requirements: frozenset[str],
    expected_dev_requirements: frozenset[str],
    package_prefixes: tuple[str, ...],
    first_party_imports: frozenset[str],
    import_dependencies: dict[str, str],
) -> dict[str, list[str]]:
    (
        runtime_dependencies,
        dev_dependencies,
        runtime_requirements,
        dev_requirements,
    ) = _wheel_dependency_groups(archive, distribution_name=distribution_name)
    if runtime_dependencies != expected_runtime:
        raise VerificationError(
            f"{distribution_name} runtime dependencies differ from the direct "
            "dependency contract: "
            f"missing={sorted(expected_runtime - runtime_dependencies)}, "
            f"unexpected={sorted(runtime_dependencies - expected_runtime)}."
        )
    if dev_dependencies != expected_dev:
        raise VerificationError(
            f"{distribution_name} dev dependencies differ from the direct "
            "dependency contract: "
            f"missing={sorted(expected_dev - dev_dependencies)}, "
            f"unexpected={sorted(dev_dependencies - expected_dev)}."
        )
    actual_runtime_contracts = {
        _requirement_contract(requirement, strip_extra_marker=False)
        for requirement in runtime_requirements
    }
    expected_runtime_contracts = {
        _requirement_contract(requirement, strip_extra_marker=False)
        for requirement in expected_runtime_requirements
    }
    actual_dev_contracts = {
        _requirement_contract(requirement, strip_extra_marker=True)
        for requirement in dev_requirements
    }
    expected_dev_contracts = {
        _requirement_contract(requirement, strip_extra_marker=False)
        for requirement in expected_dev_requirements
    }
    if actual_runtime_contracts != expected_runtime_contracts:
        missing_runtime_contracts = sorted(
            expected_runtime_contracts - actual_runtime_contracts
        )
        unexpected_runtime_contracts = sorted(
            actual_runtime_contracts - expected_runtime_contracts
        )
        raise VerificationError(
            f"{distribution_name} runtime requirement metadata differs from "
            "the version/extras/marker contract: "
            f"missing={missing_runtime_contracts}, "
            f"unexpected={unexpected_runtime_contracts}."
        )
    if actual_dev_contracts != expected_dev_contracts:
        raise VerificationError(
            f"{distribution_name} dev requirement metadata differs from the "
            "version/extras contract: "
            f"missing={sorted(expected_dev_contracts - actual_dev_contracts)}, "
            f"unexpected={sorted(actual_dev_contracts - expected_dev_contracts)}."
        )

    imported_dependencies = _wheel_imported_dependencies(
        archive,
        package_prefixes=package_prefixes,
        first_party_imports=first_party_imports,
        import_dependencies=import_dependencies,
    )
    missing_import_dependencies = imported_dependencies - runtime_dependencies
    if missing_import_dependencies:
        raise VerificationError(
            f"{distribution_name} source imports undeclared direct dependencies: "
            f"{sorted(missing_import_dependencies)}"
        )
    return {
        "runtime_dependencies": sorted(runtime_dependencies),
        "dev_dependencies": sorted(dev_dependencies),
        "imported_dependencies": sorted(imported_dependencies),
    }


def _wheel_console_scripts(archive: zipfile.ZipFile) -> dict[str, str]:
    members = [
        name
        for name in archive.namelist()
        if name.endswith(".dist-info/entry_points.txt")
    ]
    if len(members) != 1:
        raise VerificationError(
            f"Expected one wheel entry_points.txt file, found {members!r}."
        )
    parser = configparser.ConfigParser(interpolation=None)
    parser.optionxform = str
    parser.read_string(archive.read(members[0]).decode("utf-8"))
    if not parser.has_section("console_scripts"):
        raise VerificationError("Wheel has no console_scripts entry-point group.")
    return dict(parser.items("console_scripts"))


def _run(
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str] | None = None,
) -> str:
    completed = subprocess.run(
        command,
        cwd=cwd,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        output = "\n".join(
            part for part in (completed.stdout, completed.stderr) if part
        )
        raise VerificationError(
            f"Command failed ({completed.returncode}): {' '.join(command)}\n{output}"
        )
    return completed.stdout.strip()


def _copy_project(repository: Path, destination: Path) -> None:
    destination.mkdir(parents=True)
    for relative_name in PROJECT_FILES:
        shutil.copy2(repository / relative_name, destination / relative_name)
    for relative_name in PROJECT_TREES:
        shutil.copytree(
            repository / relative_name,
            destination / relative_name,
            ignore=shutil.ignore_patterns(*IGNORED_TREE_NAMES),
        )


def _build_artifacts(source: Path, artifact_root: Path) -> tuple[Path, Path]:
    artifact_root.mkdir()
    build_code = """
from setuptools.build_meta import build_sdist, build_wheel

print(build_wheel('artifacts'))
print(build_sdist('artifacts'))
"""
    _run([sys.executable, "-P", "-c", build_code], cwd=source)
    wheels = sorted((source / "artifacts").glob("*.whl"))
    sdists = sorted((source / "artifacts").glob("*.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        raise VerificationError(
            f"Expected one wheel and one sdist, found {wheels!r} and {sdists!r}."
        )
    wheel = artifact_root / wheels[0].name
    sdist = artifact_root / sdists[0].name
    shutil.copy2(wheels[0], wheel)
    shutil.copy2(sdists[0], sdist)
    return wheel, sdist


def _verify_wheel(wheel: Path) -> dict[str, int | list[str]]:
    with zipfile.ZipFile(wheel) as archive:
        names = [name for name in archive.namelist() if not name.endswith("/")]
        console_scripts = _wheel_console_scripts(archive)
        if console_scripts != {
            "emperor": "models.project_cli:main",
            "emperor-project-adapter": "models.adapter_cli:main",
        }:
            raise VerificationError(
                f"Unexpected Emperor console scripts: {console_scripts}"
            )
        dependency_manifest = _verify_direct_dependencies(
            archive,
            distribution_name="emperor",
            expected_runtime=ROOT_RUNTIME_DEPENDENCIES,
            expected_dev=ROOT_DEV_DEPENDENCIES,
            expected_runtime_requirements=ROOT_RUNTIME_REQUIREMENTS,
            expected_dev_requirements=ROOT_DEV_REQUIREMENTS,
            package_prefixes=("emperor/", "model_runtime/", "models/"),
            first_party_imports=frozenset(FIRST_PARTY_IMPORT_NAMES),
            import_dependencies=ROOT_IMPORT_DEPENDENCIES,
        )

    unexpected = sorted(
        name
        for name in names
        if not (
            name.startswith("emperor/")
            or name.startswith("models/")
            or name.startswith("model_runtime/")
            or (name.startswith("emperor-") and ".dist-info/" in name)
        )
    )
    if unexpected:
        raise VerificationError(f"Unexpected wheel members: {unexpected}")

    executable_tests = sorted(
        name
        for name in names
        if PurePosixPath(name).name.startswith("test") and name.endswith(".py")
    )
    if executable_tests:
        raise VerificationError(f"Tests leaked into wheel: {executable_tests}")

    counts = {
        "emperor": sum(name.startswith("emperor/") for name in names),
        "models": sum(name.startswith("models/") for name in names),
        "model_runtime": sum(name.startswith("model_runtime/") for name in names),
        "metadata": sum(".dist-info/" in name for name in names),
        "total": len(names),
    }
    if any(counts[package] == 0 for package in ("emperor", "models", "model_runtime")):
        raise VerificationError(f"Installable packages missing from wheel: {counts}")
    return {**counts, **dependency_manifest}


def _strip_sdist_root(name: str) -> str:
    parts = PurePosixPath(name).parts
    return PurePosixPath(*parts[1:]).as_posix() if len(parts) > 1 else ""


def _verify_sdist(sdist: Path) -> dict[str, int]:
    with tarfile.open(sdist, mode="r:gz") as archive:
        names = [
            _strip_sdist_root(member.name)
            for member in archive.getmembers()
            if member.isfile()
        ]

    required_prefixes = (
        "src/emperor/",
        "src/models/",
        "src/model_runtime/",
        "tests/",
    )
    missing = [
        prefix
        for prefix in required_prefixes
        if not any(name.startswith(prefix) for name in names)
    ]
    if missing:
        raise VerificationError(f"Source distribution is missing: {missing}")
    required_files = {
        *PROJECT_FILES,
        "constraints/python-3.13-linux-x86_64-cuda-legacy.txt",
        "tests/architecture/emperor_behavioral/module-ledger.csv",
        "tests/architecture/model_runtime_coveragerc",
        "tests/contract/fixtures/model-runtime-progress-events.json",
        "tools/emperor_dev.py",
    }
    missing_files = sorted(required_files.difference(names))
    if missing_files:
        raise VerificationError(
            f"Source distribution is missing required files: {missing_files}"
        )
    app_files = sorted(name for name in names if name.startswith("apps/"))
    if app_files:
        raise VerificationError(
            f"App files leaked into Emperor source distribution: {app_files}"
        )
    return {
        "constraints": sum(name.startswith("constraints/") for name in names),
        "emperor": sum(name.startswith("src/emperor/") for name in names),
        "models": sum(name.startswith("src/models/") for name in names),
        "model_runtime": sum(name.startswith("src/model_runtime/") for name in names),
        "tests": sum(name.startswith("tests/") for name in names),
        "total": len(names),
    }


def _create_environment(path: Path) -> Path:
    venv.EnvBuilder(with_pip=True).create(path)
    python = path / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    environment_site_packages = Path(
        _run(
            [
                str(python),
                "-P",
                "-c",
                "import sysconfig; print(sysconfig.get_path('purelib'))",
            ],
            cwd=path,
        )
    )
    (environment_site_packages / "emperor-verified-dependencies.pth").write_text(
        f"{Path(get_path('purelib')).resolve()}\n",
        encoding="utf-8",
    )
    return python


def _require_dependency_bridge_isolated(
    python: Path,
    *,
    outside: Path,
    repository: Path,
) -> None:
    probe_code = f"""
import importlib.util
import json
import sys

module_origins = {{}}
for module_name in {FIRST_PARTY_IMPORT_NAMES!r}:
    spec = importlib.util.find_spec(module_name)
    module_origins[module_name] = None if spec is None else spec.origin
print(json.dumps({{
    'module_origins': module_origins,
    'sys_path': sys.path,
}}, sort_keys=True))
"""
    payload = json.loads(
        _run(
            [str(python), "-P", "-c", probe_code],
            cwd=outside,
            env=_isolated_environment(),
        ).splitlines()[-1]
    )
    leaked_modules = {
        module_name: origin
        for module_name, origin in payload["module_origins"].items()
        if origin is not None
    }
    if leaked_modules:
        raise VerificationError(
            "The offline dependency bridge exposes first-party host packages "
            f"before artifact installation: {leaked_modules}"
        )

    repository_root = repository.resolve()
    dependency_bridge_root = Path(get_path("purelib")).resolve()
    leaked_paths = []
    for raw_path in payload["sys_path"]:
        if not raw_path:
            continue
        path = Path(raw_path).resolve()
        if path.is_relative_to(repository_root) and path != dependency_bridge_root:
            leaked_paths.append(str(path))
    if leaked_paths:
        raise VerificationError(
            "The isolated verification environment exposes checkout paths: "
            f"{sorted(leaked_paths)}"
        )


def _install_editable(python: Path, source: Path, outside: Path) -> None:
    _run(
        [
            str(python),
            "-P",
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--no-build-isolation",
            "--editable",
            str(source),
        ],
        cwd=outside,
    )


def _install_wheel(python: Path, wheel: Path, outside: Path) -> None:
    _run(
        [str(python), "-P", "-m", "pip", "install", "--no-deps", str(wheel)],
        cwd=outside,
    )


def _pip_check(python: Path, outside: Path) -> None:
    _run(
        [str(python), "-P", "-m", "pip", "check"],
        cwd=outside,
        env=_isolated_environment(),
    )


def _isolated_environment(extra_python_path: Path | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONSAFEPATH"] = "1"
    env["MPLCONFIGDIR"] = tempfile.gettempdir()
    if extra_python_path is None:
        env.pop("PYTHONPATH", None)
    else:
        env["PYTHONPATH"] = str(extra_python_path)
    return env


def _installed_smoke(python: Path, outside: Path) -> dict[str, object]:
    smoke_code = """
import json
from importlib.metadata import version

import emperor
import model_runtime
import models
from model_runtime.inspection import InspectionRequest, inspect_model
from models.catalog import (
    discover_model_identity_payloads,
    discover_model_packages,
    model_package,
)

identities = [package.to_identity_payload() for package in discover_model_packages()]
package = model_package('linears/linear')
config = package.build_configuration()
model = package.build_model(config)
inspection = inspect_model(
    package,
    InspectionRequest(preset='baseline', dataset='Mnist'),
)
print(json.dumps({
    'config_class': f'{type(config).__module__}.{type(config).__qualname__}',
    'emperor_path': emperor.__file__,
    'model_runtime_path': model_runtime.__file__,
    'identities': identities,
    'inspection_nodes': len(inspection.nodes),
    'catalog_matches': discover_model_identity_payloads() == identities,
    'model_class': f'{type(model).__module__}.{type(model).__qualname__}',
    'models_path': models.__file__,
    'version': version('emperor'),
}, sort_keys=True))
"""
    output = _run(
        [str(python), "-P", "-c", smoke_code],
        cwd=outside,
        env=_isolated_environment(),
    )
    payload = json.loads(output.splitlines()[-1])
    cli_types = _run(
        [str(python), "-P", "-m", "models.catalog", "--list-types"],
        cwd=outside,
        env=_isolated_environment(),
    ).splitlines()
    payload["cli_types"] = cli_types
    project_cli_output = _run(
        [str(python.parent / "emperor"), "--list-model-types"],
        cwd=outside,
        env=_isolated_environment(),
    ).splitlines()
    payload["project_cli_types"] = [
        line.removeprefix("  --model-type ")
        for line in project_cli_output
        if line.startswith("  --model-type ")
    ]
    if payload["project_cli_types"] != cli_types:
        raise VerificationError(
            "The installed emperor command does not expose the catalog model types."
        )
    return payload


def _installed_contract(python: Path, outside: Path, test_root: Path) -> None:
    _run(
        [
            str(python),
            "-P",
            "-m",
            "unittest",
            "-f",
            "contract.test_model_package_interface",
            "contract.test_dataset_metadata",
            "unit.test_runs_execution.RunsExecutionTests.test_no_search_plan_executes_exact_run_and_writes_portable_artifacts",
        ],
        cwd=outside,
        env=_isolated_environment(test_root),
    )


def _semantic_payload(payload: dict[str, object]) -> dict[str, object]:
    return {
        key: value
        for key, value in payload.items()
        if key not in {"emperor_path", "model_runtime_path", "models_path"}
    }


def _require_path_under(payload: dict[str, object], root: Path) -> None:
    for key in ("emperor_path", "model_runtime_path", "models_path"):
        installed_path = Path(str(payload[key])).resolve()
        if not installed_path.is_relative_to(root.resolve()):
            raise VerificationError(
                f"{key} resolved outside the expected install: {installed_path}"
            )


def verify(repository: Path) -> dict[str, object]:
    with tempfile.TemporaryDirectory(prefix="emperor-distribution-") as temporary:
        root = Path(temporary)
        build_source = root / "build-source"
        editable_source = root / "editable-source"
        outside = root / "outside"
        outside.mkdir()
        _copy_project(repository, build_source)
        _copy_project(repository, editable_source)

        wheel, sdist = _build_artifacts(build_source, root / "artifacts")
        wheel_manifest = _verify_wheel(wheel)
        sdist_manifest = _verify_sdist(sdist)

        editable_environment = root / "editable-environment"
        regular_environment = root / "regular-environment"
        editable_python = _create_environment(editable_environment)
        regular_python = _create_environment(regular_environment)
        _require_dependency_bridge_isolated(
            editable_python,
            outside=outside,
            repository=repository,
        )
        _require_dependency_bridge_isolated(
            regular_python,
            outside=outside,
            repository=repository,
        )
        _install_editable(editable_python, editable_source, outside)
        _install_wheel(regular_python, wheel, outside)
        _pip_check(editable_python, outside)
        _pip_check(regular_python, outside)

        editable_payload = _installed_smoke(editable_python, outside)
        regular_payload = _installed_smoke(regular_python, outside)
        _installed_contract(editable_python, outside, build_source / "tests")
        _installed_contract(regular_python, outside, build_source / "tests")
        _require_path_under(editable_payload, editable_source)
        _require_path_under(regular_payload, regular_environment)
        if _semantic_payload(editable_payload) != _semantic_payload(regular_payload):
            raise VerificationError(
                "Editable and regular installs differ:\n"
                f"editable={editable_payload}\nregular={regular_payload}"
            )

        return {
            "install_contract": _semantic_payload(editable_payload),
            "installed_contract_tests": 3,
            "installed_dependency_checks": {
                "editable": True,
                "regular": True,
            },
            "sdist_manifest": sdist_manifest,
            "wheel_manifest": wheel_manifest,
        }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build and verify Emperor distributions without downloading dependencies."
        )
    )
    parser.add_argument(
        "--repository",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    args = parser.parse_args()
    result = verify(args.repository.resolve())
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
