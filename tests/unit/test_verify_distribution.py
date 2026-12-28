from __future__ import annotations

import importlib.util
import json
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _load_verify_distribution():
    name = "_emperor_verify_distribution_tests"
    spec = importlib.util.spec_from_file_location(
        name,
        PROJECT_ROOT / "tools" / "verify_distribution.py",
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load the distribution verifier.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


verify_distribution = _load_verify_distribution()


def _metadata(
    distribution_name: str,
    runtime_requirements: frozenset[str],
    dev_requirements: frozenset[str],
) -> str:
    lines = [
        "Metadata-Version: 2.4",
        f"Name: {distribution_name}",
        "Version: 0.1.0",
        "Provides-Extra: dev",
    ]
    lines.extend(
        f"Requires-Dist: {requirement}" for requirement in sorted(runtime_requirements)
    )
    lines.extend(
        f'Requires-Dist: {requirement}; extra == "dev"'
        for requirement in sorted(dev_requirements)
    )
    return "\n".join(lines) + "\n"


def _without_dependency(
    requirements: frozenset[str],
    dependency_name: str,
) -> frozenset[str]:
    return frozenset(
        requirement
        for requirement in requirements
        if verify_distribution._canonical_dependency_name(requirement)
        != dependency_name
    )


def _write_sdist(path: Path, root_name: str, members: set[str]) -> None:
    with tarfile.open(path, mode="w:gz") as archive:
        for member in sorted(members):
            archive.addfile(tarfile.TarInfo(f"{root_name}/{member}"))


class DistributionMetadataVerificationTests(unittest.TestCase):
    def _root_wheel(
        self,
        root: Path,
        *,
        runtime_requirements: frozenset[str],
        dev_requirements: frozenset[str],
        emperor_source: str = "",
        adapter_target: str = "models.adapter_cli:main",
    ) -> Path:
        wheel = root / "emperor-0.1.0-py3-none-any.whl"
        with zipfile.ZipFile(wheel, mode="w") as archive:
            archive.writestr("emperor/__init__.py", emperor_source)
            archive.writestr("model_runtime/__init__.py", "")
            archive.writestr("models/__init__.py", "")
            archive.writestr(
                "emperor-0.1.0.dist-info/entry_points.txt",
                "[console_scripts]\n"
                "emperor = models.project_cli:main\n"
                f"emperor-project-adapter = {adapter_target}\n",
            )
            archive.writestr(
                "emperor-0.1.0.dist-info/METADATA",
                _metadata(
                    "emperor",
                    runtime_requirements,
                    dev_requirements,
                ),
            )
        return wheel

    def test_root_wheel_records_the_exact_direct_dependency_contract(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            wheel = self._root_wheel(
                Path(temporary),
                runtime_requirements=verify_distribution.ROOT_RUNTIME_REQUIREMENTS,
                dev_requirements=verify_distribution.ROOT_DEV_REQUIREMENTS,
            )

            manifest = verify_distribution._verify_wheel(wheel)

        self.assertEqual(
            manifest["runtime_dependencies"],
            sorted(verify_distribution.ROOT_RUNTIME_DEPENDENCIES),
        )
        self.assertEqual(
            manifest["dev_dependencies"],
            sorted(verify_distribution.ROOT_DEV_DEPENDENCIES),
        )

    def test_no_deps_install_cannot_hide_a_missing_root_declaration(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            wheel = self._root_wheel(
                Path(temporary),
                runtime_requirements=_without_dependency(
                    verify_distribution.ROOT_RUNTIME_REQUIREMENTS,
                    "tokenizers",
                ),
                dev_requirements=verify_distribution.ROOT_DEV_REQUIREMENTS,
            )

            with self.assertRaisesRegex(
                verify_distribution.VerificationError,
                r"missing=\['tokenizers'\]",
            ):
                verify_distribution._verify_wheel(wheel)

    def test_wheel_requires_the_project_adapter_console_target(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            wheel = self._root_wheel(
                Path(temporary),
                runtime_requirements=verify_distribution.ROOT_RUNTIME_REQUIREMENTS,
                dev_requirements=verify_distribution.ROOT_DEV_REQUIREMENTS,
                adapter_target="models.project_cli:main",
            )

            with self.assertRaisesRegex(
                verify_distribution.VerificationError,
                "console scripts",
            ):
                verify_distribution._verify_wheel(wheel)

    def test_requirement_extras_are_part_of_the_wheel_contract(self) -> None:
        dev_requirements = (
            verify_distribution.ROOT_DEV_REQUIREMENTS - {"coverage[toml]>=7.15,<8"}
        ) | {"coverage>=7.15,<8"}
        with tempfile.TemporaryDirectory() as temporary:
            wheel = self._root_wheel(
                Path(temporary),
                runtime_requirements=verify_distribution.ROOT_RUNTIME_REQUIREMENTS,
                dev_requirements=dev_requirements,
            )

            with self.assertRaisesRegex(
                verify_distribution.VerificationError,
                "version/extras contract",
            ):
                verify_distribution._verify_wheel(wheel)

    def test_host_shared_path_cannot_hide_a_new_external_import(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            wheel = self._root_wheel(
                Path(temporary),
                runtime_requirements=verify_distribution.ROOT_RUNTIME_REQUIREMENTS,
                dev_requirements=verify_distribution.ROOT_DEV_REQUIREMENTS,
                emperor_source="import httpx\n",
            )

            with self.assertRaisesRegex(
                verify_distribution.VerificationError,
                r"external modules.*\['httpx'\]",
            ):
                verify_distribution._verify_wheel(wheel)


class SourceDistributionVerificationTests(unittest.TestCase):
    REQUIRED_MEMBERS = {
        ".python-version",
        "LICENSE",
        "MANIFEST.in",
        "NOTICE",
        "README.md",
        "constraints/python-3.13-linux-x86_64-cuda-legacy.txt",
        "env.ps1",
        "mise.toml",
        "package.json",
        "package-lock.json",
        "pyproject.toml",
        "pyrightconfig.json",
        "pyright-model-packages.json",
        "src/emperor/__init__.py",
        "src/model_runtime/__init__.py",
        "src/models/__init__.py",
        "tests/architecture/emperor_behavioral/module-ledger.csv",
        "tests/architecture/model_runtime_coveragerc",
        "tests/contract/fixtures/model-runtime-progress-events.json",
        "tools/emperor_dev.py",
    }

    def test_root_sdist_requires_current_runtime_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            sdist = Path(temporary) / "emperor-0.1.0.tar.gz"
            _write_sdist(sdist, "emperor-0.1.0", self.REQUIRED_MEMBERS)

            manifest = verify_distribution._verify_sdist(sdist)

        self.assertNotIn("docs", manifest)
        self.assertEqual(manifest["emperor"], 1)
        self.assertEqual(manifest["models"], 1)
        self.assertEqual(manifest["model_runtime"], 1)

    def test_root_sdist_rejects_a_missing_setup_input(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            sdist = Path(temporary) / "emperor-0.1.0.tar.gz"
            for missing in (
                "env.ps1",
                "package.json",
                "package-lock.json",
                "tools/emperor_dev.py",
            ):
                with self.subTest(missing=missing):
                    _write_sdist(
                        sdist, "emperor-0.1.0", self.REQUIRED_MEMBERS - {missing}
                    )
                    with self.assertRaises(
                        verify_distribution.VerificationError
                    ) as raised:
                        verify_distribution._verify_sdist(sdist)
                    self.assertIn(missing, str(raised.exception))

    def test_root_sdist_rejects_app_files_and_registrations(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            sdist = Path(temporary) / "emperor-0.1.0.tar.gz"
            for entry in (
                "apps/example/api/pyproject.toml",
                "apps/.example/install.json",
            ):
                with self.subTest(entry=entry):
                    _write_sdist(
                        sdist, "emperor-0.1.0", self.REQUIRED_MEMBERS | {entry}
                    )
                    with self.assertRaisesRegex(
                        verify_distribution.VerificationError,
                        "App files leaked",
                    ):
                        verify_distribution._verify_sdist(sdist)

    def test_distribution_copy_needs_only_framework_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repository = root / "repository"
            for relative_path in self.REQUIRED_MEMBERS:
                source = repository / relative_path
                source.parent.mkdir(parents=True, exist_ok=True)
                source.touch()
            destination = root / "copy"

            verify_distribution._copy_project(repository, destination)

            self.assertEqual(
                {
                    path.relative_to(destination).as_posix()
                    for path in destination.rglob("*")
                    if path.is_file()
                },
                self.REQUIRED_MEMBERS,
            )


class DependencyBridgeVerificationTests(unittest.TestCase):
    def test_rejects_first_party_modules_from_the_host(self) -> None:
        payload = {
            "module_origins": {
                "emperor": "/host/site-packages/emperor/__init__.py",
            },
            "sys_path": [],
        }
        with patch.object(
            verify_distribution,
            "_run",
            return_value=json.dumps(payload),
        ):
            with self.assertRaisesRegex(
                verify_distribution.VerificationError,
                "first-party host packages",
            ):
                verify_distribution._require_dependency_bridge_isolated(
                    Path("/venv/bin/python"),
                    outside=Path("/outside"),
                    repository=Path("/checkout"),
                )

    def test_rejects_checkout_paths(self) -> None:
        payload = {
            "module_origins": {},
            "sys_path": ["/checkout/src"],
        }
        with patch.object(
            verify_distribution,
            "_run",
            return_value=json.dumps(payload),
        ):
            with self.assertRaisesRegex(
                verify_distribution.VerificationError,
                "checkout paths",
            ):
                verify_distribution._require_dependency_bridge_isolated(
                    Path("/venv/bin/python"),
                    outside=Path("/outside"),
                    repository=Path("/checkout"),
                )

    def test_allows_the_host_dependency_bridge(self) -> None:
        payload = {
            "module_origins": {},
            "sys_path": ["/checkout/host-site-packages"],
        }
        with (
            patch.object(
                verify_distribution,
                "_run",
                return_value=json.dumps(payload),
            ),
            patch.object(
                verify_distribution,
                "get_path",
                return_value="/checkout/host-site-packages",
            ),
        ):
            verify_distribution._require_dependency_bridge_isolated(
                Path("/venv/bin/python"),
                outside=Path("/outside"),
                repository=Path("/checkout"),
            )


class DependencyCheckVerificationTests(unittest.TestCase):
    def test_runs_pip_check_in_the_isolated_environment(self) -> None:
        python = Path("/venv/bin/python")
        outside = Path("/outside")
        environment = {"PYTHONSAFEPATH": "1"}
        with (
            patch.object(verify_distribution, "_run") as run,
            patch.object(
                verify_distribution,
                "_isolated_environment",
                return_value=environment,
            ),
        ):
            verify_distribution._pip_check(python, outside)

        run.assert_called_once_with(
            [str(python), "-P", "-m", "pip", "check"],
            cwd=outside,
            env=environment,
        )


class InstalledSmokeVerificationTests(unittest.TestCase):
    def test_builds_the_catalog_model_with_the_canonical_configuration(self) -> None:
        payload = {"model_class": "models.linears.linear.Model"}
        with patch.object(
            verify_distribution,
            "_run",
            side_effect=(
                json.dumps(payload),
                "linears/linear",
                "  --model-type linears/linear",
            ),
        ) as run:
            result = verify_distribution._installed_smoke(
                Path("/venv/bin/python"),
                Path("/outside"),
            )

        smoke_code = run.call_args_list[0].args[0][-1]
        self.assertIn("config = package.build_configuration()", smoke_code)
        self.assertNotIn("build_configurations", smoke_code)
        self.assertEqual(result["cli_types"], ["linears/linear"])
        self.assertEqual(result["project_cli_types"], ["linears/linear"])


if __name__ == "__main__":
    unittest.main()
