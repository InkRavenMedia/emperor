from __future__ import annotations

import tomllib
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPECTED_LICENSE = "CC-BY-NC-4.0"
EXPECTED_LICENSE_FILES = ["LICENSE", "NOTICE"]
MINIMUM_BUILD_REQUIREMENT = "setuptools>=77.0.0"


class DistributionLicenseMetadataTests(unittest.TestCase):
    def setUp(self) -> None:
        with (PROJECT_ROOT / "pyproject.toml").open("rb") as project_file:
            self.config = tomllib.load(project_file)

    def test_distribution_publishes_the_spdx_license_expression(self) -> None:
        project = self.config["project"]
        self.assertEqual(project["license"], EXPECTED_LICENSE)
        self.assertEqual(project["license-files"], EXPECTED_LICENSE_FILES)

    def test_distribution_requires_pep_639_build_support(self) -> None:
        self.assertIn(
            MINIMUM_BUILD_REQUIREMENT, self.config["build-system"]["requires"]
        )

    def test_declared_legal_files_exist_in_the_distribution_root(self) -> None:
        for file_name in self.config["project"]["license-files"]:
            self.assertTrue((PROJECT_ROOT / file_name).is_file(), file_name)


if __name__ == "__main__":
    unittest.main()
