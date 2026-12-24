from __future__ import annotations

import argparse
import unittest

from emperor.augmentations.adaptive_parameters import (
    BroadcastSumMaskConfig,
    OuterProductMaskConfig,
    WeightNormalizationOptions,
    WeightNormalizationPositionOptions,
)
from model_runtime.inspection import configuration_schema, search_space_schema
from model_runtime.packages import ConfigValueError, RuntimeDefaultsError
from models.catalog import MODEL_CATALOG, model_package
from models.config_overrides import (
    add_config_override_arguments,
    extract_config_overrides,
    parse_search_set,
)

_MLP_MIXER_PACKAGES = (
    "mlp_mixer/linear",
    "mlp_mixer/linear_adaptive",
    "mlp_mixer/expert_linear",
    "mlp_mixer/expert_linear_adaptive",
)


class ModelPackageSearchCompatibilityContractTests(unittest.TestCase):
    def test_broadcast_sum_mask_is_selectable_where_outer_product_mask_is_available(
        self,
    ) -> None:
        for package in MODEL_CATALOG.values():
            spec = package.runtime_defaults_spec
            if OuterProductMaskConfig not in spec.configuration_values():
                continue
            with self.subTest(package=package.catalog_key):
                choices = {
                    field.key: field.choices
                    for field in configuration_schema(package).fields
                    if "OuterProductMaskConfig" in field.choices
                }
                mask_keys = {
                    key
                    for key in spec.supported_keys
                    if key.endswith("ROW_MASK_OPTION")
                }
                self.assertTrue(mask_keys)
                self.assertTrue(mask_keys <= choices.keys())
                for key, available in choices.items():
                    self.assertIn("BroadcastSumMaskConfig", available)
                    self.assertIs(
                        spec.parse_value(key, "BroadcastSumMaskConfig"),
                        BroadcastSumMaskConfig,
                    )
                    self.assertEqual(
                        parse_search_set(
                            package, f"{key.lower()}=BroadcastSumMaskConfig"
                        ),
                        (key.lower(), [BroadcastSumMaskConfig]),
                    )

    def test_weight_normalization_has_nullable_method_and_retains_placement(
        self,
    ) -> None:
        package = model_package("linears/linear_adaptive")
        assert package is not None
        method_key = "WEIGHT_NORMALIZATION_OPTION"
        position_key = "WEIGHT_NORMALIZATION_POSITION_OPTION"

        fields = {field.key: field for field in configuration_schema(package).fields}
        method = fields[method_key]
        self.assertEqual(method.value_type, "enum")
        self.assertTrue(method.nullable)
        self.assertIsNone(method.default)
        self.assertEqual(
            method.choices,
            ("CLAMP", "L2_SCALE", "SOFT_CLAMP", "RMS", "SIGMOID_SCALE", "SOFTSIGN"),
        )
        self.assertIn("DISABLED", fields[position_key].choices)

        axes = {axis.key: axis for axis in search_space_schema(package).axes}
        self.assertEqual(axes[method_key].value_type, "enum")
        self.assertEqual(
            axes[method_key].values,
            (None, "CLAMP", "L2_SCALE", "SOFT_CLAMP", "RMS", "SIGMOID_SCALE"),
        )

        parser = argparse.ArgumentParser()
        argument_keys = add_config_override_arguments(parser, package)
        args = parser.parse_args(
            [
                "--input-layer-weight-normalization-option",
                "None",
                "--input-layer-weight-normalization-position-option",
                "DISABLED",
                "--search-set",
                "weight_normalization_option=None,RMS",
            ]
        )
        overrides, search = extract_config_overrides(args, package, argument_keys)
        self.assertEqual(
            overrides,
            {
                "input_layer_weight_normalization_option": None,
                "input_layer_weight_normalization_position_option": (
                    WeightNormalizationPositionOptions.DISABLED
                ),
            },
        )
        self.assertEqual(
            search,
            {"weight_normalization_option": [None, WeightNormalizationOptions.RMS]},
        )
        spec = package.runtime_defaults_spec
        self.assertEqual(
            spec.parse_overrides({"input_layer_weight_normalization_option": None}),
            {"input_layer_weight_normalization_option": None},
        )
        with self.assertRaisesRegex(
            RuntimeDefaultsError, "unknown WeightNormalizationOptions"
        ):
            spec.parse_overrides({method_key: "DISABLED"})
        with self.assertRaisesRegex(
            ConfigValueError, "unknown WeightNormalizationOptions"
        ):
            parse_search_set(package, "weight_normalization_option=DISABLED")

    def test_advertised_patch_sizes_build_for_every_declared_dataset(self) -> None:
        failures: list[str] = []
        for catalog_key in _MLP_MIXER_PACKAGES:
            package = model_package(catalog_key)
            self.assertIsNotNone(package)
            assert package is not None
            patch_sizes = package.search_metadata["SEARCH_SPACE_IMAGE_PATCH_SIZE"]
            datasets = {
                dataset
                for task_datasets in package.dataset_metadata.values()
                for dataset in task_datasets
            }
            for dataset in datasets:
                for patch_size in patch_sizes:
                    try:
                        package.build_configuration(
                            dataset=dataset,
                            config_overrides={"image_patch_size": patch_size},
                        )
                    except (TypeError, ValueError) as error:
                        failures.append(
                            f"{catalog_key}:{dataset.__name__}:{patch_size}: {error}"
                        )

        self.assertEqual([], failures, "\n" + "\n".join(failures))

    def test_large_cifar_patch_remains_available_as_a_custom_override(self) -> None:
        for catalog_key in _MLP_MIXER_PACKAGES:
            package = model_package(catalog_key)
            self.assertIsNotNone(package)
            assert package is not None
            cifar10 = next(
                dataset
                for task_datasets in package.dataset_metadata.values()
                for dataset in task_datasets
                if dataset.__name__ == "Cifar10"
            )
            with self.subTest(model_package=catalog_key):
                configuration = package.build_configuration(
                    dataset=cifar10,
                    config_overrides={"image_patch_size": 16},
                )
                experiment_config = configuration.experiment_config
                self.assertIsNotNone(experiment_config)
                assert experiment_config is not None
                self.assertEqual(experiment_config.patch_config.patch_size, 16)


if __name__ == "__main__":
    unittest.main()
