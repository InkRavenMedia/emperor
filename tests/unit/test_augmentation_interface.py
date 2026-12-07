import importlib
import json
import subprocess
import sys
import unittest

from emperor.augmentations import adaptive_parameters
from emperor.augmentations.adaptive_parameters import (
    AdaptiveLinearLayerConfig,
    AdaptiveParameterAugmentationConfig,
)
from emperor.augmentations.adaptive_parameters._normalization.base import (
    WeightNormalizationPolicy,
)
from emperor.augmentations.adaptive_parameters._normalization.config import (
    WeightNormalizationConfig,
)
from emperor.augmentations.adaptive_parameters._normalization.options import (
    WeightNormalizationOptions,
    WeightNormalizationPositionOptions,
)

EXPECTED_EXPORTS = (
    "DepthMappingHandlerConfig",
    "DepthMappingLayerStack",
    "DecayConfig",
    "ExponentialDecayConfig",
    "LinearDecayConfig",
    "MultiplicativeDecayConfig",
    "WeightNormalizationPolicy",
    "WeightNormalizationConfig",
    "MatrixWeightsMixtureConfig",
    "MatrixBiasMixtureConfig",
    "MatrixWeightsMixture",
    "MatrixBiasMixture",
    "DiagonallyModulatedLowRankDynamicWeightConfig",
    "LowRankFactorSourceOptions",
    "AttentionGroupingConfig",
    "GroupingConfig",
    "MeanGroupingConfig",
    "MeanStdGroupingConfig",
    "RMSGroupingConfig",
    "SumGroupingConfig",
    "SummaryNormalizationOptions",
    "AdaptiveParameterAugmentationConfig",
    "AdaptiveParameterInputOrderOptions",
    "AdaptiveLinearLayerConfig",
    "DynamicWeightConfig",
    "OuterProductDynamicWeightConfig",
    "LowRankDynamicWeightConfig",
    "HypernetworkDynamicWeightConfig",
    "LayeredWeightedBankDynamicWeightConfig",
    "SoftWeightedBankDynamicWeightConfig",
    "DynamicBiasConfig",
    "AffineTransformDynamicBiasConfig",
    "AdditiveDynamicBiasConfig",
    "MultiplicativeDynamicBiasConfig",
    "GeneratorDynamicBiasConfig",
    "WeightedBankDynamicBiasConfig",
    "DynamicDiagonalConfig",
    "StandardDynamicDiagonalConfig",
    "AntiDynamicDiagonalConfig",
    "CombinedDynamicDiagonalConfig",
    "AxisMaskConfig",
    "WeightInformedScoreAxisMaskConfig",
    "PerAxisScoreMaskConfig",
    "TopSliceAxisMaskConfig",
    "OuterProductMaskConfig",
    "BroadcastSumMaskConfig",
    "DiagonalAxisMaskConfig",
    "BankExpansionFactorOptions",
    "MaskDimensionOptions",
    "WeightNormalizationOptions",
    "WeightNormalizationPositionOptions",
    "AdaptiveParameterGroupingScopeOptions",
    "AdaptiveParameterMonitorCallback",
    "WeightBankUtilizationMonitorCallback",
)


class TestAugmentationPublicInterface(unittest.TestCase):
    def test_interfaces_eagerly_export_public_configuration_and_callbacks(self):
        script = """\
import json
import sys

import emperor.augmentations as augmentations
import emperor.augmentations.adaptive_parameters as adaptive_parameters

expected_eager_modules = (
    "emperor.augmentations.adaptive_parameters._grouping.config",
    "emperor.augmentations.adaptive_parameters._grouping.options",
    "emperor.augmentations.adaptive_parameters._config",
    "emperor.augmentations.adaptive_parameters._options",
    "emperor.augmentations.adaptive_parameters._biases.config",
    "emperor.augmentations.adaptive_parameters._diagonals.config",
    "emperor.augmentations.adaptive_parameters._masks.config",
    "emperor.augmentations.adaptive_parameters._masks.options",
    "emperor.augmentations.adaptive_parameters._normalization.base",
    "emperor.augmentations.adaptive_parameters._normalization.config",
    "emperor.augmentations.adaptive_parameters._normalization.options",
    "emperor.augmentations.adaptive_parameters._weights.config",
    "emperor.augmentations.adaptive_parameters._weights.options",
)
heavy_modules = (
    "emperor.augmentations.adaptive_parameters._grouping.base",
    "emperor.augmentations.adaptive_parameters._grouping.validation",
    "emperor.augmentations.adaptive_parameters._grouping.variants",
    "emperor.augmentations.adaptive_parameters._grouping.variants.attention",
    "emperor.augmentations.adaptive_parameters._grouping.variants.mean",
    "emperor.augmentations.adaptive_parameters._grouping.variants.mean_std",
    "emperor.augmentations.adaptive_parameters._grouping.variants.rms",
    "emperor.augmentations.adaptive_parameters._grouping.variants.sum",
    "emperor.augmentations.adaptive_parameters._augmentation",
    "emperor.augmentations.adaptive_parameters._linear_adapter",
    "emperor.augmentations.adaptive_parameters._validation",
    "emperor.augmentations.adaptive_parameters._biases.variants",
    "emperor.augmentations.adaptive_parameters._biases.variants.additive",
    "emperor.augmentations.adaptive_parameters._biases.variants.affine",
    "emperor.augmentations.adaptive_parameters._biases.base",
    "emperor.augmentations.adaptive_parameters._biases.variants.gated",
    "emperor.augmentations.adaptive_parameters._biases.variants.generator",
    "emperor.augmentations.adaptive_parameters._biases.variants.multiplicative",
    "emperor.augmentations.adaptive_parameters._biases.validation",
    "emperor.augmentations.adaptive_parameters._biases.variants.weighted_bank",
    "emperor.augmentations.adaptive_parameters._diagonals.variants",
    "emperor.augmentations.adaptive_parameters._diagonals.variants.anti",
    "emperor.augmentations.adaptive_parameters._diagonals.base",
    "emperor.augmentations.adaptive_parameters._diagonals.variants.combined",
    "emperor.augmentations.adaptive_parameters._diagonals.variants.standard",
    "emperor.augmentations.adaptive_parameters._diagonals.validation",
    "emperor.augmentations.adaptive_parameters._masks.variants",
    "emperor.augmentations.adaptive_parameters._masks.base",
    "emperor.augmentations.adaptive_parameters._masks.variants.broadcast_sum",
    "emperor.augmentations.adaptive_parameters._masks.variants.diagonal",
    "emperor.augmentations.adaptive_parameters._masks.variants.outer_product",
    "emperor.augmentations.adaptive_parameters._masks.variants.per_axis",
    "emperor.augmentations.adaptive_parameters._masks.variants.top_slice",
    "emperor.augmentations.adaptive_parameters._masks.validation",
    "emperor.augmentations.adaptive_parameters._masks.variants.weight_informed",
    "emperor.augmentations.adaptive_parameters._monitoring.adaptive_parameters",
    "emperor.augmentations.adaptive_parameters._monitoring.weight_banks",
    "emperor.augmentations.adaptive_parameters._weights.variants",
    "emperor.augmentations.adaptive_parameters._weights.base",
    "emperor.augmentations.adaptive_parameters._weights.depth_mapping",
    "emperor.augmentations.adaptive_parameters._weights.variants.hypernetwork",
    "emperor.augmentations.adaptive_parameters._weights.variants.layered_weighted_bank",
    "emperor.augmentations.adaptive_parameters._weights.variants.low_rank",
    "emperor.augmentations.adaptive_parameters._weights.variants.outer_product",
    "emperor.augmentations.adaptive_parameters._weights.variants.soft_weighted_bank",
    "emperor.augmentations.adaptive_parameters._weights.validation",
)

print(json.dumps({
    "root_all": augmentations.__all__,
    "adaptive_all": adaptive_parameters.__all__,
    "root_owns_child": augmentations.adaptive_parameters is adaptive_parameters,
    "expected_eager_modules": {
        name: name in sys.modules for name in expected_eager_modules
    },
    "heavy_modules": {name: name in sys.modules for name in heavy_modules},
    "private_exports": {
        name: hasattr(adaptive_parameters, name)
        for name in (
            "AdaptiveLinearLayer",
            "AdaptiveParameterAugmentation",
            "BroadcastSumMask",
            "AdaptiveParameterMonitorCallback",
            "WeightBankUtilizationMonitorCallback",
        )
    },
    "runtime_loaded": {
        "lightning": "lightning" in sys.modules,
        "torch": "torch" in sys.modules,
    },
    "shortcut_attributes": {
        "root___getattr__": hasattr(augmentations, "__getattr__"),
        "adaptive___getattr__": hasattr(adaptive_parameters, "__getattr__"),
        "adaptive__LAZY_EXPORTS": hasattr(adaptive_parameters, "_LAZY_EXPORTS"),
    },
}))
"""

        completed = subprocess.run(
            [sys.executable, "-c", script],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        result = json.loads(completed.stdout)

        self.assertEqual(tuple(result["root_all"]), ("adaptive_parameters",))
        self.assertLessEqual(set(EXPECTED_EXPORTS), set(result["adaptive_all"]))
        self.assertTrue(result["root_owns_child"])
        self.assertEqual(
            result["expected_eager_modules"],
            dict.fromkeys(result["expected_eager_modules"], True),
        )
        expected_heavy_modules = dict.fromkeys(result["heavy_modules"], False)
        expected_heavy_modules[
            "emperor.augmentations.adaptive_parameters._weights.variants"
        ] = True
        expected_heavy_modules[
            "emperor.augmentations.adaptive_parameters._biases.variants"
        ] = True
        # Public matrix variants import their family bases and validators.
        for family_module in (
            "emperor.augmentations.adaptive_parameters._weights.base",
            "emperor.augmentations.adaptive_parameters._weights.depth_mapping",
            "emperor.augmentations.adaptive_parameters._biases.base",
            "emperor.augmentations.adaptive_parameters._weights.validation",
            "emperor.augmentations.adaptive_parameters._biases.validation",
            "emperor.augmentations.adaptive_parameters._validation",
            "emperor.augmentations.adaptive_parameters._grouping.validation",
        ):
            expected_heavy_modules[family_module] = True
        expected_heavy_modules[
            "emperor.augmentations.adaptive_parameters._monitoring.adaptive_parameters"
        ] = True
        expected_heavy_modules[
            "emperor.augmentations.adaptive_parameters._monitoring.weight_banks"
        ] = True
        self.assertEqual(result["heavy_modules"], expected_heavy_modules)
        expected_private_exports = dict.fromkeys(result["private_exports"], False)
        expected_private_exports["AdaptiveParameterMonitorCallback"] = True
        expected_private_exports["WeightBankUtilizationMonitorCallback"] = True
        self.assertEqual(result["private_exports"], expected_private_exports)
        self.assertEqual(
            result["runtime_loaded"],
            {"lightning": True, "torch": True},
        )
        self.assertEqual(
            result["shortcut_attributes"],
            {
                "root___getattr__": False,
                "adaptive___getattr__": False,
                "adaptive__LAZY_EXPORTS": False,
            },
        )

    def test_removed_implementation_imports_fail(self):
        for name in (
            "AdaptiveLinearLayer",
            "AdaptiveParameterAugmentation",
        ):
            with self.subTest(name=name):
                completed = subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        (
                            "from emperor.augmentations.adaptive_parameters "
                            f"import {name}"
                        ),
                    ],
                    check=False,
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(completed.returncode, 0)
                self.assertIn("ImportError", completed.stderr)

    def test_normalization_exports_use_canonical_owners(self):
        for owner in (
            WeightNormalizationConfig,
            WeightNormalizationPolicy,
            WeightNormalizationOptions,
            WeightNormalizationPositionOptions,
        ):
            self.assertIs(getattr(adaptive_parameters, owner.__name__), owner)

        prefix = adaptive_parameters.__name__
        with self.assertRaises(ModuleNotFoundError):
            importlib.import_module(f"{prefix}._weights.normalization")
        for module, name in (
            ("_weights.config", "WeightNormalizationConfig"),
            ("_weights.validation", "WeightNormalizationValidator"),
            ("_options", "WeightNormalizationOptions"),
            ("_options", "WeightNormalizationPositionOptions"),
        ):
            with self.subTest(module=module, name=name):
                self.assertFalse(
                    hasattr(importlib.import_module(f"{prefix}.{module}"), name)
                )

    def test_configs_build_the_private_implementations(self):
        augmentation_config = AdaptiveParameterAugmentationConfig(
            input_dim=2,
            output_dim=3,
            grouping_config=None,
        )
        augmentation = augmentation_config.build()
        self.assertEqual(
            type(augmentation).__module__,
            "emperor.augmentations.adaptive_parameters._augmentation",
        )

        linear_config = AdaptiveLinearLayerConfig(
            input_dim=2,
            output_dim=3,
            bias_flag=True,
            adaptive_augmentation_config=AdaptiveParameterAugmentationConfig(
                grouping_config=None,
            ),
        )
        linear = linear_config.build()
        self.assertEqual(
            type(linear).__module__,
            "emperor.augmentations.adaptive_parameters._linear_adapter",
        )

    def test_monitoring_has_its_own_explicit_interface(self):
        adaptive_parameters = __import__(
            "emperor.augmentations.adaptive_parameters",
            fromlist=["adaptive_parameters"],
        )
        monitoring = __import__(
            "emperor.augmentations.adaptive_parameters.monitoring",
            fromlist=["monitoring"],
        )

        self.assertEqual(
            monitoring.__all__,
            (
                "AdaptiveParameterMonitorCallback",
                "WeightBankUtilizationMonitorCallback",
            ),
        )
        self.assertIs(
            adaptive_parameters.AdaptiveParameterMonitorCallback,
            monitoring.AdaptiveParameterMonitorCallback,
        )
        self.assertIs(
            adaptive_parameters.WeightBankUtilizationMonitorCallback,
            monitoring.WeightBankUtilizationMonitorCallback,
        )


if __name__ == "__main__":
    unittest.main()
