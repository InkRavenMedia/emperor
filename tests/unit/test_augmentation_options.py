import unittest

from emperor.augmentations import adaptive_parameters
from emperor.augmentations.adaptive_parameters._grouping.options import (
    AdaptiveParameterGroupingScopeOptions,
    AdaptiveParameterInputOrderOptions,
)
from emperor.augmentations.adaptive_parameters._masks.options import (
    MaskDimensionOptions,
)
from emperor.augmentations.adaptive_parameters._normalization.options import (
    WeightNormalizationOptions,
    WeightNormalizationPositionOptions,
)
from emperor.augmentations.adaptive_parameters._options import (
    BankExpansionFactorOptions,
)
from emperor.augmentations.adaptive_parameters._weights.options import (
    LowRankFactorSourceOptions,
)


class TestAdaptiveParameterOptions(unittest.TestCase):
    def test_public_option_names_and_serialized_values_are_stable(self):
        expected_members = {
            AdaptiveParameterGroupingScopeOptions: (
                ("ROWS", 1),
                ("SEQUENCE", 2),
            ),
            AdaptiveParameterInputOrderOptions: (
                ("BATCH_FIRST", 0),
                ("SEQUENCE_FIRST", 1),
            ),
            LowRankFactorSourceOptions: (
                ("GENERATED", 1),
                ("SHARED_PARAMETER", 2),
            ),
            WeightNormalizationOptions: (
                ("CLAMP", 1),
                ("L2_SCALE", 2),
                ("SOFT_CLAMP", 3),
                ("RMS", 4),
                ("SIGMOID_SCALE", 5),
                ("SOFTSIGN", 6),
            ),
            BankExpansionFactorOptions: (
                ("DISABLED", 0),
                ("FACTOR_OF_ONE", 1),
                ("FACTOR_OF_TWO", 2),
                ("FACTOR_OF_THREE", 3),
                ("FACTOR_OF_FOUR", 4),
            ),
            MaskDimensionOptions: (
                ("ROW", 0),
                ("COLUMN", 1),
            ),
            WeightNormalizationPositionOptions: (
                ("DISABLED", 0),
                ("BEFORE_OUTER_PRODUCT", 1),
                ("AFTER_OUTER_PRODUCT", 2),
                ("AFTER_DEPTH_SUM", 3),
            ),
        }

        for option_type, expected in expected_members.items():
            with self.subTest(option_type=option_type.__name__):
                self.assertIs(
                    getattr(adaptive_parameters, option_type.__name__), option_type
                )
                self.assertEqual(
                    tuple(
                        (name, option.value)
                        for name, option in option_type.__members__.items()
                    ),
                    expected,
                )


if __name__ == "__main__":
    unittest.main()
