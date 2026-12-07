import unittest

from emperor.augmentations.adaptive_parameters import (
    BankExpansionFactorOptions,
    MaskDimensionOptions,
)
from emperor.augmentations.adaptive_parameters._normalization.options import (
    WeightNormalizationOptions,
    WeightNormalizationPositionOptions,
)


class TestAdaptiveParameterOptions(unittest.TestCase):
    def test_public_option_names_and_serialized_values_are_stable(self):
        expected_members = {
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
                self.assertEqual(
                    tuple(
                        (name, option.value)
                        for name, option in option_type.__members__.items()
                    ),
                    expected,
                )


if __name__ == "__main__":
    unittest.main()
