import unittest
from types import SimpleNamespace

import torch

from emperor.augmentations.adaptive_parameters import (
    AdditiveDynamicBiasConfig,
    BankExpansionFactorOptions,
    DynamicBiasConfig,
    ExponentialDecayConfig,
    WeightedBankDynamicBiasConfig,
)
from emperor.augmentations.adaptive_parameters._biases.base import DynamicBiasAbstract
from emperor.augmentations.adaptive_parameters._biases.validation import (
    DynamicBiasValidator,
    WeightedBankDynamicBiasValidator,
)
from emperor.augmentations.adaptive_parameters._biases.variants.additive import (
    AdditiveDynamicBias,
)
from emperor.augmentations.adaptive_parameters._biases.variants.affine import (
    AffineTransformDynamicBias,
)
from emperor.augmentations.adaptive_parameters._biases.variants.generator import (
    GeneratorDynamicBias,
)
from emperor.augmentations.adaptive_parameters._biases.variants.multiplicative import (
    MultiplicativeDynamicBias,
)
from emperor.augmentations.adaptive_parameters._biases.variants.weighted_bank import (
    WeightedBankDynamicBias,
)
from emperor.layers import ActivationOptions, LayerStackConfig


class TestDynamicBiasValidatorAdapter(unittest.TestCase):
    @staticmethod
    def valid_config() -> AdditiveDynamicBiasConfig:
        return AdditiveDynamicBiasConfig(
            gate_activation=ActivationOptions.DISABLED,
            input_dim=2,
            output_dim=3,
            decay_config=None,
            model_config=LayerStackConfig(),
        )

    def test_bias_modules_share_the_base_owner_adapter(self):
        module_types = (
            DynamicBiasAbstract,
            AdditiveDynamicBias,
            AffineTransformDynamicBias,
            MultiplicativeDynamicBias,
            GeneratorDynamicBias,
        )

        for module_type in module_types:
            with self.subTest(module_type=module_type.__name__):
                self.assertIs(module_type.VALIDATOR, DynamicBiasValidator)

    def test_weighted_bank_uses_its_own_validator(self):
        self.assertIs(
            WeightedBankDynamicBias.VALIDATOR, WeightedBankDynamicBiasValidator
        )

    def test_construction_dispatches_through_substituted_validator(self):
        class TrackingValidator(DynamicBiasValidator):
            @staticmethod
            def validate_required_fields(cfg):
                raise RuntimeError("substituted construction validator was called")

        class TrackingBias(DynamicBiasAbstract):
            VALIDATOR = TrackingValidator

        with self.assertRaisesRegex(
            RuntimeError,
            "substituted construction validator was called",
        ):
            TrackingBias(DynamicBiasConfig())

    def test_runtime_dispatches_through_substituted_validator(self):
        class RejectingValidator(DynamicBiasValidator):
            @staticmethod
            def ensure_parameters_exist(bias_params):
                raise RuntimeError("substituted runtime validator was called")

        class RejectingBias(AdditiveDynamicBias):
            VALIDATOR = RejectingValidator

        model = RejectingBias.__new__(RejectingBias)
        torch.nn.Module.__init__(model)

        with self.assertRaisesRegex(
            RuntimeError,
            "substituted runtime validator was called",
        ):
            model(None, torch.ones(1, 3))

    def test_validator_methods_are_check_only_for_valid_values(self):
        model = SimpleNamespace(cfg=self.valid_config())
        weighted_model = SimpleNamespace(
            cfg=WeightedBankDynamicBiasConfig(
                bank_expansion_factor=BankExpansionFactorOptions.FACTOR_OF_TWO
            )
        )

        self.assertIsNone(DynamicBiasValidator.validate(model))
        self.assertIsNone(DynamicBiasValidator.ensure_parameters_exist(torch.ones(3)))
        self.assertIsNone(
            WeightedBankDynamicBias.VALIDATOR.validate_bank_expansion_factor(
                weighted_model
            )
        )

    def test_validate_rejects_invalid_field_types_through_the_bias_adapter(self):
        cfg = self.valid_config()
        cfg.decay_config = "disabled"

        with self.assertRaisesRegex(
            TypeError,
            r"^decay_config must be a DecayConfig instance\.$",
        ):
            DynamicBiasValidator.validate(SimpleNamespace(cfg=cfg))

    def test_weighted_bank_checks_decay_before_the_bank_factor(self):
        cfg = WeightedBankDynamicBiasConfig(
            input_dim=2,
            output_dim=3,
            decay_config=ExponentialDecayConfig(0.0),
            model_config=LayerStackConfig(),
            bank_expansion_factor=None,
        )

        with self.assertRaises(ValueError) as error:
            cfg.build()

        self.assertEqual(
            str(error.exception),
            "decay_rate must be greater than 0.0 for ExponentialDecayConfig, "
            "received 0.0.",
        )


if __name__ == "__main__":
    unittest.main()
