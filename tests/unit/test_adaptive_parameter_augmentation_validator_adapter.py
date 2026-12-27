import unittest

import torch

from emperor.augmentations.adaptive_parameters import (
    AdaptiveLinearLayerConfig,
    AdaptiveParameterAugmentationConfig,
    AdaptiveParameterGroupingScopeOptions,
    AdaptiveParameterMonitorCallback,
    AdditiveDynamicBiasConfig,
    MatrixBiasMixture,
    WeightBankUtilizationMonitorCallback,
)
from emperor.augmentations.adaptive_parameters._augmentation import (
    AdaptiveParameterAugmentation,
)
from emperor.augmentations.adaptive_parameters._validation import (
    AdaptiveParameterAugmentationValidator,
)
from support.adaptive_grouping import grouping_value


class TestAdaptiveParameterAugmentationValidatorAdapter(unittest.TestCase):
    def test_module_declares_its_validator_adapter(self):
        self.assertIs(
            AdaptiveParameterAugmentation.VALIDATOR,
            AdaptiveParameterAugmentationValidator,
        )

    def test_construction_dispatches_through_substituted_validator(self):
        class TrackingValidator(AdaptiveParameterAugmentationValidator):
            @staticmethod
            def _validate_dimensions(model):
                raise RuntimeError("substituted construction validator was called")

        class TrackingAugmentation(AdaptiveParameterAugmentation):
            VALIDATOR = TrackingValidator

        cfg = AdaptiveParameterAugmentationConfig(
            input_dim=3,
            output_dim=4,
            grouping_config=None,
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "substituted construction validator was called",
        ):
            TrackingAugmentation(cfg)

    def test_runtime_dispatches_through_substituted_validator(self):
        class RejectingValidator(AdaptiveParameterAugmentationValidator):
            @staticmethod
            def validate_input_batch(model, input_batch):
                raise RuntimeError("substituted runtime validator was called")

        class RejectingAugmentation(AdaptiveParameterAugmentation):
            VALIDATOR = RejectingValidator

        model = RejectingAugmentation.__new__(RejectingAugmentation)
        torch.nn.Module.__init__(model)

        with self.assertRaisesRegex(
            RuntimeError,
            "substituted runtime validator was called",
        ):
            model(
                lambda weights, bias, input_batch: input_batch,
                torch.ones(3, 4),
                None,
                torch.ones(1, 3),
            )

    def test_grouped_runtime_validation_dispatches_through_validator(self):
        class RejectingValidator(AdaptiveParameterAugmentationValidator):
            @classmethod
            def validate_grouped_forward_inputs(cls, *args):
                raise RuntimeError("substituted grouped validator was called")

        class RejectingAugmentation(AdaptiveParameterAugmentation):
            VALIDATOR = RejectingValidator

        model = RejectingAugmentation.__new__(RejectingAugmentation)
        torch.nn.Module.__init__(model)
        model.cfg = AdaptiveParameterAugmentationConfig(
            grouping_config=grouping_value(
                AdaptiveParameterGroupingScopeOptions.ROWS, 1, input_order="BATCH_FIRST"
            ),
        )
        model.grouping_config = model.cfg.grouping_config
        model.input_dim = 3
        model.output_dim = 4

        with self.assertRaisesRegex(
            RuntimeError,
            "substituted grouped validator was called",
        ):
            model(
                lambda weights, bias, input_batch: input_batch,
                torch.ones(3, 4),
                None,
                torch.ones(1, 3),
            )

    def test_channel_sharing_rejection_precedes_mutation(self):
        class RejectingValidator(AdaptiveLinearLayerConfig.VALIDATOR):
            @staticmethod
            def validate_channel_sharing(augmentation):
                raise RuntimeError("rejected grouping")

        class RejectingLinearConfig(AdaptiveLinearLayerConfig):
            VALIDATOR = RejectingValidator

        source = AdaptiveParameterAugmentationConfig(
            bias_config=AdditiveDynamicBiasConfig()
        )
        cfg = RejectingLinearConfig(adaptive_augmentation_config=source)
        with self.assertRaisesRegex(RuntimeError, "rejected grouping"):
            cfg.share_across_channels(2)
        self.assertIsNone(source.grouping_config)
        self.assertIsNone(
            AdaptiveLinearLayerConfig.VALIDATOR.validate_channel_sharing(source)
        )
        with self.assertRaisesRegex(ValueError, "requires adaptive"):
            AdaptiveLinearLayerConfig().share_across_channels(2)

    def test_additive_bias_dispatches_before_capturing_config(self):
        class RejectingValidator(AdditiveDynamicBiasConfig.VALIDATOR):
            @staticmethod
            def validate_gate_activation(gate_activation):
                raise RuntimeError("rejected activation")

        class RejectingConfig(AdditiveDynamicBiasConfig):
            VALIDATOR = RejectingValidator

        with self.assertRaisesRegex(RuntimeError, "rejected activation"):
            RejectingConfig()
        with self.assertRaisesRegex(
            TypeError, "^gate_activation must be ActivationOptions[.]$"
        ):
            AdditiveDynamicBiasConfig(gate_activation=False)

    def test_adaptive_monitors_check_step_interval_before_history(self):
        validator = WeightBankUtilizationMonitorCallback.VALIDATOR
        self.assertIs(validator, AdaptiveParameterMonitorCallback.VALIDATOR)
        self.assertIsNone(validator.validate_positive_interval("history_size", 1))
        with self.assertRaisesRegex(
            ValueError, "^log_every_n_steps must be greater than 0[.]$"
        ):
            WeightBankUtilizationMonitorCallback(log_every_n_steps=0, history_size=0)
        with self.assertRaisesRegex(
            ValueError, "^history_size must be greater than 0[.]$"
        ):
            WeightBankUtilizationMonitorCallback(history_size=0)

    def test_legacy_sampler_checkpoint_rejection_is_prefix_specific(self):
        state = {"bias.sampler.weights": torch.ones(3)}
        validator = MatrixBiasMixture.VALIDATOR
        self.assertIsNone(validator.validate_checkpoint_keys(state, "other."))
        with self.assertRaisesRegex(
            RuntimeError, "Legacy MatrixBiasMixture sampler checkpoint at bias[.]"
        ):
            validator.validate_checkpoint_keys(state, "bias.")
        self.assertEqual(list(state), ["bias.sampler.weights"])


if __name__ == "__main__":
    unittest.main()
