import unittest
from types import SimpleNamespace

import torch

from emperor.neuron import (
    NeuronCluster,
    NeuronClusterConfig,
    NeuronConfig,
)
from emperor.neuron._cluster.routing.sequences import SequenceRouting
from emperor.neuron._cluster.validation import NeuronClusterValidator
from emperor.neuron._neuron.validation import NeuronValidator


class TestNeuronClusterValidatorAdapter(unittest.TestCase):
    def test_module_declares_its_validator_adapter(self):
        self.assertIs(NeuronCluster.VALIDATOR, NeuronClusterValidator)

    def test_tensor_validator_rejects_non_tensor_before_reading_shape(self):
        with self.assertRaisesRegex(TypeError, "input must be a Tensor"):
            NeuronCluster.VALIDATOR.validate_forward_input([[1.0, 2.0]])

    def test_construction_dispatches_through_substituted_validator(self):
        class TrackingValidator(NeuronClusterValidator):
            @classmethod
            def validate_required_fields(cls, cfg):
                raise RuntimeError("substituted construction validator was called")

        class TrackingCluster(NeuronCluster):
            VALIDATOR = TrackingValidator

        with self.assertRaisesRegex(
            RuntimeError,
            "substituted construction validator was called",
        ):
            TrackingCluster(NeuronClusterConfig())

    def test_nested_neuron_validation_uses_replaceable_collaborator(self):
        class TrackingNeuronValidator(NeuronValidator):
            @classmethod
            def validate(cls, cfg):
                raise RuntimeError("substituted neuron validator was called")

        class TrackingClusterValidator(NeuronClusterValidator):
            NEURON_VALIDATOR = TrackingNeuronValidator

            @classmethod
            def validate_required_fields(cls, cfg):
                return None

            @classmethod
            def validate_field_types(cls, cfg):
                return None

        model = SimpleNamespace(cfg=NeuronClusterConfig(neuron_config=NeuronConfig()))

        with self.assertRaisesRegex(
            RuntimeError,
            "substituted neuron validator was called",
        ):
            TrackingClusterValidator.validate(model)

    def test_runtime_dispatches_through_substituted_validator(self):
        class RejectingValidator(NeuronClusterValidator):
            @staticmethod
            def validate_forward_input(input):
                raise RuntimeError("substituted runtime validator was called")

        class RejectingCluster(NeuronCluster):
            VALIDATOR = RejectingValidator

        model = RejectingCluster.__new__(RejectingCluster)
        torch.nn.Module.__init__(model)
        model.cfg = NeuronClusterConfig()
        model.sequence_routing_mode = None
        model.routing_balance_loss_weight = None

        with self.assertRaisesRegex(
            RuntimeError,
            "substituted runtime validator was called",
        ):
            model(torch.ones(1, 3))

    def test_feature_validation_uses_the_cluster_validator_after_rank(self):
        class RejectingValidator(NeuronClusterValidator):
            @staticmethod
            def validate_input_feature_dimension(input, input_dim):
                raise RuntimeError(f"substituted width {input_dim}")

        class RejectingCluster(NeuronCluster):
            VALIDATOR = RejectingValidator

        model = RejectingCluster.__new__(RejectingCluster)
        torch.nn.Module.__init__(model)
        model.sequence_routing_mode = None
        model.input_dim = 3
        with self.assertRaisesRegex(ValueError, "at least 2"):
            model(torch.ones(3))
        with self.assertRaisesRegex(RuntimeError, "substituted width 3"):
            model(torch.ones(1, 3))

    def test_sequence_mask_validation_checks_values_before_dimensions(self):
        hidden = torch.ones(2, 3, 4)
        padding = torch.tensor([[False, True, True], [False, False, True]])
        mask = torch.zeros(3, 3)
        mask[0, 2] = -torch.inf
        original = mask.clone()
        validator = SequenceRouting.VALIDATOR
        self.assertIsNone(validator.validate_masks(hidden, padding, mask))
        self.assertTrue(torch.equal(original, mask))
        invalid = mask.clone()
        invalid[1, 1] = torch.inf
        with self.assertRaisesRegex(ValueError, "attention_mask may contain"):
            validator.validate_masks(hidden, padding[:, :1], invalid)
        with self.assertRaisesRegex(ValueError, "key_padding_mask must have shape"):
            validator.validate_masks(hidden, padding[:, :1], mask)

    def test_sequence_mask_orchestration_supports_substitution(self):
        class RejectingValidator(SequenceRouting.VALIDATOR):
            @staticmethod
            def validate_mask_values(name, mask):
                raise RuntimeError(f"substituted {name}")

        with self.assertRaisesRegex(RuntimeError, "substituted key_padding_mask"):
            RejectingValidator.validate_masks(torch.empty(0, 3, 2), None, None)


if __name__ == "__main__":
    unittest.main()
