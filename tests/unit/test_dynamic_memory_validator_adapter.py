import unittest
from types import SimpleNamespace

import torch

from emperor.memory import (
    AttentionDynamicMemoryConfig,
    DynamicMemoryConfig,
)
from emperor.memory._base import DynamicMemoryAbstract
from emperor.memory._validation import DynamicMemoryValidator
from emperor.memory._variants.attention import AttentionDynamicMemory
from emperor.memory._variants.element_wise_weighted import (
    ElementWiseWeightedDynamicMemory,
)
from emperor.memory._variants.gated_residual import GatedResidualDynamicMemory
from emperor.memory._variants.weighted import WeightedDynamicMemory


class TestDynamicMemoryValidatorAdapter(unittest.TestCase):
    def test_memory_modules_share_the_base_owner_adapter(self):
        module_types = (
            DynamicMemoryAbstract,
            GatedResidualDynamicMemory,
            WeightedDynamicMemory,
            ElementWiseWeightedDynamicMemory,
            AttentionDynamicMemory,
        )

        for module_type in module_types:
            with self.subTest(module_type=module_type.__name__):
                self.assertIs(module_type.VALIDATOR, DynamicMemoryValidator)

    def test_construction_dispatches_through_substituted_validator(self):
        class TrackingValidator(DynamicMemoryValidator):
            @staticmethod
            def validate_required_fields(cfg):
                raise RuntimeError("substituted construction validator was called")

        class TrackingMemory(DynamicMemoryAbstract):
            VALIDATOR = TrackingValidator

        with self.assertRaisesRegex(
            RuntimeError,
            "substituted construction validator was called",
        ):
            TrackingMemory(DynamicMemoryConfig())

    def test_specialized_construction_rule_dispatches_through_adapter(self):
        class TrackingValidator(DynamicMemoryValidator):
            @classmethod
            def validate(cls, model):
                return None

            @staticmethod
            def validate_attention_num_memory_slots(cfg):
                raise RuntimeError("substituted attention validator was called")

        class TrackingAttention(AttentionDynamicMemory):
            VALIDATOR = TrackingValidator

        with self.assertRaisesRegex(
            RuntimeError,
            "substituted attention validator was called",
        ):
            TrackingAttention(AttentionDynamicMemoryConfig())

    def test_runtime_dispatches_through_substituted_validator(self):
        class RejectingValidator(DynamicMemoryValidator):
            @staticmethod
            def validate_forward_inputs(logits, expected_dim):
                raise RuntimeError("substituted runtime validator was called")

        class RejectingMemory(GatedResidualDynamicMemory):
            VALIDATOR = RejectingValidator

        model = RejectingMemory.__new__(RejectingMemory)
        torch.nn.Module.__init__(model)
        model.memory_dim = 3

        with self.assertRaisesRegex(
            RuntimeError,
            "substituted runtime validator was called",
        ):
            model(torch.ones(1, 3))

    def test_hidden_extraction_keeps_the_fast_path_and_validates_state_contents(self):
        class RejectingValidator(DynamicMemoryValidator):
            @staticmethod
            def validate_hidden_tensor(output, hidden_output):
                raise RuntimeError("rejected state")

        class RejectingMemory(DynamicMemoryAbstract):
            VALIDATOR = RejectingValidator

        model = RejectingMemory.__new__(RejectingMemory)
        torch.nn.Module.__init__(model)
        tensor = torch.ones(3, 2)
        self.assertIs(model._extract_model_hidden(tensor), tensor)
        with self.assertRaisesRegex(RuntimeError, "rejected state"):
            model._extract_model_hidden(SimpleNamespace(hidden=tensor))
        self.assertIsNone(
            DynamicMemoryValidator.validate_hidden_tensor(
                SimpleNamespace(hidden=tensor), tensor
            )
        )
        with self.assertRaisesRegex(
            TypeError, "with Tensor hidden, received SimpleNamespace"
        ):
            DynamicMemoryValidator.validate_hidden_tensor(
                SimpleNamespace(hidden=None), None
            )

    def test_functional_generator_type_precedes_the_input_reshape(self):
        model = DynamicMemoryAbstract.__new__(DynamicMemoryAbstract)
        torch.nn.Module.__init__(model)
        with self.assertRaisesRegex(
            TypeError, "supports only Layer, Sequential, or LayerStack"
        ):
            model._functional_run_model(torch.nn.Identity(), {}, torch.zeros(()))


if __name__ == "__main__":
    unittest.main()
