import unittest

import torch

from emperor.attention import SparseTopKAttentionConfig
from emperor.attention._runtime import MultiHeadAttentionInputs
from emperor.attention._variants.mixture.layer import SparseTopKAttention
from emperor.attention._variants.mixture.processing import (
    MixtureOfAttentionHeadsProcessor,
)
from emperor.attention._variants.mixture.validation import (
    MixtureOfAttentionHeadsValidator,
    SparseTopKAttentionValidator,
)
from support.attention import build_attention_config


class TestMixtureOfAttentionHeadsValidatorAdapter(unittest.TestCase):
    def test_module_declares_its_variant_validator_adapter(self):
        self.assertIs(
            SparseTopKAttention.VALIDATOR,
            SparseTopKAttentionValidator,
        )
        self.assertIs(
            MixtureOfAttentionHeadsProcessor.VALIDATOR,
            MixtureOfAttentionHeadsValidator,
        )

    def test_construction_orchestration_dispatches_through_subclass(self):
        class TrackingValidator(SparseTopKAttentionValidator):
            @staticmethod
            def validate_experts_configuration(model):
                raise RuntimeError("substituted construction validator was called")

        class TrackingAttention(SparseTopKAttention):
            VALIDATOR = TrackingValidator

        with self.assertRaisesRegex(
            RuntimeError,
            "substituted construction validator was called",
        ):
            TrackingAttention(build_attention_config(SparseTopKAttentionConfig))

    def test_runtime_orchestration_dispatches_through_subclass(self):
        class RejectingValidator(SparseTopKAttentionValidator):
            @staticmethod
            def validate_expert_key_value_inputs(model, query, key, value):
                raise RuntimeError("substituted runtime validator was called")

        model = SparseTopKAttention(build_attention_config(SparseTopKAttentionConfig))
        tensor = torch.ones(2, 1, model.embedding_dim)

        with self.assertRaisesRegex(
            RuntimeError,
            "substituted runtime validator was called",
        ):
            RejectingValidator.validate_forward_inputs(
                model,
                MultiHeadAttentionInputs(query=tensor, key=tensor, value=tensor),
            )


if __name__ == "__main__":
    unittest.main()
