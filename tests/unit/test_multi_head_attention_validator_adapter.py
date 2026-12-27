import unittest

import torch

from emperor.attention import SoftMixtureAttentionConfig, SparseTopKAttentionConfig
from emperor.attention._base import MultiHeadAttentionAbstract
from emperor.attention._ops.batching import BatchDimensionManager
from emperor.attention._runtime import AttentionRuntimeLayout, MultiHeadAttentionInputs
from emperor.attention._validation import MultiHeadAttentionValidator
from emperor.attention._variants.mixture.masking import MixtureOfAttentionHeadsMask
from support.attention import build_attention_config


class TestMultiHeadAttentionValidatorAdapter(unittest.TestCase):
    def test_base_module_declares_its_validator_adapter(self):
        self.assertIs(
            MultiHeadAttentionAbstract.VALIDATOR,
            MultiHeadAttentionValidator,
        )

    def test_construction_dispatches_through_substituted_validator(self):
        class TrackingValidator(MultiHeadAttentionValidator):
            @classmethod
            def validate_required_fields(cls, cfg):
                raise RuntimeError("substituted construction validator was called")

        class TrackingAttention(MultiHeadAttentionAbstract):
            VALIDATOR = TrackingValidator

        with self.assertRaisesRegex(
            RuntimeError,
            "substituted construction validator was called",
        ):
            TrackingAttention(build_attention_config())

    def test_attention_mask_preflight_dispatches_without_projecting(self):
        class RejectingValidator(MultiHeadAttentionValidator):
            @staticmethod
            def validate_attention_masks(model, inputs):
                raise RuntimeError("mask preflight")

        class RejectingAttention(MultiHeadAttentionAbstract):
            VALIDATOR = RejectingValidator

        model = RejectingAttention.__new__(RejectingAttention)
        torch.nn.Module.__init__(model)
        tensor = torch.zeros(3, 1, 2)
        with self.assertRaisesRegex(RuntimeError, "mask preflight"):
            model.validate_attention_masks(tensor, tensor, None, None)

    def test_batched_inputs_resolve_layout_through_the_batch_validator(self):
        class RejectingValidator(BatchDimensionManager.VALIDATOR):
            @staticmethod
            def validate_batch_layout(layout):
                raise RuntimeError("layout rejected")

        class RejectingBatchManager(BatchDimensionManager):
            VALIDATOR = RejectingValidator

        cfg = build_attention_config()
        cfg.batch_first_flag = None
        manager = RejectingBatchManager(cfg)
        tensor = torch.ones(3, 1, 2)
        inputs = MultiHeadAttentionInputs(query=tensor, key=tensor, value=tensor)
        with self.assertRaisesRegex(RuntimeError, "layout rejected"):
            manager.convert_inputs_to_internal_layout(inputs)

    def test_mixture_merge_uses_shared_shape_checks_in_order(self):
        class RejectingValidator(MixtureOfAttentionHeadsMask.VALIDATOR):
            @staticmethod
            def validate_attention_mask_sequence_shape(mask, expected_shape):
                raise RuntimeError(f"sequence before padding {expected_shape}")

        class RejectingMask(MixtureOfAttentionHeadsMask):
            VALIDATOR = RejectingValidator

        mask = RejectingMask.__new__(RejectingMask)
        mask.num_heads = 1
        mask.expert_branch_count = 2
        tensor = torch.ones(1, 1, 3, 2)
        inputs = MultiHeadAttentionInputs(
            query=tensor,
            key=tensor,
            value=tensor,
            runtime_layout=AttentionRuntimeLayout(1, 2, 3, True, True),
            attention_mask=torch.zeros(1, 4),
            key_padding_mask=torch.zeros(1, 1),
        )
        with self.assertRaisesRegex(RuntimeError, r"sequence before padding \(2, 3\)"):
            mask.merge_padding_and_attention_mask(inputs)

    def test_missing_experts_preserve_the_projection_specific_error(self):
        for config, mode in (
            (SparseTopKAttentionConfig(), "Sparse"),
            (SoftMixtureAttentionConfig(), "Soft"),
        ):
            with self.subTest(mode=mode):
                with self.assertRaisesRegex(
                    ValueError, f"^{mode} attention requires experts_config[.]$"
                ):
                    _ = config.expert_branch_count


if __name__ == "__main__":
    unittest.main()
