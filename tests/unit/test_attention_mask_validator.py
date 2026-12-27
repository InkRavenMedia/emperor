import unittest
from dataclasses import asdict

import torch

from emperor.attention import MultiHeadAttentionConfig
from emperor.attention._shape_validation import AttentionValidatorBase
from support.attention import build_attention_config


class TestMaskValidator(unittest.TestCase):
    def setUp(self):
        self.rebuild_presets()

    def tearDown(self):
        self.cfg = None
        self.config = None
        self.model = None
        self.batch_size = None
        self.embedding_dim = None
        self.target_sequence_length = None
        self.num_heads = None
        self.head_dim = None
        self.query_model = None
        self.key_model = None
        self.value_model = None
        self.qkv_model = None

    def rebuild_presets(self, config: MultiHeadAttentionConfig | None = None):
        self.config = build_attention_config()
        if config is not None:
            for k in asdict(config):
                if hasattr(self.config, k) and getattr(config, k) is not None:
                    setattr(self.config, k, getattr(config, k))

        self.model = AttentionValidatorBase

        self.batch_size = self.config.batch_size
        self.embedding_dim = self.config.embedding_dim
        self.target_sequence_length = self.config.target_sequence_length
        self.source_sequence_length = self.config.source_sequence_length
        self.num_heads = self.config.num_heads
        self.head_dim = self.embedding_dim // self.num_heads


class Test_ensure_mask_is_float_or_bool(TestMaskValidator):
    def test_check_if_error_is_thrown_when_integer_mask_is_given(self):
        mask_shape = (
            self.batch_size * self.num_heads,
            self.source_sequence_length,
            self.target_sequence_length,
        )
        integer_mask = torch.randint(0, 20, mask_shape)
        maks_name = "test_mask"

        with self.assertRaises(RuntimeError):
            self.model.validate_mask_is_float_or_bool(integer_mask, maks_name)

    def test_ensure_no_error_is_thrown_when_float_mask_is_given(self):
        mask_shape = (
            self.batch_size * self.num_heads,
            self.source_sequence_length,
            self.target_sequence_length,
        )
        float_mask = torch.randn(mask_shape)
        maks_name = "test_mask"

        output = self.model.validate_mask_is_float_or_bool(float_mask, maks_name)
        self.assertIsNone(output)

    def test_ensure_no_error_is_thrown_when_boolean_mask_is_given(self):
        mask_shape = (
            self.batch_size * self.num_heads,
            self.source_sequence_length,
            self.target_sequence_length,
        )
        boolean_mask = torch.randn(mask_shape) > 0
        maks_name = "test_mask"

        output = self.model.validate_mask_is_float_or_bool(boolean_mask, maks_name)
        self.assertIsNone(output)


class Test_ensure_mask_is_correct_dtype(TestMaskValidator):
    def test_incorrect_dtype_with_other_check_raises(self):
        mask_shape = (
            self.batch_size * self.num_heads,
            self.source_sequence_length,
            self.target_sequence_length,
        )
        mask = torch.randn(mask_shape, dtype=torch.float64)
        maks_name = "test_mask"
        other_type = torch.float32
        other_name = "real_maks_dtype"
        check_other = True

        with self.assertRaises(RuntimeError):
            self.model.validate_mask_dtype_matches(
                mask, maks_name, other_type, other_name, check_other
            )

    def test_incorrect_dtype_without_other_check_is_accepted(self):
        mask_shape = (
            self.batch_size * self.num_heads,
            self.source_sequence_length,
            self.target_sequence_length,
        )

        mask = torch.randn(mask_shape, dtype=torch.float64)
        maks_name = "test_mask"
        other_type = torch.float32
        other_name = "real_maks_dtype"
        check_other = False

        output = self.model.validate_mask_dtype_matches(
            mask, maks_name, other_type, other_name, check_other
        )
        self.assertIsNone(output)

    def test_ensure_no_error_is_thrown_when_given_dtype_and_mask_dtype_match(self):
        mask_shape = (
            self.batch_size * self.num_heads,
            self.source_sequence_length,
            self.target_sequence_length,
        )

        mask = torch.randn(mask_shape, dtype=torch.float32)
        maks_name = "test_mask"
        other_type = torch.float32
        other_name = "real_maks_dtype"
        check_other = True

        output = self.model.validate_mask_dtype_matches(
            mask, maks_name, other_type, other_name, check_other
        )
        self.assertIsNone(output)

    def test_missing_other_dtype_with_other_check_is_accepted(self):
        mask_shape = (
            self.batch_size * self.num_heads,
            self.source_sequence_length,
            self.target_sequence_length,
        )

        mask = torch.randn(mask_shape, dtype=torch.float32)
        maks_name = "test_mask"
        other_type = None
        other_name = "real_maks_dtype"
        check_other = True

        output = self.model.validate_mask_dtype_matches(
            mask, maks_name, other_type, other_name, check_other
        )
        self.assertIsNone(output)


class Test_ensure_attention_mask_for_required_causal_mask(TestMaskValidator):
    def test_no_input_with_causal_mask_flag_set_to_True(self):
        attention_mask = None
        causal_attention_mask_flag = True
        with self.assertRaises(RuntimeError):
            self.model.validate_attention_mask_for_required_causal_mask(
                attention_mask, causal_attention_mask_flag
            )

    def test_no_input_with_causal_mask_flag_set_to_False(self):
        attention_mask = None
        causal_attention_mask_flag = False
        output = self.model.validate_attention_mask_for_required_causal_mask(
            attention_mask, causal_attention_mask_flag
        )
        self.assertIsNone(output)

    def test_attention_mask_input_with_causal_mask_flag_set_to_False(self):
        attention_mask = torch.randn(
            self.batch_size * self.num_heads,
            self.source_sequence_length,
            self.target_sequence_length,
        )

        output = self.model.validate_attention_mask_for_required_causal_mask(
            attention_mask, False
        )
        self.assertIsNone(output)

    def test_attention_mask_input_with_causal_mask_flag_set_to_True(self):
        attention_mask = torch.randn(
            self.batch_size * self.num_heads,
            self.source_sequence_length,
            self.target_sequence_length,
        )

        output = self.model.validate_attention_mask_for_required_causal_mask(
            attention_mask, True
        )
        self.assertIsNone(output)
