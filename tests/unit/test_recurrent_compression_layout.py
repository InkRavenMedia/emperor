"""Mask and layout contracts at the recurrent compression boundary."""

import unittest

import torch

from emperor.attention import AttentionLayerState
from emperor.layers import RecurrentCompressionConfig
from emperor.transformer import TransformerDecoderLayerState
from support.recurrent import RecordingBlockConfig


class TestRecurrentCompressionLayout(unittest.TestCase):
    def test_batch_first_decoder_preserves_source_context_by_length(self) -> None:
        self._check_decoder_buckets(batch_first=True)

    def test_sequence_first_decoder_restores_target_and_source_layout(self) -> None:
        self._check_decoder_buckets(batch_first=False)

    def _check_decoder_buckets(self, *, batch_first: bool) -> None:
        compressor = RecurrentCompressionConfig(input_dim=2, max_slots=2).build()
        # With uniform routing and an identity block each valid row gets its
        # own sequence's mean. Padding contributes neither features nor weight.
        with torch.no_grad():
            for parameter in compressor.scorer.parameters():
                parameter.zero_()
        block = RecordingBlockConfig().build()
        block.cfg.batch_first_flag = batch_first
        target = torch.arange(24.0).reshape(3, 4, 2)
        encoder = torch.arange(42.0).reshape(3, 7, 2)
        target_padding = torch.tensor(
            [
                [False, True, False, False],
                [True, True, False, True],
                [False, False, False, True],
            ]
        )
        expected_output = torch.zeros_like(target)
        for index, valid in enumerate(~target_padding):
            expected_output[index, valid] = target[index, valid].mean(dim=0)
        if not batch_first:
            target = target.transpose(0, 1)
            encoder = encoder.transpose(0, 1)
            expected_output = expected_output.transpose(0, 1)

        encoder_padding = torch.eye(3, 7, dtype=torch.bool)
        # Each example has two heads with distinct restrictions shared by all queries.
        head_masks = torch.eye(6, 7, dtype=torch.bool)
        cross_mask = head_masks.unsqueeze(1).expand(-1, 4, -1)
        state = TransformerDecoderLayerState(
            hidden=target,
            target_key_padding_mask=target_padding,
            encoder_output=encoder,
            encoder_padding_mask=encoder_padding,
            cross_attention_mask=cross_mask,
        )

        result = compressor(block, state)

        short, long = block.calls
        for call, rows, heads, slots in (
            (short, [1], [2, 3], 1),
            (long, [0, 2], [0, 1, 4, 5], 2),
        ):
            expected_encoder = encoder[rows] if batch_first else encoder[:, rows]
            expected_cross = head_masks[heads, None, :].expand(-1, slots, -1)
            torch.testing.assert_close(call.encoder_output, expected_encoder)
            torch.testing.assert_close(call.encoder_padding_mask, encoder_padding[rows])
            torch.testing.assert_close(call.cross_attention_mask, expected_cross)
            self.assertIsNone(call.target_key_padding_mask)
        torch.testing.assert_close(result.hidden, expected_output)
        self.assertIs(result.encoder_output, encoder)
        self.assertIs(result.cross_attention_mask, cross_mask)
        self.assertIs(result.target_key_padding_mask, target_padding)
        self.assertIs(result.encoder_padding_mask, encoder_padding)

    def test_query_specific_cross_attention_is_rejected_after_scoring(self) -> None:
        compressor = RecurrentCompressionConfig(input_dim=2, max_slots=2).build()
        block = RecordingBlockConfig().build()
        state = TransformerDecoderLayerState(
            hidden=torch.ones(1, 3, 2),
            cross_attention_mask=torch.eye(3, dtype=torch.bool),
        )
        score_calls = []
        with (
            compressor.scorer.register_forward_hook(
                lambda _module, _args, output: score_calls.append(output.shape)
            ),
            self.assertRaisesRegex(
                ValueError, "shared cross-attention source restrictions"
            ),
        ):
            compressor(block, state)
        self.assertEqual(score_calls, [(3, 2)])
        self.assertFalse(block.calls)

    def test_zero_tokens_preserve_the_input_state(self) -> None:
        self._check_empty_buckets(batch_size=2, token_count=0)

    def test_empty_batch_skips_compression_without_a_padding_mask(self) -> None:
        self._check_empty_buckets(batch_size=0, token_count=3)

    def test_fully_padded_batch_keeps_a_zero_gradient_path(self) -> None:
        self._check_empty_buckets(batch_size=2, token_count=3)

    def _check_empty_buckets(self, *, batch_size: int, token_count: int) -> None:
        compressor = RecurrentCompressionConfig(input_dim=2, max_slots=2).build()
        block = RecordingBlockConfig().build()
        hidden = torch.ones(batch_size, token_count, 2, requires_grad=True)
        padding = (
            torch.ones(batch_size, token_count, dtype=torch.bool)
            if batch_size
            else None
        )
        state = AttentionLayerState(
            hidden, key_padding_mask=padding, loss=torch.tensor(1.0)
        )

        with compressor.scorer.register_forward_pre_hook(
            lambda _module, _args: self.fail("An empty bucket reached the scorer")
        ):
            result = compressor(block, state)

        self.assertEqual(result is state, token_count == 0)
        self.assertIs(result.loss, state.loss)
        self.assertFalse(block.calls)
        torch.testing.assert_close(result.hidden, torch.zeros_like(hidden))
        result.hidden.sum().backward()
        torch.testing.assert_close(hidden.grad, torch.zeros_like(hidden))
