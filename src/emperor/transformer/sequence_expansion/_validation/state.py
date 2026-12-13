"""Check token state and masks before sequence expansion changes their length."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch import Tensor

    from emperor.layers import LayerState
    from emperor.transformer._state import TransformerDecoderLayerState


class ExpansionStateValidator:
    DECODER = False

    @classmethod
    def validate_expansion_state(cls, state: LayerState) -> None:
        from emperor.transformer._state import (
            TransformerDecoderLayerState,
            TransformerEncoderLayerState,
        )

        state_type = (
            TransformerDecoderLayerState
            if cls.DECODER
            else TransformerEncoderLayerState
        )
        if not isinstance(state, state_type):
            raise TypeError(
                f"SequenceExpansion requires {state_type.__name__} to preserve expansion records."
            )
        if isinstance(state, TransformerDecoderLayerState):
            cls._validate_decoder_masks(state)
        elif state.attention_mask is not None:
            raise ValueError(
                "SequenceExpansion supports padding masks only, not pairwise attention masks."
            )
        if state.halting_state is not None or state.residual_state is not None:
            raise ValueError(
                "SequenceExpansion cannot resize existing halting or residual history state."
            )

    @classmethod
    def _validate_decoder_masks(cls, state: TransformerDecoderLayerState) -> None:
        target_sequence_length = cls._target_length(state.hidden)
        cls._validate_target_attention_mask(
            state.target_attention_mask, target_sequence_length, state.hidden.dtype
        )
        cls._validate_cross_attention_mask(
            state.cross_attention_mask, target_sequence_length, state.encoder_output
        )

    @staticmethod
    def _target_length(hidden: object) -> int:
        if not isinstance(hidden, torch.Tensor) or hidden.ndim != 3:
            raise ValueError(
                "SequenceExpansion requires floating [batch, sequence, embedding_dim] input."
            )
        return hidden.size(1)

    @staticmethod
    def _validate_target_attention_mask(
        target_mask: object, target_sequence_length: int, dtype: torch.dtype
    ) -> None:
        if target_mask is None:
            return

        if (
            not isinstance(target_mask, torch.Tensor)
            or target_mask.ndim not in (2, 3)
            or target_mask.shape[-2:]
            != (target_sequence_length, target_sequence_length)
        ):
            raise ValueError(
                "SequenceExpansion target_attention_mask must match the current target length."
            )
        causal_mask = torch.ones(
            target_sequence_length,
            target_sequence_length,
            device=target_mask.device,
            dtype=torch.bool,
        ).triu(1)
        expected_causal_mask = (
            causal_mask
            if target_mask.dtype == torch.bool
            else torch.zeros_like(causal_mask, dtype=dtype).masked_fill(
                causal_mask, -torch.inf
            )
        )
        if (
            target_mask.dtype != torch.bool and not target_mask.is_floating_point()
        ) or not torch.equal(target_mask, expected_causal_mask.expand_as(target_mask)):
            raise ValueError(
                "SequenceExpansion can resize only standard causal target_attention_mask values; use None for configured attention masking."
            )

    @staticmethod
    def _validate_cross_attention_mask(
        cross_mask: object, target_sequence_length: int, encoder_output: Tensor | None
    ) -> None:
        if cross_mask is None or encoder_output is None:
            return

        if (
            not isinstance(cross_mask, torch.Tensor)
            or cross_mask.ndim not in (2, 3)
            or cross_mask.shape[-2:] != (target_sequence_length, encoder_output.size(1))
        ):
            raise ValueError(
                "SequenceExpansion cross_attention_mask must match target and encoder lengths."
            )
        if (
            cross_mask.dtype != torch.bool and not cross_mask.is_floating_point()
        ) or not torch.equal(cross_mask, cross_mask[..., :1, :].expand_as(cross_mask)):
            raise ValueError(
                "SequenceExpansion cross_attention_mask must use identical source restrictions for every target query."
            )
        if (
            cross_mask.is_floating_point()
            and not (cross_mask.isfinite() | cross_mask.isneginf()).all()
        ):
            raise ValueError(
                "SequenceExpansion cross_attention_mask must contain finite values or -inf."
            )
