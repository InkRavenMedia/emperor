from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch

from emperor.layers import LayerState

if TYPE_CHECKING:
    from torch import Tensor

    from emperor.transformer._state import TransformerDecoderLayerState
    from emperor.transformer.sequence_expansion._state import SequenceExpansionState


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
        cls.validate_decoder_input_rank(state.hidden)
        target_sequence_length = state.hidden.size(1)
        cls._validate_target_attention_mask(
            state.target_attention_mask, target_sequence_length, state.hidden.dtype
        )
        cls._validate_cross_attention_mask(
            state.cross_attention_mask, target_sequence_length, state.encoder_output
        )

    @staticmethod
    def validate_decoder_input_rank(hidden: object) -> None:
        if not isinstance(hidden, torch.Tensor) or hidden.ndim != 3:
            raise ValueError(
                "SequenceExpansion requires floating [batch, sequence, embedding_dim] input."
            )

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


class SequenceExpansionStateValidator(LayerState.VALIDATOR):
    @classmethod
    def validate_recurrent_shape(
        cls, state: LayerState, previous_hidden: Tensor
    ) -> None:
        state = cast("SequenceExpansionState", state)
        if state.hidden.shape == previous_hidden.shape:
            return
        if (
            state.hidden.ndim != 3
            or previous_hidden.ndim != 3
            or state.hidden.size(0) != previous_hidden.size(0)
            or state.hidden.size(2) != previous_hidden.size(2)
            or state.hidden.size(1) == 0
            or not state.sequence_expansions
            or state.expansion_padding_mask is None
            or state.expansion_padding_mask.shape != state.hidden.shape[:2]
            or state.sequence_expansions[-1].output_length != state.hidden.size(1)
        ):
            super().validate_recurrent_shape(state, previous_hidden)

    @classmethod
    def validate_recurrent_masks(cls, state: LayerState, output: LayerState) -> None:
        state = cast("SequenceExpansionState", state)
        context = cast("SequenceExpansionState", output)
        previous = state.sequence_expansions
        current = context.sequence_expansions
        if len(current) < len(previous) or any(
            before is not after
            for before, after in zip(previous, current, strict=False)
        ):
            raise ValueError("Recurrent transition must preserve expansion records.")
        if len(previous) == len(current):
            super().validate_recurrent_masks(state, output)
            return
        padding = context.expansion_padding_mask
        if (
            padding is None
            or padding.shape != output.hidden.shape[:2]
            or not torch.equal(
                (~context.resolve_expansion_padding_mask()).sum(1),
                (~state.resolve_expansion_padding_mask()).sum(1)
                + sum(record.selected_counts for record in current[len(previous) :]),
            )
        ):
            raise ValueError("SequenceExpansion must preserve token padding alignment.")
        for name in ("target_attention_mask", "cross_attention_mask", "attention_mask"):
            if getattr(state, name, None) is not None and getattr(output, name) is None:
                raise ValueError(f"SequenceExpansion must preserve {name}.")

    @staticmethod
    def validate_alignment_source_shape(source_padding: Tensor, hidden: Tensor) -> None:
        if source_padding.shape != hidden.shape[:2]:
            raise ValueError(
                "SequenceExpansion alignment requires the source_state for an earlier layout."
            )

    @staticmethod
    def validate_matching_state(source: LayerState, state: LayerState) -> None:
        if not isinstance(state, type(source)):
            raise TypeError(
                f"SequenceExpansion requires a matching {type(source).__name__}."
            )


class TransformerDecoderStateValidator(SequenceExpansionStateValidator):
    @classmethod
    def validate_recurrent_context(cls, state: LayerState, output: LayerState) -> None:
        super().validate_recurrent_context(state, output)
        for name in ("encoder_output", "encoder_padding_mask", "controller_state"):
            if getattr(output, name) is not getattr(state, name):
                raise ValueError(f"Recurrent decoder transition must preserve {name}.")
