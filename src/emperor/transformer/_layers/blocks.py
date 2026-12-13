from typing import TYPE_CHECKING

from emperor.attention import AttentionLayerState
from emperor.layers import LayerState
from emperor.transformer._state import (
    TransformerDecoderLayerState,
    TransformerEncoderLayerState,
)
from emperor.transformer.sequence_expansion._block import SequenceExpansionBlockLayer
from emperor.transformer.sequence_expansion._validation import (
    TransformerDecoderBlockValidator,
    TransformerEncoderBlockValidator,
)

if TYPE_CHECKING:
    from emperor.transformer.sequence_expansion import SequenceExpansionRecord


def _expansion_context(
    state: LayerState,
) -> dict[str, tuple["SequenceExpansionRecord", ...]]:
    if (
        isinstance(state, (TransformerEncoderLayerState, TransformerDecoderLayerState))
        and state.sequence_expansions
    ):
        return {"sequence_expansions": state.sequence_expansions}
    return {}


class TransformerEncoderBlockLayer(SequenceExpansionBlockLayer):
    VALIDATOR = TransformerEncoderBlockValidator

    def _handle_model_processing(
        self,
        state: LayerState,
    ) -> LayerState:
        source_key_padding_mask = None
        attention_mask = None
        if isinstance(state, AttentionLayerState):
            source_key_padding_mask = state.key_padding_mask
            attention_mask = state.attention_mask
        output, loss = self.model(
            state.hidden,
            source_key_padding_mask=source_key_padding_mask,
            attention_mask=attention_mask,
            **_expansion_context(state),
        )
        state.loss = self._accumulate_auxiliary_loss(
            state.loss,
            self._reduce_auxiliary_loss(loss),
        )
        state.hidden = output
        return state


class TransformerDecoderBlockLayer(SequenceExpansionBlockLayer):
    VALIDATOR = TransformerDecoderBlockValidator

    def _handle_model_processing(
        self,
        state: LayerState,
    ) -> LayerState:
        if not isinstance(state, TransformerDecoderLayerState):
            raise TypeError(
                "TransformerDecoderBlockLayer requires a TransformerDecoderLayerState."
            )
        output, loss = self.model(
            state.hidden,
            encoder_output=state.encoder_output,
            key_padding_mask=state.target_key_padding_mask,
            encoder_padding_mask=state.encoder_padding_mask,
            attention_mask=state.target_attention_mask,
            encoder_attention_mask=state.cross_attention_mask,
            **_expansion_context(state),
        )
        state.loss = self._accumulate_auxiliary_loss(
            state.loss,
            self._reduce_auxiliary_loss(loss),
        )
        state.hidden = output
        return state
