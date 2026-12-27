from typing import cast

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
        expansion_context = (
            state.expansion_context
            if isinstance(
                state, (TransformerEncoderLayerState, TransformerDecoderLayerState)
            )
            else {}
        )
        output, loss = self.model(
            state.hidden,
            source_key_padding_mask=source_key_padding_mask,
            attention_mask=attention_mask,
            **expansion_context,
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
        self.VALIDATOR.validate_model_input_state(
            state, TransformerDecoderLayerState, "TransformerDecoderBlockLayer"
        )
        state = cast(TransformerDecoderLayerState, state)
        output, loss = self.model(
            state.hidden,
            encoder_output=state.encoder_output,
            key_padding_mask=state.target_key_padding_mask,
            encoder_padding_mask=state.encoder_padding_mask,
            attention_mask=state.target_attention_mask,
            encoder_attention_mask=state.cross_attention_mask,
            **state.expansion_context,
        )
        state.loss = self._accumulate_auxiliary_loss(
            state.loss,
            self._reduce_auxiliary_loss(loss),
        )
        state.hidden = output
        return state
