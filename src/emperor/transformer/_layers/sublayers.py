from typing import TYPE_CHECKING

from torch import Tensor

from emperor.layers import ActivationOptions, Layer, LayerConfig, LayerState
from emperor.transformer._feed_forward.variants.standard import FeedForward
from emperor.transformer._state import (
    TransformerDecoderLayerState,
    TransformerEncoderLayerState,
)

if TYPE_CHECKING:
    from emperor.config import ConfigBase
    from emperor.transformer._config import (
        TransformerDecoderLayerConfig,
        TransformerEncoderLayerConfig,
    )


class TransformerSublayer(Layer):
    @staticmethod
    def build_config(
        *,
        embedding_dim: int,
        owner_config: "TransformerEncoderLayerConfig | TransformerDecoderLayerConfig",
        model_config: "ConfigBase | None",
    ) -> LayerConfig:
        return LayerConfig(
            input_dim=embedding_dim,
            output_dim=embedding_dim,
            activation=ActivationOptions.DISABLED,
            residual_config=owner_config.residual_config,
            dropout_probability=owner_config.dropout_probability,
            layer_norm_position=owner_config.layer_norm_position,
            normalization=owner_config.normalization,
            gate_config=None,
            halting_config=None,
            memory_config=None,
            layer_model_config=model_config,
        )

    def _commit_model_output(
        self,
        state: LayerState,
        output: Tensor,
        loss: Tensor | None,
    ) -> LayerState:
        if loss is not None:
            state.loss = self._accumulate_auxiliary_loss(
                state.loss, self._reduce_auxiliary_loss(loss)
            )
        state.hidden = output
        return state


class FeedForwardLayer(TransformerSublayer):
    def __init__(
        self,
        cfg: LayerConfig,
        *,
        batch_first: bool | None,
        causal_prefix_flag: bool = False,
    ) -> None:
        super().__init__(cfg)
        self.batch_first = batch_first
        self.uses_soft_moe = (
            isinstance(self.model, FeedForward) and self.model.uses_soft_moe
        )
        self.causal_prefix_flag = causal_prefix_flag

    def _handle_model_processing(
        self,
        state: LayerState,
    ) -> LayerState:
        from emperor.supervision import SupervisionContext

        scope = SupervisionContext.current()
        if (
            isinstance(self.model, FeedForward)
            and isinstance(
                state, (TransformerEncoderLayerState, TransformerDecoderLayerState)
            )
            and (
                self.uses_soft_moe
                or state.sequence_expansions
                or (scope is not None and scope.slot_dimensions is not None)
            )
        ):
            output, loss = self.model(
                state.hidden,
                padding_mask=state.expansion_padding_mask,
                batch_first=self.batch_first,
                causal_prefix_flag=self.causal_prefix_flag,
            )
        else:
            output, loss = self.model(state.hidden)
        return self._commit_model_output(state, output, loss)
