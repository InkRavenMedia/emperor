from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Final, Protocol, cast

from torch import Tensor, nn

from emperor.experiments.classifier import ClassifierExperiment
from emperor.halting import TaskReadout
from emperor.layers import (
    Layer,
    LayerConfig,
    LayerNormalizationDelegate,
    LayerNormPositionOptions,
    LayerStackConfig,
    LayerState,
    NormalizationOptions,
    RecurrentCompositionConfig,
)
from emperor.neuron import NeuronClusterConfig
from emperor.patch import PatchConfig
from emperor.transformer import TransformerEncoderLayerState
from models._image_patches import spatial_grid, validate_spatial_grid

if TYPE_CHECKING:
    from emperor.config import ModelConfig


class _MixerStages(Protocol):
    patch_config: Final[PatchConfig | None]
    encoder_config: Final[
        LayerStackConfig | RecurrentCompositionConfig | NeuronClusterConfig | None
    ]
    output_config: Final[LayerConfig | None]
    encoder_output_normalization: Final[NormalizationOptions]


class MixerImageFeatures(nn.Module):
    def build_backbone(self, config: ModelConfig) -> None:
        stages = cast("_MixerStages | None", config.experiment_config)
        if stages is None:
            raise ValueError("experiment_config is required to build the model")
        if stages.patch_config is None:
            raise ValueError("experiment_config.patch_config is required")
        if stages.encoder_config is None:
            raise ValueError("experiment_config.encoder_config is required")
        self.experiment_config: _MixerStages = stages
        self.patch = stages.patch_config.build()
        self.transformer = stages.encoder_config.build()
        self._spatial_grid = spatial_grid(self.transformer)
        layer_config = LayerConfig(
            input_dim=config.hidden_dim,
            output_dim=config.hidden_dim,
            layer_norm_position=LayerNormPositionOptions.BEFORE,
            normalization=self.experiment_config.encoder_output_normalization,
        )
        self.encoder_layer_norm = LayerNormalizationDelegate(layer_config)

    @property
    def mixer(self):
        return self.transformer

    def forward(self, X: Tensor) -> TransformerEncoderLayerState:
        validate_spatial_grid(self._spatial_grid, self.patch, X)
        patch_state = LayerState.run_tensor_module(self.patch, X)
        encoder_state = self.transformer(
            TransformerEncoderLayerState(hidden=patch_state.hidden)
        )
        normalized_tokens = self.encoder_layer_norm.before_model(
            LayerState(hidden=encoder_state.hidden)
        ).hidden
        encoder_loss = encoder_state.loss
        if (
            encoder_loss is not None
            and not encoder_loss.requires_grad
            and encoder_loss.item() == 0.0
        ):
            encoder_loss = None
        return replace(
            encoder_state,
            hidden=normalized_tokens,
            loss=LayerState.sum_losses(patch_state.loss, encoder_loss),
        )


class MixerImageClassifier(MixerImageFeatures, ClassifierExperiment):
    masked_backbone_type = MixerImageFeatures

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
        self.build_backbone(config)
        if self.experiment_config.output_config is None:
            raise ValueError("experiment_config.output_config is required")
        self.output = self.experiment_config.output_config.build()

    def forward(self, X: Tensor) -> Tensor | tuple[Tensor, Tensor]:
        with TaskReadout.bind(
            self._predict, modules=(self.encoder_layer_norm, self.output)
        ):
            state = super().forward(X.to(self.device))
        output_state = self._classify_tokens(state)
        loss = LayerState.sum_losses(state.loss, output_state.loss)
        if loss is not None:
            return output_state.hidden, loss
        return output_state.hidden

    def _predict(self, hidden: Tensor, padding: Tensor | None) -> Tensor:
        features = self.encoder_layer_norm.before_model(LayerState(hidden=hidden))
        state = TransformerEncoderLayerState(
            hidden=features.hidden, key_padding_mask=padding
        )
        return self._classify_tokens(state).hidden

    def _classify_tokens(self, state: TransformerEncoderLayerState) -> LayerState:
        if self.patch.class_token_flag:
            pooled_hidden = state.hidden[:, 0, :]
        elif state.key_padding_mask is None:
            pooled_hidden = state.hidden.mean(dim=1)
        else:
            valid_tokens = ~state.key_padding_mask
            pooled_hidden = state.hidden.masked_fill(
                ~valid_tokens.unsqueeze(-1), 0
            ).sum(dim=1)
            pooled_hidden = pooled_hidden / valid_tokens.sum(
                dim=1, keepdim=True
            ).clamp_min(1)
        return Layer.run_model_from_hidden(self.output, pooled_hidden)
