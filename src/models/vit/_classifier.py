from dataclasses import replace
from typing import Final, Protocol, cast

import torch.nn as nn
from torch import Tensor

from emperor.config import ConfigBase, ModelConfig
from emperor.experiments.classifier import ClassifierExperiment
from emperor.halting import TaskReadout
from emperor.layers import (
    Layer,
    LayerConfig,
    LayerNormalizationDelegate,
    LayerNormPositionOptions,
    LayerState,
    NormalizationOptions,
)
from emperor.nn import Module
from emperor.patch import PatchConfig
from emperor.transformer import TransformerEncoderLayerState
from models import _attention_settings
from models._image_patches import spatial_grid, validate_spatial_grid


class ImageStages(Protocol):
    patch_config: Final[PatchConfig]
    positional_embedding_config: Final[ConfigBase]
    output_config: Final[ConfigBase]
    encoder_output_normalization: Final[NormalizationOptions]


class _EncoderStages(ImageStages, Protocol):
    encoder_config: Final[ConfigBase]


class ImageTokenBackbone(nn.Module):
    single_pass_encoder = True
    patch: nn.Module
    positional_embedding: nn.Module
    transformer: nn.Module
    encoder_layer_norm: LayerNormalizationDelegate

    def build_backbone(self, config: ModelConfig) -> None:
        self._build_token_stages(
            cast(ImageStages, config.experiment_config), config.hidden_dim
        )

    def _build_token_stages(self, stages: ImageStages, hidden_dim: int) -> None:
        if stages.patch_config.class_token_flag is False:
            raise ValueError("ViT requires a class token before the image patches.")
        self.patch = stages.patch_config.build()
        self.positional_embedding = stages.positional_embedding_config.build()
        self.transformer = self._build_encoder(stages)
        self._spatial_grid = spatial_grid(self.transformer)
        self.encoder_layer_norm = LayerNormalizationDelegate(
            LayerConfig(
                input_dim=hidden_dim,
                output_dim=hidden_dim,
                layer_norm_position=LayerNormPositionOptions.BEFORE,
                normalization=stages.encoder_output_normalization,
            )
        )

    def _build_encoder(self, stages: ImageStages) -> nn.Module:
        return cast(_EncoderStages, stages).encoder_config.build()

    def encode_image(self, images: Tensor) -> TransformerEncoderLayerState:
        validate_spatial_grid(self._spatial_grid, self.patch, images)
        patches = LayerState.run_tensor_module(self.patch, images)
        tokens = self.positional_embedding(patches.hidden)
        position_loss = LayerState.module_loss(self.positional_embedding)
        encoded = self.transformer(TransformerEncoderLayerState(hidden=tokens))
        encoder_loss = encoded.loss
        if (
            encoder_loss is not None
            and not encoder_loss.requires_grad
            and encoder_loss.detach().eq(0).item()
        ):
            encoder_loss = None
        return replace(
            encoded,
            loss=LayerState.sum_losses(patches.loss, position_loss, encoder_loss),
        )

    def forward(self, images: Tensor) -> LayerState:
        encoded = self.encode_image(images)
        return self.encoder_layer_norm.before_model(
            LayerState(hidden=encoded.hidden, loss=encoded.loss)
        )


class VisionClassifier(ImageTokenBackbone, ClassifierExperiment):
    masked_backbone_type = ImageTokenBackbone
    output: nn.Module

    def _build_image_stages(self, stages: ImageStages) -> None:
        self._build_token_stages(stages, self.cfg.hidden_dim)
        self.output = stages.output_config.build()

    def _classify_tokens(self, features: Tensor) -> tuple[Tensor, Tensor | None]:
        logits = self.output(features[:, 0, :])
        return logits, LayerState.module_loss(self.output)

    def _predict(self, hidden: Tensor, padding: Tensor | None) -> Tensor:
        features = self.encoder_layer_norm.before_model(LayerState(hidden=hidden))
        return self._classify_tokens(features.hidden)[0]

    def _classify_image(self, images: Tensor) -> Tensor | tuple[Tensor, Tensor]:
        with TaskReadout.bind(
            self._predict, modules=(self.encoder_layer_norm, self.output)
        ):
            encoded = super().forward(images.to(self.device))
        logits, head_loss = self._classify_tokens(encoded.hidden)
        loss = LayerState.sum_losses(encoded.loss, head_loss)
        if loss is None:
            return logits
        return logits, loss


class EncoderClassifier(VisionClassifier):
    def __init__(self, config: ModelConfig):
        stages = self._resolve_experiment(config)
        super().__init__(config)
        self.experiment_config = stages
        self._build_image_stages(stages)

    @classmethod
    def _resolve_experiment(cls, config: ModelConfig) -> ImageStages:
        _attention_settings.require_stages(
            config.experiment_config,
            "patch_config",
            "positional_embedding_config",
            "encoder_config",
            "output_config",
        )
        return cast(ImageStages, config.experiment_config)


class LayerHeadClassifier(EncoderClassifier):
    def _classify_tokens(self, features: Tensor) -> tuple[Tensor, Tensor | None]:
        output = Layer.run_model_from_hidden(
            cast(Module, self.output), features[:, 0, :]
        )
        return output.hidden, output.loss

    def forward(self, X: Tensor) -> Tensor | tuple[Tensor, Tensor]:
        return self._classify_image(X)


class ExpertHeadClassifier(EncoderClassifier):
    experiment_type: type[ConfigBase]
    invalid_experiment_message: str

    @classmethod
    def _resolve_experiment(cls, config: ModelConfig) -> ImageStages:
        if config.experiment_config is None:
            raise ValueError("experiment_config is required to build the model")
        if not isinstance(config.experiment_config, cls.experiment_type):
            raise TypeError(cls.invalid_experiment_message)
        return super()._resolve_experiment(config)

    def forward(self, images: Tensor) -> Tensor | tuple[Tensor, Tensor]:
        return self._classify_image(images)
