from typing import Final, Protocol, cast

import torch
from torch import Tensor, nn

from emperor.config import ConfigBase, ModelConfig
from emperor.experiments.classifier import ClassifierExperiment
from emperor.experts import MixtureOfExpertsModelConfig, SoftMixtureOfExpertsConfig
from emperor.halting import TaskReadout
from emperor.layers import Layer, LayerState, RecurrentLayerConfig
from emperor.nn import Module


class ClassifierStages(Protocol):
    input_model_config: Final[ConfigBase | None]
    model_config: Final[ConfigBase | None]
    output_model_config: Final[ConfigBase | None]


class _DimensionOverrides(Protocol):
    def __call__(
        self, *, input_dim: int | None, output_dim: int | None
    ) -> ConfigBase: ...


def build_stage(
    stage: ConfigBase, *, input_dim: int | None, output_dim: int | None
) -> Module:
    overrides_type = cast(_DimensionOverrides, type(stage))
    overrides = overrides_type(input_dim=input_dim, output_dim=output_dim)
    return stage.build(overrides=overrides)


def _uses_soft_experts(model: ConfigBase) -> bool:
    block = model.block_config if isinstance(model, RecurrentLayerConfig) else model
    if not isinstance(block, MixtureOfExpertsModelConfig):
        return False
    stack = block.stack_config
    if stack is None or stack.layer_config is None:
        return False
    return isinstance(stack.layer_config.layer_model_config, SoftMixtureOfExpertsConfig)


class ThreeStageFeatures(nn.Module):
    def build_backbone(self, config: ModelConfig) -> None:
        stages = cast(ClassifierStages | None, config.experiment_config)
        if stages is None:
            raise ValueError("experiment_config is required to build the model")
        if stages.input_model_config is None:
            raise ValueError("experiment_config.input_model_config is required")
        if stages.model_config is None:
            raise ValueError("experiment_config.model_config is required")
        self.experiment_config = stages
        self.input_model = build_stage(
            stages.input_model_config,
            input_dim=config.input_dim,
            output_dim=config.hidden_dim,
        )
        self.single_token_sequence = _uses_soft_experts(stages.model_config)
        self.main_model = build_stage(
            stages.model_config,
            input_dim=config.hidden_dim,
            output_dim=config.hidden_dim,
        )

    def forward(self, X: Tensor) -> LayerState:
        inputs = torch.flatten(X, start_dim=1)
        input_state = Layer.run_model_from_hidden(self.input_model, inputs)
        # Each flat classifier example is its own sequence. Never pool across the batch.
        features = (
            input_state.hidden.unsqueeze(1)
            if self.single_token_sequence
            else input_state.hidden
        )
        main_state = Layer.run_model_from_hidden(self.main_model, features)
        return LayerState(
            hidden=main_state.hidden.squeeze(1)
            if self.single_token_sequence
            else main_state.hidden,
            loss=LayerState.sum_losses(input_state.loss, main_state.loss),
        )


class ThreeStageClassifier(ThreeStageFeatures, ClassifierExperiment):
    masked_backbone_type = ThreeStageFeatures

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.build_backbone(config)
        if self.experiment_config.output_model_config is None:
            raise ValueError("experiment_config.output_model_config is required")
        self.output_model = build_stage(
            self.experiment_config.output_model_config,
            input_dim=config.hidden_dim,
            output_dim=config.output_dim,
        )

    def _predict(self, hidden: Tensor, padding: Tensor | None) -> Tensor:
        if self.single_token_sequence and hidden.ndim == 3:
            hidden = hidden.squeeze(1)
        return Layer.run_model_from_hidden(self.output_model, hidden).hidden

    def forward(self, X: Tensor) -> Tensor | tuple[Tensor, Tensor]:
        with TaskReadout.bind(self._predict):
            features = super().forward(X.to(self.device))
        output_state = Layer.run_model_from_hidden(self.output_model, features.hidden)
        loss = LayerState.sum_losses(features.loss, output_state.loss)
        if loss is None:
            return output_state.hidden
        return output_state.hidden, loss
