from typing import ClassVar, cast

import torch
from torch import Tensor, nn

from emperor.config import ConfigBase, ModelConfig
from emperor.experiments.classifier import ClassifierExperiment
from emperor.halting import TaskReadout
from emperor.layers import Layer, LayerState
from emperor.parametric import ParametricLayerState
from models._classifier_stages import ClassifierStages, build_stage


class ParametricImageFeatures(nn.Module):
    def build_backbone(self, config: ModelConfig) -> None:
        stages = config.experiment_config
        if stages is None:
            raise ValueError("experiment_config is required to build the model")
        stages = cast(ClassifierStages, stages)
        if stages.input_model_config is None:
            raise ValueError("experiment_config.input_model_config is required")
        if stages.model_config is None:
            raise ValueError("experiment_config.model_config is required")
        self.experiment_config = stages
        self.input_config = stages.input_model_config
        self.model_config = stages.model_config

        self.input_model = build_stage(
            self.input_config,
            input_dim=config.input_dim,
            output_dim=config.hidden_dim,
        )
        self.model = build_stage(
            self.model_config,
            input_dim=config.hidden_dim,
            output_dim=config.hidden_dim,
        )

    def forward(self, X: Tensor) -> LayerState:
        inputs = torch.flatten(X, start_dim=1)
        input_state = Layer.run_model_from_hidden(self.input_model, inputs)

        parametric_state = ParametricLayerState(hidden=input_state.hidden)
        parametric_state = self.model(parametric_state)

        return LayerState(
            hidden=parametric_state.hidden,
            loss=LayerState.sum_losses(input_state.loss, parametric_state.loss),
        )


class ParametricClassifier(ParametricImageFeatures, ClassifierExperiment):
    masked_backbone_type = ParametricImageFeatures
    experiment_type: ClassVar[type[ConfigBase]]
    invalid_experiment_message: ClassVar[str]

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        if config.experiment_config is not None and not isinstance(
            config.experiment_config, self.experiment_type
        ):
            raise TypeError(self.invalid_experiment_message)
        self.build_backbone(config)
        self.output_config = self.experiment_config.output_model_config
        if self.output_config is None:
            raise ValueError("experiment_config.output_model_config is required")
        self.output_model = build_stage(
            self.output_config,
            input_dim=config.hidden_dim,
            output_dim=config.output_dim,
        )

    def _predict(self, hidden: Tensor, padding: Tensor | None) -> Tensor:
        return Layer.run_model_from_hidden(self.output_model, hidden).hidden

    def forward(self, X: Tensor) -> tuple[Tensor, Tensor]:
        with TaskReadout.bind(self._predict, modules=(self.output_model,)):
            features = super().forward(X.to(self.device))
        output_state = Layer.run_model_from_hidden(self.output_model, features.hidden)
        logits = output_state.hidden
        loss = LayerState.sum_losses(features.loss, output_state.loss)
        return logits, logits.new_zeros(()) if loss is None else loss
