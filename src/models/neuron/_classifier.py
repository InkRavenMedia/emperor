from typing import ClassVar, Final, Protocol, cast

import torch
from torch import Tensor, nn

from emperor.config import ConfigBase, ModelConfig
from emperor.experiments.classifier import ClassifierExperiment
from emperor.layers import Layer, LayerState
from emperor.neuron import NeuronClusterConfig
from models._classifier_stages import build_stage


class _NeuronStages(Protocol):
    input_model_config: Final[ConfigBase | None]
    neuron_cluster_config: Final[NeuronClusterConfig | None]
    output_model_config: Final[ConfigBase | None]


class NeuronImageFeatures(nn.Module):
    def build_backbone(self, config: ModelConfig) -> None:
        stages = config.experiment_config
        if stages is None:
            raise ValueError("experiment_config is required to build the model")
        stages = cast(_NeuronStages, stages)
        if stages.input_model_config is None:
            raise ValueError("experiment_config.input_model_config is required")
        if stages.neuron_cluster_config is None:
            raise ValueError("experiment_config.neuron_cluster_config is required")
        self.experiment_config = stages
        self.cfg = config
        self.input_model = self._build_input_model()
        self.neuron_cluster = stages.neuron_cluster_config.build()

    def _build_input_model(self):
        return build_stage(
            cast(ConfigBase, self.experiment_config.input_model_config),
            input_dim=self.cfg.input_dim,
            output_dim=self.cfg.hidden_dim,
        )

    def forward(self, X: Tensor) -> LayerState:
        inputs = torch.flatten(X, start_dim=1)
        input_state = Layer.run_model_from_hidden(self.input_model, inputs)
        hidden, auxiliary = self.neuron_cluster(input_state.hidden)
        return LayerState(
            hidden=hidden, loss=LayerState.sum_losses(auxiliary, input_state.loss)
        )


class NeuronClassifier(NeuronImageFeatures, ClassifierExperiment):
    masked_backbone_type = NeuronImageFeatures
    experiment_type: ClassVar[type[ConfigBase]]
    invalid_experiment_message: ClassVar[str]

    def __init__(self, config: ModelConfig) -> None:
        if config.experiment_config is not None and not isinstance(
            config.experiment_config, self.experiment_type
        ):
            raise TypeError(self.invalid_experiment_message)
        super().__init__(config)
        self.build_backbone(config)
        if self.experiment_config.output_model_config is None:
            raise ValueError("experiment_config.output_model_config is required")
        self.output_model = self._build_output_model()

    def _build_output_model(self):
        return build_stage(
            cast(ConfigBase, self.experiment_config.output_model_config),
            input_dim=self.cfg.hidden_dim,
            output_dim=self.cfg.output_dim,
        )

    def forward(
        self,
        X: Tensor,
    ) -> tuple[Tensor, Tensor]:
        features = super().forward(X.to(self.device))
        output_state = Layer.run_model_from_hidden(self.output_model, features.hidden)
        logits = output_state.hidden
        return logits, LayerState.sum_losses(features.loss, output_state.loss)
