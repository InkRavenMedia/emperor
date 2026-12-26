from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, cast

from torch import Tensor

from emperor.config import ConfigBase, optional_field
from emperor.layers import LayerState
from emperor.neuron import NeuronCluster, NeuronClusterConfig
from emperor.nn import Module
from emperor.parametric import ParametricLayerState
from models._classifier_stages import build_stage, uses_soft_experts
from models._cluster_config import ClusterOptions, build_cluster_config

if TYPE_CHECKING:
    from emperor.layers import RecurrentIterationSchedule


@dataclass
class _TensorNucleusConfig(ConfigBase):
    input_dim: int | None = optional_field("Input feature width of the Neuron.")
    output_dim: int | None = optional_field("Output feature width of the Neuron.")
    model_config: ConfigBase | None = optional_field(
        "Native feature stage for each Neuron."
    )
    parametric: bool = False

    def _registry_owner(self) -> type:
        return _TensorNucleus


class _TensorNucleus(Module):
    def __init__(
        self, cfg: _TensorNucleusConfig, overrides: _TensorNucleusConfig | None = None
    ) -> None:
        super().__init__()
        config = cast(_TensorNucleusConfig, self._override_config(cfg, overrides))
        if config.model_config is None:
            raise ValueError("A tensor Neuron requires a native feature stage.")
        self.body = build_stage(
            config.model_config,
            input_dim=config.input_dim,
            output_dim=config.output_dim,
        )
        self.state_type = ParametricLayerState if config.parametric else LayerState
        self.single_token_sequence = uses_soft_experts(config.model_config)

    @property
    def recurrent_iteration_schedule(self) -> "RecurrentIterationSchedule | None":
        return getattr(self.body, "recurrent_iteration_schedule", None)

    def forward(self, tensor: Tensor) -> Tensor:
        # A tensor router groups image rows. Recover each image's singleton
        # token axis here so Soft MoE never mixes unrelated rows as tokens.
        hidden = tensor.unsqueeze(1) if self.single_token_sequence else tensor
        state = self.body(self.state_type(hidden=hidden))
        outputs = state.tensor_output(self)
        return outputs.squeeze(1) if self.single_token_sequence else outputs


@dataclass
class TensorClusterStageConfig(ConfigBase):
    input_dim: int | None = optional_field("Input feature width of the cluster.")
    output_dim: int | None = optional_field("Output feature width of the cluster.")
    cluster_config: NeuronClusterConfig | None = optional_field(
        "Tensor routing and Neurons."
    )

    def _registry_owner(self) -> type:
        return _TensorClusterStage


class _TensorClusterStage(Module):
    def __init__(
        self,
        cfg: TensorClusterStageConfig,
        overrides: TensorClusterStageConfig | None = None,
    ) -> None:
        super().__init__()
        config = cast(TensorClusterStageConfig, self._override_config(cfg, overrides))
        if config.cluster_config is None:
            raise ValueError(
                "A clustered feature stage requires cluster configuration."
            )
        self.cluster = cast(NeuronCluster, config.cluster_config.build())

    def forward(self, state: LayerState) -> LayerState:
        hidden, loss = self.cluster(state.hidden)
        return replace(
            state, hidden=hidden, loss=LayerState.sum_losses(state.loss, loss)
        )


def build_tensor_cluster_stage(
    stage: ConfigBase, width: int, options: ClusterOptions, *, parametric: bool
) -> TensorClusterStageConfig:
    nucleus_config = _TensorNucleusConfig(
        input_dim=width,
        output_dim=width,
        model_config=options.configure_nucleus(stage),
        parametric=parametric,
    )
    cluster_config = build_cluster_config(nucleus_config, width, options, tensor=True)
    return TensorClusterStageConfig(
        input_dim=width, output_dim=width, cluster_config=cluster_config
    )
