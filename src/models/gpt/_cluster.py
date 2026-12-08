from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, ClassVar, Literal

from models._package_adapter import ModelPackageAdapter

if TYPE_CHECKING:
    from emperor.config import ConfigBase, ModelConfig
    from models._cluster_config import ClusterOptions


def decoder_has_sequence_expansion(config: ConfigBase | None) -> bool:
    from emperor.neuron import NeuronClusterConfig
    from models._sequence_expansion import expanded_sequence_capacity

    if isinstance(config, NeuronClusterConfig):
        config = config.neuron_config.nucleus_config.model_config
    return config is not None and expanded_sequence_capacity(config, 0) > 0


class GptClusterAdapter(ModelPackageAdapter):
    cluster_stage: ClassVar[str] = "decoder_config"
    cluster_kind: ClassVar[Literal["sequence", "causal", "tensor"]] = "causal"

    def cluster_configuration(
        self, configuration: ModelConfig, options: ClusterOptions
    ) -> ModelConfig:
        from models._sequence_expansion import with_expansion_attention_capacity

        stages = configuration.experiment_config
        if stages is None or stages.decoder_config is None:
            raise ValueError("GPT clustering requires a decoder stack.")
        stage = with_expansion_attention_capacity(
            stages.decoder_config,
            configuration.sequence_length,
            passes=options.max_visits,
        )
        clustered = super().cluster_configuration(
            replace(
                configuration, experiment_config=replace(stages, decoder_config=stage)
            ),
            options,
        )
        hierarchical = stages.hierarchical_language_model_config
        if hierarchical is None:
            return clustered
        backbone = with_expansion_attention_capacity(
            hierarchical.backbone_config,
            configuration.sequence_length,
            passes=options.max_visits,
        )
        cluster = self.build_cluster_stage(backbone, configuration.hidden_dim, options)
        return replace(
            clustered,
            experiment_config=replace(
                clustered.experiment_config,
                hierarchical_language_model_config=replace(
                    hierarchical, backbone_config=cluster
                ),
            ),
        )
