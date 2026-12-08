from dataclasses import dataclass, field

from emperor.config import ConfigBase, optional_field
from emperor.embedding.absolute import AbsolutePositionalEmbeddingConfig
from emperor.experiments.language_model import HierarchicalObjectiveConfig
from emperor.layers import (
    LayerStackConfig,
    NormalizationOptions,
    RecurrentCompositionConfig,
)
from emperor.neuron import NeuronClusterConfig
from emperor.transformer.hierarchical import HierarchicalLanguageModelConfig
from models.gpt.linear_adaptive._boundary_config_factory import GptBoundaryConfig


@dataclass
class ExperimentConfig(ConfigBase):
    hierarchical_objective_config: HierarchicalObjectiveConfig | None = field(
        default=None,
        kw_only=True,
        metadata={
            "help": "Explicit hierarchical loss reduction and auxiliary weighting; None uses HAT Eq.5."
        },
    )
    hierarchical_language_model_config: HierarchicalLanguageModelConfig | None = (
        optional_field(
            "Optional complete byte encoder, GPT backbone, and byte decoder composition."
        )
    )
    decoder_output_normalization: NormalizationOptions = field(
        default=NormalizationOptions.LAYER_NORM, kw_only=True
    )
    positional_embedding_config: AbsolutePositionalEmbeddingConfig | None = (
        optional_field(
            "Config for the absolute positional embedding added to token embeddings."
        )
    )
    boundary_config: GptBoundaryConfig | None = optional_field(
        "Resolved configuration for GPT embeddings and the language-modeling head."
    )
    decoder_config: (
        LayerStackConfig | RecurrentCompositionConfig | NeuronClusterConfig | None
    ) = optional_field(
        "Config for the transformer decoder block (a stack of decoder-layer blocks), "
        "optionally wrapped in a recurrent layer."
    )
