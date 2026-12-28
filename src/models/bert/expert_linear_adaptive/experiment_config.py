from dataclasses import dataclass, field

from emperor.config import ConfigBase, optional_field
from emperor.embedding.absolute import AbsolutePositionalEmbeddingConfig
from emperor.embedding.hierarchical import HierarchicalByteDecoderConfig
from emperor.layers import (
    LayerNormPositionOptions,
    LayerStackConfig,
    NormalizationOptions,
    RecurrentCompositionConfig,
)
from emperor.neuron import NeuronClusterConfig
from models._supervision import EncoderSupervisionConfig
from models.bert.expert_linear_adaptive._boundary_config_factory import (
    BertBoundaryConfig,
)


@dataclass
class ExperimentConfig(ConfigBase):
    supervision: EncoderSupervisionConfig | None = field(
        default=None,
        kw_only=True,
        metadata={"help": "Training-only supervision by encoder site."},
    )
    encoder_layer_norm_position: LayerNormPositionOptions | None = field(
        default=None, kw_only=True
    )
    encoder_output_normalization: NormalizationOptions = field(
        default=NormalizationOptions.LAYER_NORM, kw_only=True
    )
    positional_embedding_config: AbsolutePositionalEmbeddingConfig | None = (
        optional_field(
            "Config for the absolute positional embedding added to token embeddings."
        )
    )
    boundary_config: BertBoundaryConfig | None = optional_field(
        "Resolved configuration for BERT token embeddings and MLM/NSP heads."
    )
    masked_word_decoder_config: HierarchicalByteDecoderConfig | None = optional_field(
        "Byte decoder for reconstructing masked words."
    )
    encoder_config: (
        LayerStackConfig | RecurrentCompositionConfig | NeuronClusterConfig | None
    ) = optional_field(
        "Config for the transformer encoder block (a stack of encoder-layer blocks), "
        "optionally wrapped in a recurrent layer."
    )
