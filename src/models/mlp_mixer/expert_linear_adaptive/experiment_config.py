from dataclasses import dataclass, field

from emperor.config import ConfigBase, optional_field
from emperor.embedding.absolute import TextLearnedPositionalEmbeddingConfig
from emperor.embedding.hierarchical import (
    HierarchicalByteDecoderConfig,
    HierarchicalByteEmbeddingConfig,
)
from emperor.layers import (
    LayerConfig,
    LayerNormPositionOptions,
    LayerStackConfig,
    NormalizationOptions,
    RecurrentCompositionConfig,
)
from emperor.neuron import NeuronClusterConfig
from emperor.patch import PatchConfig
from models._image_patches import ImagePatchStages


@dataclass
class ExperimentConfig(ImagePatchStages):
    encoder_output_normalization: NormalizationOptions = field(
        default=NormalizationOptions.LAYER_NORM, kw_only=True
    )
    patch_config: PatchConfig | None = optional_field(
        "Config for image patch projection and its optional class token."
    )
    encoder_config: (
        LayerStackConfig | RecurrentCompositionConfig | NeuronClusterConfig | None
    ) = optional_field(
        "Config for the Mixer encoder stack or its enclosing Neuron Cluster."
    )
    output_config: LayerConfig | None = optional_field(
        "Config for the classification head applied to the image readout."
    )


@dataclass(kw_only=True)
class MaskedWordExperimentConfig(ConfigBase):
    embedding_config: HierarchicalByteEmbeddingConfig
    masked_word_decoder_config: HierarchicalByteDecoderConfig
    positional_embedding_config: TextLearnedPositionalEmbeddingConfig
    encoder_config: LayerStackConfig | RecurrentCompositionConfig | NeuronClusterConfig
    encoder_output_normalization: NormalizationOptions
    encoder_layer_norm_position: LayerNormPositionOptions | None = None
    embedding_dropout_probability: float
