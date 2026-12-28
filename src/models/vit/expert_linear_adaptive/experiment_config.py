from dataclasses import dataclass, field

from emperor.config import optional_field
from emperor.embedding.absolute import AbsolutePositionalEmbeddingConfig
from emperor.layers import (
    LayerStackConfig,
    NormalizationOptions,
    RecurrentCompositionConfig,
)
from emperor.linears import LinearLayerConfig
from emperor.neuron import NeuronClusterConfig
from emperor.patch import PatchConfig
from models._image_patches import ImagePatchStages
from models._supervision import EncoderSupervisionConfig
from models.vit._classification_reconstruction import (
    ImageClassificationReconstructionModelConfig as ImageClassificationReconstructionModelConfig,
)


@dataclass
class ExperimentConfig(ImagePatchStages):
    supervision: EncoderSupervisionConfig | None = field(
        default=None,
        kw_only=True,
        metadata={"help": "Training-only supervision by encoder site."},
    )
    encoder_output_normalization: NormalizationOptions = field(
        default=NormalizationOptions.LAYER_NORM, kw_only=True
    )
    patch_config: PatchConfig | None = optional_field(
        "Config for image patch extraction and projection."
    )
    positional_embedding_config: AbsolutePositionalEmbeddingConfig | None = (
        optional_field("Config for image positional embeddings added to patches.")
    )
    encoder_config: (
        LayerStackConfig | RecurrentCompositionConfig | NeuronClusterConfig | None
    ) = optional_field(
        "Config for the transformer encoder or a cluster of transformer encoders."
    )
    output_config: LinearLayerConfig | None = optional_field(
        "Config for the [CLS] classification head."
    )
