from dataclasses import dataclass, field

from emperor.config import optional_field
from emperor.layers import (
    LayerConfig,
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
