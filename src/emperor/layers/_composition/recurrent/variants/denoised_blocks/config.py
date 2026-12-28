from dataclasses import dataclass

from emperor.config import ConfigBase, optional_field
from emperor.layers._composition.recurrent.config import (
    RecurrentDefaults,
    RecurrentLayerConfig,
)


@dataclass
class DenoisedBlocksRecurrentConfig(RecurrentLayerConfig):
    block_slots: int | None = optional_field(
        "Number of jointly denoised slots in each private block."
    )
    intervals_per_block: int | None = optional_field(
        "Reverse Euler steps from Gaussian noise to one completed block."
    )
    latent_dim: int | None = optional_field(
        "Continuous channels per thought slot. Defaults to the processor width."
    )
    variational_codec_flag: bool | None = optional_field(
        "Fit an independent Gaussian log variance for feature reconstruction. Inference uses means."
    )
    codec_encoder_config: ConfigBase | None = optional_field(
        "Pointwise template mapping feature vectors to codec means and optionally a separate log variance."
    )
    codec_decoder_config: ConfigBase | None = optional_field(
        "Pointwise template shared by block decoding and answer reconstruction."
    )
    velocity_config: ConfigBase | None = optional_field(
        "Pointwise template mapping processor outputs to latent velocities."
    )
    time_projection_config: ConfigBase | None = optional_field(
        "Pointwise template projecting one decreasing noise fraction into latent channels."
    )
    max_denoiser_calls: int | None = optional_field(
        "Maximum total shared processor calls over all blocks."
    )
    max_block_elements: int | None = optional_field(
        "Largest permitted history, feature, attention or default role tensor in elements."
    )

    DEFAULTS = RecurrentDefaults(
        block_slots=4,
        intervals_per_block=4,
        variational_codec_flag=False,
        max_denoiser_calls=4096,
        max_block_elements=4_194_304,
    )

    def _registry_owner(self) -> type:
        from emperor.layers._composition.recurrent.variants.denoised_blocks.core import (
            DenoisedBlocksRecurrent,
        )

        return DenoisedBlocksRecurrent
