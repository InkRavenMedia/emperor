from dataclasses import dataclass, field

from emperor.config import ConfigBase, optional_field
from emperor.layers._composition.recurrent.config import RecurrentLayerConfig


@dataclass
class DenoisedBlocksRecurrentConfig(RecurrentLayerConfig):
    """Sample consecutive blocks of continuous codes with one shared velocity field."""

    block_slots: int = field(
        default=4,
        metadata={"help": "Number of jointly denoised slots in each private block."},
    )
    intervals_per_block: int = field(
        default=4,
        metadata={
            "help": "Reverse Euler steps from Gaussian noise to one completed block."
        },
    )
    latent_dim: int | None = optional_field(
        "Continuous channels per thought slot. Defaults to the processor width."
    )
    variational_codec_flag: bool = field(
        default=False,
        metadata={
            "help": "Fit an independent Gaussian log variance for feature reconstruction. Inference uses means."
        },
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
    max_denoiser_calls: int = field(
        default=4096,
        metadata={"help": "Maximum total shared processor calls over all blocks."},
    )
    max_block_elements: int = field(
        default=4_194_304,
        metadata={
            "help": "Largest permitted history, feature, attention or default role tensor in elements."
        },
    )

    def _registry_owner(self) -> type:
        from emperor.layers._composition.recurrent.variants.denoised_blocks.core import (
            DenoisedBlocksRecurrent,
        )

        return DenoisedBlocksRecurrent
