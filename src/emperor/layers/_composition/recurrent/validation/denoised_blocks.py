from __future__ import annotations

from typing import TYPE_CHECKING, cast

from torch import Tensor

from emperor._validation import ConfigurationVisit
from emperor.layers._composition.recurrent.validation.projection import (
    RecurrentProjectionValidator,
)
from emperor.layers._composition.recurrent.validation.reasoning import (
    ReasoningValidator,
)
from emperor.layers._composition.recurrent.variants.denoised_blocks.config import (
    DenoisedBlocksRecurrentConfig,
)
from emperor.layers._composition.residual.config import AttentionResidualConfig

if TYPE_CHECKING:
    from emperor.layers._composition.recurrent.config import RecurrentLayerConfig


class DenoisedBlocksValidator(ReasoningValidator):
    CONFIG = DenoisedBlocksRecurrentConfig
    PROJECTION_VALIDATOR = RecurrentProjectionValidator
    OPTIONAL_FIELDS = {
        *ReasoningValidator.OPTIONAL_FIELDS,
        "latent_dim",
        "codec_encoder_config",
        "codec_decoder_config",
        "velocity_config",
        "time_projection_config",
    }

    @classmethod
    def _validate_reasoning(cls, cfg: RecurrentLayerConfig) -> None:
        config = cast(DenoisedBlocksRecurrentConfig, cfg)
        for key in (
            "block_slots",
            "intervals_per_block",
            "max_denoiser_calls",
            "max_block_elements",
        ):
            cls.ITERATION_VALIDATOR.validate_positive_integer(key, getattr(config, key))
        if config.latent_dim is not None:
            cls.ITERATION_VALIDATOR.validate_positive_integer(
                "latent_dim", config.latent_dim
            )
        if type(config.variational_codec_flag) is not bool:
            raise TypeError("variational_codec_flag must be a boolean.")
        if cast(int, config.max_steps) * cast(int, config.intervals_per_block) > cast(
            int, config.max_denoiser_calls
        ):
            raise ValueError("Block and interval counts exceed max_denoiser_calls.")
        cls.validate_capacity(config, 1, 1)
        width = cast(int, config.output_dim)
        channels = config.latent_dim or width
        for role, source, target in (
            (config.codec_encoder_config, width, channels),
            (config.codec_decoder_config, channels, width),
            (config.velocity_config, width, channels),
            (config.time_projection_config, 1, channels),
        ):
            if role is not None:
                cls.PROJECTION_VALIDATOR.validate_template(role, source, target)
        if config.smooth_iteration_growth_flag:
            raise ValueError(
                "Disable smooth iteration growth. A shared answer must reference one history of completed blocks."
            )
        if config.halting_config is not None or config.stopping_config is not None:
            raise ValueError(
                "This sampler uses a fixed block count. Disable halting and stopping_config."
            )
        if isinstance(config.residual_config, AttentionResidualConfig):
            raise ValueError(
                "An outer residual history cannot follow successive active blocks."
            )
        for visit in ConfigurationVisit.walk(config, "denoised_blocks"):
            cls.validate_processor(visit, cast(int, config.block_slots))

    @staticmethod
    def validate_processor(visit: ConfigurationVisit, slots: int) -> None:
        component = visit.config
        if getattr(component, "causal_attention_mask_flag", False) or hasattr(
            component, "cross_attention_config"
        ):
            raise ValueError(
                f"{visit.path} uses causal or cross-attention. Active blocks need full bidirectional visibility."
            )
        if hasattr(component, "mixing_model_config"):
            raise ValueError(
                f"{visit.path} has a fixed mixing layout and cannot switch to private slots."
            )
        for key in (
            "memory_config",
            "sequence_expansion_config",
            "compression_config",
            "grouping_config",
            "test_time_training_learning_rate",
        ):
            if getattr(component, key, None) is not None:
                raise ValueError(
                    f"Disable {visit.path}.{key} to preserve independent active blocks."
                )
        if getattr(component, "capacity_factor", None):
            raise ValueError(
                f"Disable {visit.path}.capacity_factor to prevent cross-example routing."
            )
        maximum = getattr(component, "target_sequence_length", None)
        if maximum is not None and slots > maximum:
            raise ValueError(
                f"{visit.path}.target_sequence_length must accommodate block_slots."
            )

    @staticmethod
    def validate_capacity(
        config: DenoisedBlocksRecurrentConfig, batch: int, sites: int
    ) -> None:
        width = cast(int, config.output_dim)
        channels = config.latent_dim or width
        slots = cast(int, config.block_slots)
        length = slots * cast(int, config.max_steps)
        peak = max(
            batch * max(sites, length) * max(channels, width),
            batch * (sites + length) * max(slots, channels),
            batch * sites * length,
            channels * width,
        )
        if peak > cast(int, config.max_block_elements):
            raise ValueError(
                "The codec, private block history or attention workspace exceeds max_block_elements."
            )

    @staticmethod
    def validate_problem(
        hidden: Tensor,
        padding: Tensor,
        causal: bool,
        noise: object,
        shape: tuple[int, ...],
    ) -> None:
        if causal:
            raise ValueError("Denoised thought blocks require a noncausal problem.")
        if hidden.ndim not in (2, 3):
            raise ValueError(
                "A block prompt must be a vector or a sequence for every example."
            )
        if hidden.device != padding.device:
            raise ValueError("Prompt features and padding must share a device.")
        if noise is not None and (
            not isinstance(noise, Tensor)
            or noise.shape != shape
            or noise.device != hidden.device
            or noise.dtype != hidden.dtype
        ):
            raise ValueError(
                "initial_noise must match [batch,max_steps,block_slots,latent_dim] with the prompt dtype and device."
            )

    @staticmethod
    def validate_field(block: Tensor) -> None:
        if not block.isfinite().all():
            raise FloatingPointError(
                "Non-finite latent block during reverse integration."
            )
