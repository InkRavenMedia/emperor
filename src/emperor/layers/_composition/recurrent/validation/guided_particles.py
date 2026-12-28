from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from torch import nn

from emperor._validation import ConfigurationVisit
from emperor.layers._composition.recurrent.validation.projection import (
    RecurrentProjectionValidator,
)
from emperor.layers._composition.recurrent.validation.reasoning import (
    ReasoningValidator,
)
from emperor.layers._composition.recurrent.variants.guided_particles.config import (
    GuidedParticlesRecurrentConfig,
)
from emperor.layers._composition.residual.config import AttentionResidualConfig

if TYPE_CHECKING:
    from torch import Tensor

    from emperor.layers._composition.recurrent.config import RecurrentLayerConfig
    from emperor.layers._state import LayerState


class GuidedParticlesValidator(ReasoningValidator):
    CONFIG = GuidedParticlesRecurrentConfig
    OPTIONAL_FIELDS = {*ReasoningValidator.OPTIONAL_FIELDS, "guide_config"}
    PROJECTION_VALIDATOR = RecurrentProjectionValidator

    @classmethod
    def _validate_reasoning(cls, cfg: RecurrentLayerConfig) -> None:
        config = cast(GuidedParticlesRecurrentConfig, cfg)
        for key in (
            "particle_count",
            "latent_updates_per_answer",
            "max_proposal_calls",
            "max_particle_elements",
        ):
            cls.ITERATION_VALIDATOR.validate_positive_integer(key, getattr(config, key))
        cls._validate_initialization_standard_deviation(
            config.initialization_standard_deviation
        )
        for key in ("noise_scale", "guide_strength", "resampling_threshold"):
            number = getattr(config, key)
            cls.validate_finite(key, number)
            if number < 0:
                raise ValueError(f"{key} must be nonnegative.")
        if cast(float, config.resampling_threshold) > 1:
            raise ValueError("resampling_threshold must be in [0,1].")
        if type(config.terminal_only_flag) is not bool:
            raise TypeError("terminal_only_flag must be a boolean.")
        particles = cast(int, config.particle_count)
        calls = (
            cast(int, config.max_steps)
            * particles
            * (cast(int, config.latent_updates_per_answer) + 1)
        )
        if calls > cast(int, config.max_proposal_calls):
            raise ValueError(
                "Population and depth require more than max_proposal_calls."
            )
        width = cast(int, config.output_dim)
        if 2 * particles * width > cast(int, config.max_particle_elements):
            raise ValueError("Even a single site exceeds max_particle_elements.")
        if config.guide_config is not None:
            cls.PROJECTION_VALIDATOR.validate_template(config.guide_config, width, 1)
        if config.smooth_iteration_growth_flag:
            raise ValueError(
                "Disable smooth iteration growth. Search has a discrete terminal round."
            )
        if config.halting_config is not None or config.stopping_config is not None:
            raise ValueError(
                "Disable halting and stopping_config. Search selects on its final round."
            )
        if isinstance(config.residual_config, AttentionResidualConfig):
            raise ValueError(
                "Outer residual history would require an additional per-particle state."
            )
        for visit in ConfigurationVisit.walk(config, "guided_particles"):
            cls.validate_independent_proposal(visit)

    @staticmethod
    def validate_independent_proposal(visit: ConfigurationVisit) -> None:
        config = visit.config
        if getattr(config, "causal_attention_mask_flag", False) or hasattr(
            config, "cross_attention_config"
        ):
            raise ValueError(
                "Guided particle selection requires noncausal full-context inputs."
            )
        for key in (
            "memory_config",
            "sequence_expansion_config",
            "grouping_config",
            "test_time_training_learning_rate",
        ):
            if getattr(config, key, None) is not None:
                raise ValueError(
                    f"{visit.path}.{key} can change or mix particle state. Disable it for guided search."
                )
        if getattr(config, "capacity_factor", None):
            raise ValueError(
                f"{visit.path}.capacity_factor can couple examples during particle proposals."
            )

    @staticmethod
    def validate_inference(
        module: nn.Module, state: LayerState, causal: bool, particles: int, maximum: int
    ) -> None:
        if any(child.training for child in module.modules()):
            raise ValueError(
                "Guided particle inference requires eval() on the controller, processor and guide."
            )
        if causal or hasattr(state, "target_attention_mask"):
            raise ValueError(
                "Guided particle search cannot preserve causal visibility."
            )
        if state.hidden.ndim not in (2, 3) or not state.hidden.is_floating_point():
            raise ValueError("Guided particles require floating vectors or sequences.")
        if 2 * particles * state.hidden.numel() > maximum:
            raise ValueError(
                "Combined answer and latent population exceeds max_particle_elements."
            )

    @staticmethod
    def validate_proposal(source: Tensor, proposal: Tensor) -> None:
        if source.shape != proposal.shape:
            raise ValueError(
                "Particle updates must preserve position count and feature width."
            )
        if not torch.isfinite(proposal).all():
            raise FloatingPointError("Non-finite guided particle proposal.")

    @staticmethod
    def validate_scores(scores: Tensor) -> None:
        if not torch.isfinite(scores).all():
            raise FloatingPointError("Non-finite guided particle log weights.")
