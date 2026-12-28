from __future__ import annotations

from typing import TYPE_CHECKING, cast

from torch import Tensor

from emperor._validation import ConfigurationVisit
from emperor.layers._composition.recurrent.validation.reasoning import (
    ReasoningValidator,
)
from emperor.layers._composition.recurrent.variants.append_only_thought.config import (
    AppendOnlyThoughtRecurrentConfig,
)
from emperor.layers._composition.residual.config import AttentionResidualConfig

if TYPE_CHECKING:
    from emperor.layers._composition.recurrent.config import RecurrentLayerConfig
    from emperor.layers._state import LayerState


class AppendOnlyThoughtValidator(ReasoningValidator):
    CONFIG = AppendOnlyThoughtRecurrentConfig
    SUPPORTS_CAUSAL = True
    OPTIONAL_FIELDS = {
        *ReasoningValidator.OPTIONAL_FIELDS,
        "use_package_embedding_flag",
        "pointwise_mixing_flag",
    }

    @classmethod
    def _validate_reasoning(cls, cfg: RecurrentLayerConfig) -> None:
        config = cast(AppendOnlyThoughtRecurrentConfig, cfg)
        cls._validate_initialization_standard_deviation(
            config.initialization_standard_deviation
        )
        for field in ("max_prefix_calls", "max_prefix_tokens", "max_thought_elements"):
            cls.ITERATION_VALIDATOR.validate_positive_integer(
                field, getattr(config, field)
            )
        for field in (
            "use_package_embedding_flag",
            "pointwise_mixing_flag",
            "constant_pause_flag",
        ):
            flag = getattr(config, field)
            if type(flag) is not bool and (
                field == "constant_pause_flag" or flag is not None
            ):
                raise TypeError(f"{field} must be a boolean when supplied.")
        if config.pointwise_mixing_flag is False and not config.native_sequence_block():
            raise ValueError(
                "A pointwise model needs pointwise_mixing_flag=True for prefix communication."
            )
        if config.smooth_iteration_growth_flag:
            raise ValueError(
                "Disable smooth iteration growth. Each depth has its own end marker."
            )
        if config.stopping_config is not None or config.halting_config is not None:
            raise ValueError(
                "Disable halting and stopping_config. Only the end-marker pass produces a complete answer."
            )
        if isinstance(config.residual_config, AttentionResidualConfig):
            raise ValueError(
                "An outer residual history cannot be aligned to growing private prefixes."
            )
        for visit in ConfigurationVisit.walk(config, "append_only_thought"):
            for key in (
                "sequence_expansion_config",
                "compression_config",
                "memory_config",
                "grouping_config",
                "test_time_training_learning_rate",
            ):
                if getattr(visit.config, key, None) is not None:
                    raise ValueError(
                        f"Disable {visit.path}.{key} to preserve independent causal prefixes."
                    )
            if getattr(visit.config, "capacity_factor", None):
                raise ValueError(
                    f"Disable {visit.path}.capacity_factor to avoid coupling private prefixes."
                )
            if hasattr(visit.config, "mixing_model_config"):
                raise ValueError(
                    f"{visit.path} does not support causal prefix attention."
                )
        cls.validate_capacity(
            config, batch=1, length=1, width=cast(int, config.output_dim)
        )

    @classmethod
    def validate_state(cls, state: object, expected_feature_dim: int) -> None:
        super().validate_state(state, expected_feature_dim)
        source = cast("LayerState", state)
        if source.hidden.ndim != 3 or not source.hidden.is_floating_point():
            raise ValueError("Continuous thoughts need a floating rank-three sequence.")
        if getattr(source, "sequence_expansions", ()):
            raise ValueError("Continuous thoughts require unexpanded input positions.")
        for key in (
            "encoder_output",
            "cross_attention_mask",
            "encoder_padding_mask",
            "probabilities",
            "indices",
        ):
            if getattr(source, key, None) is not None:
                raise ValueError(
                    f"Private prompts cannot extend {key}. Use an independent causal input."
                )

    @staticmethod
    def validate_capacity(
        config: AppendOnlyThoughtRecurrentConfig, batch: int, length: int, width: int
    ) -> None:
        steps = cast(int, config.max_steps)
        augmented = length + steps + 2
        if augmented > cast(int, config.max_prefix_tokens):
            raise ValueError(
                "Prompt, thoughts and both markers exceed max_prefix_tokens."
            )
        if length * (steps + 1) > cast(int, config.max_prefix_calls):
            raise ValueError(
                "Prompt prefixes and final passes exceed max_prefix_calls."
            )
        if batch * length * steps * width > cast(int, config.max_thought_elements):
            raise ValueError("Per-position thought bank exceeds max_thought_elements.")
        for visit in ConfigurationVisit.walk(config.block_config, "block_config"):
            limit = getattr(visit.config, "target_sequence_length", None)
            if limit is not None and augmented > limit:
                raise ValueError(
                    f"{visit.path}.target_sequence_length must allow {augmented} private positions."
                )

    @staticmethod
    def validate_padding(hidden: Tensor, padding: Tensor) -> None:
        if padding.device != hidden.device:
            raise ValueError(
                "Private prompt padding must be on the hidden tensor's device."
            )

    @staticmethod
    def validate_binding(
        required: bool, embed: object, normalize_feedback: object
    ) -> None:
        if required and not callable(embed):
            raise ValueError(
                "A package embedding is required. Call bind_embedding around the decoder."
            )
        if not required:
            raise ValueError(
                "Enable use_package_embedding_flag before calling bind_embedding."
            )
        if normalize_feedback is not None and not callable(normalize_feedback):
            raise TypeError("normalize_feedback must be callable when supplied.")

    @staticmethod
    def validate_embedding(reference: Tensor, value: object) -> None:
        if (
            not isinstance(value, Tensor)
            or value.shape != reference.shape
            or value.device != reference.device
            or not value.is_floating_point()
        ):
            raise ValueError(
                "The embedding callback must preserve the [batch, position, width] layout and device."
            )
