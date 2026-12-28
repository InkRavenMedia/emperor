from __future__ import annotations

from typing import TYPE_CHECKING, cast

from emperor._validation import ConfigurationVisit
from emperor.layers._composition.recurrent.validation.reasoning import (
    ReasoningValidator,
)
from emperor.layers._composition.recurrent.variants.segment_memory.config import (
    SegmentMemoryRecurrentConfig,
)

if TYPE_CHECKING:
    from torch import Tensor

    from emperor.layers._composition.recurrent.config import RecurrentLayerConfig
    from emperor.layers._state import LayerState


class SegmentMemoryValidator(ReasoningValidator):
    SUPPORTS_CAUSAL = True
    CONFIG = SegmentMemoryRecurrentConfig
    OPTIONAL_FIELDS = {*ReasoningValidator.OPTIONAL_FIELDS, "pointwise_mixing_flag"}

    @classmethod
    def _validate_reasoning(cls, cfg: RecurrentLayerConfig) -> None:
        config = cast(SegmentMemoryRecurrentConfig, cfg)
        for field in (
            "memory_slots",
            "segment_length",
            "max_segment_tokens",
            "max_segments",
        ):
            cls.ITERATION_VALIDATOR.validate_positive_integer(
                field, getattr(config, field)
            )
        if cast(int, config.segment_length) + 2 * cast(int, config.memory_slots) > cast(
            int, config.max_segment_tokens
        ):
            raise ValueError(
                "segment_length + twice memory_slots exceeds max_segment_tokens."
            )
        if type(config.detach_memory_flag) is not bool:
            raise TypeError("detach_memory_flag must be a boolean.")
        if (
            config.pointwise_mixing_flag is not None
            and type(config.pointwise_mixing_flag) is not bool
        ):
            raise TypeError("pointwise_mixing_flag must be a boolean or None.")
        if config.pointwise_mixing_flag is False and not config.native_sequence_block():
            raise ValueError(
                "A pointwise block needs pointwise_mixing_flag=True to transmit memory."
            )
        for visit in ConfigurationVisit.walk(config, "segment_memory"):
            for key in ("sequence_expansion_config", "compression_config"):
                if getattr(visit.config, key, None) is not None:
                    raise ValueError(
                        f"Disable {visit.path}.{key} to preserve segment boundaries and memory slots."
                    )

    @classmethod
    def validate_state(cls, state: object, expected_feature_dim: int) -> None:
        super().validate_state(state, expected_feature_dim)
        source = cast("LayerState", state)
        if source.hidden.ndim != 3:
            raise ValueError(
                "Segment memory requires a rank-three sequence with a feature axis."
            )
        if getattr(source, "sequence_expansions", ()):
            raise ValueError("Segment memory requires unexpanded input positions.")
        if getattr(source, "cross_attention_mask", None) is not None:
            raise ValueError(
                "A cross_attention_mask needs an explicit rule for new memory positions."
            )
        for key in ("probabilities", "indices"):
            if getattr(source, key, None) is not None:
                raise ValueError(
                    f"External routing {key} do not include memory positions."
                )

    @staticmethod
    def validate_scan(
        cfg: SegmentMemoryRecurrentConfig,
        hidden: Tensor,
        padding: Tensor | None,
        causal: bool,
    ) -> None:
        segment_length = cast(int, cfg.segment_length)
        if hidden.size(1) > cast(int, cfg.max_segments) * segment_length:
            raise ValueError(
                "Input exceeds max_segments. Increase the segment length or segment bound."
            )
        if padding is not None and padding.device != hidden.device:
            raise ValueError("Segment padding and content must be on the same device.")
        if causal and cfg.stopping_config is not None:
            raise ValueError(
                "Global stopping_config can leak future evidence into causal positions."
            )
        augmented = min(hidden.size(1), segment_length) + 2 * cast(
            int, cfg.memory_slots
        )
        for visit in ConfigurationVisit.walk(cfg.block_config, "block_config"):
            component = visit.config
            if hasattr(component, "mixing_model_config"):
                if causal:
                    raise ValueError(
                        f"{visit.path} does not support causal segment mixing."
                    )
                limit = getattr(component, "sequence_length", None)
                if limit is not None and augmented > limit:
                    raise ValueError(
                        f"{visit.path}.sequence_length must allow {augmented} augmented tokens."
                    )
            target_limit = getattr(component, "target_sequence_length", None)
            if target_limit is not None and augmented > target_limit:
                raise ValueError(
                    f"{visit.path}.target_sequence_length must allow {augmented} augmented tokens."
                )
            if causal:
                for key in (
                    "capacity_factor",
                    "grouping_config",
                    "test_time_training_learning_rate",
                ):
                    if getattr(component, key, None):
                        raise ValueError(
                            f"Disable {visit.path}.{key} to preserve causal visibility inside segments."
                        )
